"""Reproducibility of MINT: the same real-meteorology day run repeatedly, in default precision.

One UTC day of the China 36 km WRF met (48 half-hour records, held-record form, three tracers:
uniform, a surface source and an elevated source; the setup of ``real_met_month.py``, whose
``run_domain`` is used, so this needs REWIND's WRF reader too) is run

1. twice on the default device (a GPU in the real job): are the two runs bitwise identical?
   GPU reductions and atomics can break that; MINT's sweeps are scans, so it should hold on a
   single device with the same compiled program;
2. once on the CPU: the maximum relative difference of the final field, tracer by tracer, between
   the default-device run and the CPU run. MINT documents that a composed step cannot be expected
   to agree across devices beyond about 1e-3 on fields with ties (Walcek's yes/no extremum flag,
   ``docs/method.md``); this measures it for a day of real met.

Reported per comparison and tracer, on the final 3-D field: the number of cells that differ, the
maximum absolute difference over the maximum of the field, the relative l2 difference, and the
maximum pointwise relative difference over cells above 1e-3 of the field maximum; the same
bitwise/maximum comparison of the per-record uniform-tracer extremes and budget terms, and whether
the sub-step choices (from the Courant numbers) were identical.

Run (GPU job, two GPU runs and one CPU run of a day, about 30 minutes to a few hours):
    python benchmarks/reproducibility.py
Smoke test: JAX_PLATFORMS=cpu python benchmarks/reproducibility.py --quick
(6 hours; on a CPU-only machine the two runs are on the same device and the CPU comparison is
skipped.) Output: benchmarks/output/reproducibility.json (``_quick`` with ``--quick``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import jax
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
sys.path.insert(0, HERE)

import real_met_month as rm

TRACERS = rm.TRACERS


def compare_fields(a, b):
    """Per tracer: differing cells, max abs / max, relative l2, max pointwise relative."""
    out = {}
    for t, name in enumerate(TRACERS):
        x, y = a[..., t], b[..., t]
        d = np.abs(x - y)
        top = float(np.abs(y).max())
        big = np.abs(y) > 1e-3 * top
        out[name] = dict(
            cells=int(x.size),
            cells_differing=int((x != y).sum()),
            bitwise_identical=bool(np.array_equal(x, y)),
            max_abs=float(d.max()),
            max_abs_over_max=float(d.max() / top) if top > 0 else 0.0,
            rel_l2=float(np.linalg.norm(x - y) / np.linalg.norm(y)) if top > 0 else 0.0,
            max_pointwise_rel=float((d[big] / np.abs(y[big])).max()) if big.any() else 0.0,
        )
    return out


def compare_records(a, b):
    keys = ("uniform_stats", "uniform_min", "uniform_max", "budget", "negatives", "nsub")
    out = {}
    for k in keys:
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        scale = np.abs(y).max()
        out[k] = dict(
            bitwise_identical=bool(np.array_equal(a[k], b[k])),
            max_abs_over_max=float(np.abs(x - y).max() / scale) if scale > 0 else 0.0,
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="6 hours instead of the day")
    ap.add_argument("--date", default="2018-03-01")
    ap.add_argument("--domain", default="china", choices=sorted(rm.DOMAINS))
    ap.add_argument("--wrf-dir")
    ap.add_argument("--hours", type=float, default=24.0)
    args = ap.parse_args()
    hours = 6.0 if args.quick else args.hours
    nrec = max(1, int(round(hours * 2)))
    start = dt.date.fromisoformat(args.date)
    wrf_dir = args.wrf_dir or rm.DOMAINS[args.domain]["wrf_dir"]
    os.makedirs(OUT, exist_ok=True)
    dev = jax.devices()[0]
    print(f"default device {dev}; {args.domain}, {hours:g} h = {nrec} records from {start}")

    runs = []
    for n in (1, 2):
        print(f"\n--- run {n} on {dev.platform} ---", flush=True)
        runs.append(rm.run_domain(args.domain, wrf_dir, start, nrec, return_state=True))
    result = dict(
        config=dict(domain=args.domain, date=args.date, hours=hours, records=nrec,
                    device=str(dev), platform=dev.platform),
        wall_s=[r["wall_s"] for r in runs],
    )  # fmt: skip
    result["same_device_twice"] = dict(
        final_field=compare_fields(runs[0]["q_final"], runs[1]["q_final"]),
        records=compare_records(runs[0], runs[1]),
    )
    ident = all(v["bitwise_identical"] for v in result["same_device_twice"]["final_field"].values())
    print(f"\ntwo runs on {dev.platform}: final field bitwise identical for all tracers: {ident}")
    for t, v in result["same_device_twice"]["final_field"].items():
        print(f"  {t:>9}: {v['cells_differing']} of {v['cells']} cells differ, "
              f"max |diff| / max {v['max_abs_over_max']:.2e}")  # fmt: skip

    if dev.platform != "cpu":
        cpu = jax.devices("cpu")[0]
        print("\n--- run 3 on the CPU ---", flush=True)
        with jax.default_device(cpu):
            r3 = rm.run_domain(args.domain, wrf_dir, start, nrec, return_state=True)
        result["wall_s"].append(r3["wall_s"])
        result["device_vs_cpu"] = dict(
            final_field=compare_fields(runs[0]["q_final"], r3["q_final"]),
            records=compare_records(runs[0], r3),
        )
        print(f"\n{dev.platform} against cpu, final field")
        for t, v in result["device_vs_cpu"]["final_field"].items():
            print(f"  {t:>9}: max |diff| / max {v['max_abs_over_max']:.2e}, rel l2 {v['rel_l2']:.2e}, "
                  f"max pointwise rel (cells > 1e-3 max) {v['max_pointwise_rel']:.2e}")  # fmt: skip
    else:
        print("\ndefault device is the CPU: the device-against-CPU comparison is skipped")
        result["device_vs_cpu"] = None
    suffix = "_quick" if args.quick else ""
    path = os.path.join(OUT, f"reproducibility{suffix}.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
