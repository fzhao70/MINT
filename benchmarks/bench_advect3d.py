"""Time ``advect3d`` on REAM's real domain sizes.

Domains come from ``REAM/constants.cpp``; the transport window is
``IX = IX0-IST-IED``, ``JX = JX0-JST-JED``, ``KX = KX0-KED``. ``NTRANSPORT``
is 52 (``ream.h:106``).

Run: python benchmarks/bench_advect3d.py [--tracers N]
"""

from __future__ import annotations

import argparse
import gc
import time

import jax
import jax.numpy as jnp
import numpy as np

from mint import AdvectionMet, Grid, advect3d
from mint.advection.pressure import pressure_pre_update

DT = 300.0
NTRANSPORT = 52

# name, (nx, ny, nz) -- the trimmed transport window
DOMAINS = [
    ("china_36km", (140, 90, 35)),   # namelist default: 155-10-5, 119-9-20, 35
    ("d169x113", (169, 113, 35)),
    ("d131x131", (131, 131, 35)),
    ("d245x236", (239, 230, 35)),
    ("d449x287", (449, 287, 35)),
    ("target_300x200x50", (300, 200, 50)),  # Chem_Solver PLAN long-term target
]  # fmt: skip


def make_inputs(nx, ny, nz, nt, seed=0):
    rng = np.random.default_rng(seed)

    def f(*s):
        return rng.random(s, dtype=np.float32)

    met = AdvectionMet(
        ub=((f(nx + 1, ny, nz) - 0.5) * 30.0),
        vb=((f(nx, ny + 1, nz) - 0.5) * 30.0),
        wb=((f(nx, ny, nz) - 0.5) * 2.0e-5),
        dp=(18.0 + 4.0 * f(nx, ny, nz)),
        psb=(990.0 + 20.0 * f(nx, ny)),
        xmsf=(0.95 + 0.1 * f(nx, ny)),
    )
    q = 0.5 + f(nx, ny, nz, nt)
    met = jax.tree.map(jnp.asarray, met)
    return jnp.asarray(q), met


def timeit(fn, *args, repeat=5):
    out = fn(*args)
    jax.block_until_ready(out)
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        best = min(best, time.perf_counter() - t0)
    del out
    return best


def peak_mb():
    try:
        s = jax.devices()[0].memory_stats() or {}
        return s.get("peak_bytes_in_use", 0) / 1e6
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracers", type=int, default=NTRANSPORT)
    args = ap.parse_args()
    nt = args.tracers

    dev = jax.devices()[0]
    print(f"device: {dev.device_kind if hasattr(dev, 'device_kind') else dev}")
    print(f"tracers: {nt}  dt: {DT} s  (advection only: pressure + X + Y + Z)\n")
    print(
        f"{'domain':>18} {'grid':>16} {'cells':>9} {'cell-tr':>9} "
        f"{'press':>8} {'step':>9} {'Mct/s':>8} {'peakMB':>8}"
    )
    print("-" * 96)

    for name, (nx, ny, nz) in DOMAINS:
        grid = Grid(nx, ny, nz, dx=36000.0)
        try:
            q, met = make_inputs(nx, ny, nz, nt)
            step = jax.jit(lambda qq, mm, g=grid: advect3d(qq, mm, g, DT, topk=1)[0])
            press = jax.jit(lambda mm, g=grid: pressure_pre_update(mm, g, DT))
            t_press = timeit(press, met)
            t_step = timeit(step, q, met)
            cells = nx * ny * nz
            ct = cells * nt
            print(
                f"{name:>18} {f'{nx}x{ny}x{nz}':>16} {cells / 1e6:8.2f}M "
                f"{ct / 1e6:8.1f}M {t_press * 1e3:7.2f}ms {t_step * 1e3:8.2f}ms "
                f"{ct / t_step / 1e6:8.1f} {peak_mb():8.0f}"
            )
            del q, met, step, press
        except Exception as exc:
            msg = str(exc).split("\n")[0][:60]
            print(
                f"{name:>18} {f'{nx}x{ny}x{nz}':>16} {'':>9} {'':>9} {'--':>8} {'FAILED':>9}  {msg}"
            )
        gc.collect()

    print("\nNote: 'press' is the tracer-independent pressure pre-update, which is")
    print("computed once per step regardless of tracer count. 'Mct/s' is millions")
    print("of cell-tracers advected per second through all three directions.")


if __name__ == "__main__":
    main()
