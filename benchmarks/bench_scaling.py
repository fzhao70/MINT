# ruff: noqa: BLE001
"""Runtime of one transport step against grid size and against tracer count,
on the GPU and on the CPU.

Two sweeps, each timing three jitted functions on the same inputs:

* ``advection`` -- :func:`chem_transport.advect3d` (pressure pre-update plus
  the X, Y and Z Walcek sweeps);
* ``diffusion`` -- :func:`chem_transport.vertical_diffusion` (the implicit Kz
  solve, REAM's three sub-cycles);
* ``mint`` -- the full :func:`chem_transport.mint` step (advection, negative
  floor, diffusion tendency, boundary save/restore).

Sweep 1 holds ``nt = 52`` (REAM's ``NTRANSPORT``) and ``nz = 35`` and grows a
square horizontal domain. Sweep 2 holds the grid at 150x150x35 and grows the
tracer count.

Everything runs with the library defaults -- float64 state, float32 sweeps and
solve -- and ``fluxes=False``. Each case gets ``--warmup`` (10) untimed calls,
the first of which compiles and is recorded as the compile time, then the best
of ``--repeat`` (5) timed calls, each synchronised with ``block_until_ready``.

The platform is whatever JAX runs on, so the two devices are two processes::

    python benchmarks/bench_scaling.py                       # GPU (default JAX)
    JAX_PLATFORMS=cpu python benchmarks/bench_scaling.py     # CPU
    python benchmarks/bench_scaling.py --plot-only           # figures from both

On the GPU a case that does not fit in memory runs as sequential chunks over
the tracer axis (tracers are independent). The chunk is chosen up front from a
measured cell-tracer budget per call (``GPU_CT_BUDGET``), halving further only
if it still does not fit, and is recorded in the CSV. The full state stays on
the host; only the chunks are put on the device, before the clock starts. On the CPU, once a function takes longer than
``--max-step-seconds`` per step, the larger cases of that sweep are skipped for
it.

Output: benchmarks/output/scaling_{grid,tracers}_{gpu,cpu}.csv,
        runtime_vs_grid.png, runtime_vs_tracers.png
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import chem_transport as ct

DT = 300.0
NZ = 35
NT_GRID_SWEEP = 52
GRID_SIZES = (25, 50, 75, 100, 125, 150, 200, 250, 300, 350, 400)
FIXED_GRID = (150, 150, 35)
TRACER_COUNTS = (1, 2, 4, 8, 16, 32, 52, 64, 100, 128, 200, 256, 384, 512)
KINDS = ("mint", "advection", "diffusion")

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


# --------------------------------------------------------------------- inputs
def make_met(nx, ny, nz, seed=0):
    """Random but physically scaled met: winds up to 15 m/s, a PBL-shaped Kz,
    ``den*dzq`` proportional to ``dp``. Throughput does not depend on the
    values; they only need to be in range."""
    rng = np.random.default_rng(seed)
    f = lambda *s: rng.random(s)
    dp = 18.0 + 4.0 * f(nx, ny, nz)
    dzq_1d = np.geomspace(1500.0, 40.0, nz)
    adv = ct.AdvectionMet(
        ub=(f(nx + 1, ny, nz) - 0.5) * 30.0,
        vb=(f(nx, ny + 1, nz) - 0.5) * 30.0,
        wb=(f(nx, ny, nz) - 0.5) * 2.0e-5,
        dp=dp,
        psb=dp.sum(axis=2),
        xmsf=0.95 + 0.1 * f(nx, ny),
    )
    prof = 50.0 / (1.0 + np.exp(-(np.arange(nz) - (nz - 8)) * 0.8))
    dif = ct.DiffusionMet(
        dzq=np.broadcast_to(dzq_1d, (nx, ny, nz)).copy(),
        xzb=np.broadcast_to(prof, (nx, ny, nz)) * (0.5 + f(nx, ny, nz)),
        den=dp / dzq_1d * 2.5e23,
    )
    met = ct.TransportMet(advection=adv, diffusion=dif)
    return jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), met)


def make_state(nx, ny, nz, nt, seed=1):
    """On the host: only the tracer chunks being timed go to the device."""
    rng = np.random.default_rng(seed)
    return 0.5 + rng.random((nx, ny, nz, nt))


# Largest cell-tracer count per device call that fits a 12 GB card with the
# full state kept on the host, measured: mint and advection ran 73M and failed
# at 114M, diffusion ran 114M. Choosing the chunk up front avoids the
# out-of-memory retries, which fragment device memory until nothing fits.
GPU_CT_BUDGET = {"mint": 64e6, "advection": 64e6, "diffusion": 128e6}


def first_chunk(kind, cells, nt, platform):
    if platform != "gpu":
        return nt
    chunk = nt
    while chunk > 1 and chunk * cells > GPU_CT_BUDGET[kind]:
        chunk = -(-chunk // 2)
    return chunk


def step_fns(grid):
    return {
        "mint": jax.jit(lambda q, m: ct.mint(q, m, grid, DT, fluxes=False)[0]),
        "advection": jax.jit(lambda q, m: ct.advect3d(q, m.advection, grid, DT,
                                                      fluxes=False)[0]),
        "diffusion": jax.jit(lambda q, m: ct.vertical_diffusion(q, m.diffusion, DT)[0]),
    }


# --------------------------------------------------------------------- timing
def _is_oom(exc):
    s = str(exc)
    return "RESOURCE_EXHAUSTED" in s or "out of memory" in s.lower()


def time_chunked(fn, q, met, chunk, repeat, warmup):
    """Run ``fn`` over ``q`` (a host array) in tracer chunks: ``warmup``
    untimed calls (the first also compiles, and its time is returned as
    ``compile_s``), then ``repeat`` timed ones. Returns (compile_s, best_s).
    The chunks are put on the device before the clock starts."""
    nt = q.shape[3]
    chunks = [jax.device_put(q[..., i:i + chunk]) for i in range(0, nt, chunk)]
    jax.block_until_ready(chunks)

    def run():
        jax.block_until_ready([fn(c, met) for c in chunks])

    t0 = time.perf_counter()
    run()  # compiles every distinct chunk shape
    compile_s = time.perf_counter() - t0
    for _ in range(warmup - 1):
        run()
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - t0)
    return compile_s, best


def time_case(fn, q, met, repeat, warmup, chunk):
    """Time with the given tracer chunk, halving only if it still does not fit."""
    while True:
        try:
            c, t = time_chunked(fn, q, met, chunk, repeat, warmup)
            return chunk, c, t
        except Exception as exc:
            if not _is_oom(exc) or chunk == 1:
                raise
            jax.clear_caches()
            gc.collect()
            chunk = -(-chunk // 2)


def bench(cases, repeat, warmup, label, platform, device, max_step_s, path):
    """``cases`` is a list of (nx, ny, nz, nt), in increasing size. The CSV at
    ``path`` is rewritten after every case, so a crash loses nothing done."""
    rows, skip = [], set()
    print(f"\n== {label} ({platform}) ==")
    print(f"{'grid':>14} {'nt':>5} {'cells':>9} {'kind':>10} {'chunk':>6} "
          f"{'compile':>9} {'step':>11} {'Mct/s':>8}")
    for nx, ny, nz, nt in cases:
        todo = [k for k in KINDS if k not in skip]
        if not todo:
            break
        grid = ct.Grid(nx, ny, nz, dx=36000.0, topk=2)
        try:
            met = make_met(nx, ny, nz)
        except Exception as exc:
            print(f"{f'{nx}x{ny}x{nz}':>14} FAILED building met: {str(exc)[:60]}")
            break
        q = make_state(nx, ny, nz, nt)
        fns = step_fns(grid)
        for kind in todo:
            try:
                chunk0 = first_chunk(kind, nx * ny * nz, nt, platform)
                chunk, comp, t = time_case(fns[kind], q, met, repeat, warmup, chunk0)
            except Exception as exc:
                print(f"{f'{nx}x{ny}x{nz}':>14} {nt:5d} {'':>9} {kind:>10} FAILED: "
                      f"{str(exc).splitlines()[0][:60]}")
                continue
            cells = nx * ny * nz
            row = dict(platform=platform, device=device, nx=nx, ny=ny, nz=nz, nt=nt,
                       cells=cells, kind=kind, chunk=chunk, compile_s=comp, step_s=t,
                       mct_per_s=cells * nt / t / 1e6)
            rows.append(row)
            write_csv(rows, path)
            print(f"{f'{nx}x{ny}x{nz}':>14} {nt:5d} {cells / 1e6:8.3f}M {kind:>10} "
                  f"{chunk:6d} {comp:8.2f}s {t * 1e3:9.1f}ms {row['mct_per_s']:8.1f}",
                  flush=True)
            if t > max_step_s:
                skip.add(kind)
                print(f"{'':>14} {kind}: {t:.0f} s per step > {max_step_s:g} s budget; "
                      "skipping larger cases")
        del q, met, fns
        jax.clear_caches()
        gc.collect()
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("nx", "ny", "nz", "nt", "cells", "chunk"):
            r[k] = int(r[k])
        for k in ("compile_s", "step_s", "mct_per_s"):
            r[k] = float(r[k])
    return rows


def cpu_name():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "CPU"


# --------------------------------------------------------------------- plots
# Categorical slots 1-3 of the reference palette (blue, orange, aqua) carry the
# component; the platform is carried by line style and marker fill, so identity
# never rests on colour alone.
COLOR = {"mint": "#2a78d6", "advection": "#eb6834", "diffusion": "#1baf7a"}
MARKER = {"mint": "o", "advection": "s", "diffusion": "^"}
LABEL = {"mint": "full step (mint)", "advection": "advection", "diffusion": "Kz diffusion"}
INK, INK2, GRID_INK, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style_axes(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID_INK, linewidth=0.6)
    ax.grid(True, which="minor", color=GRID_INK, linewidth=0.3, alpha=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8.5)


def _series(rows, kind, xkey):
    r = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r[xkey])
    return {x[xkey]: x for x in r}


def _plot(gpu, cpu, xkey, xlabel, title, path, top_ticks=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    fig.patch.set_facecolor(SURF)
    ends = []
    for kind in KINDS:
        for rows, dev in ((gpu, "GPU"), (cpu, "CPU")):
            s = _series(rows, kind, xkey)
            if not s:
                continue
            x = np.array(sorted(s))
            t = np.array([s[v]["step_s"] for v in x]) * 1e3
            chunked = np.array([s[v]["chunk"] < s[v]["nt"] for v in x])
            gpu_dev = dev == "GPU"
            ax1.plot(x, t, color=COLOR[kind], marker=MARKER[kind], markersize=5,
                     linewidth=1.8 if gpu_dev else 1.3, linestyle="-" if gpu_dev else "--",
                     markerfacecolor=COLOR[kind] if gpu_dev else SURF,
                     markeredgecolor=SURF if gpu_dev else COLOR[kind],
                     markeredgewidth=1.0 if gpu_dev else 1.2)
            if chunked.any():
                ax1.plot(x[chunked], t[chunked], linestyle="none", marker="o",
                         markersize=10, markerfacecolor="none",
                         markeredgecolor=COLOR[kind], markeredgewidth=0.8)
            if kind == "mint":
                ends.append((x[-1], t[-1], dev))

        # GPU speed-up where both platforms measured the same case
        sg, sc = _series(gpu, kind, xkey), _series(cpu, kind, xkey)
        common = sorted(set(sg) & set(sc))
        if common:
            su = [sc[v]["step_s"] / sg[v]["step_s"] for v in common]
            ax2.plot(common, su, color=COLOR[kind], marker=MARKER[kind], markersize=5,
                     linewidth=1.8, markeredgecolor=SURF, label=LABEL[kind])
            ax2.annotate(f"{su[-1]:.0f}x", (common[-1], su[-1]), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8, color=INK2)

    for xe, te, dev in ends:
        txt = f"{te / 1e3:.1f} s" if te >= 1e3 else f"{te:.0f} ms"
        ax1.annotate(f"{dev} {txt}", (xe, te), xytext=(6, 0), textcoords="offset points",
                     va="center", fontsize=8, color=INK2)

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        _style_axes(ax)
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK)
    ax1.set_yscale("log")
    ax2.set_yscale("log")
    ax1.set_ylabel("wall-clock time per step (ms)", fontsize=9.5, color=INK)
    ax2.set_ylabel("GPU speed-up (CPU time / GPU time)", fontsize=9.5, color=INK)
    from matplotlib.ticker import FixedLocator, NullFormatter
    ax2.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_title("(a) Runtime of one 300 s step", fontsize=10, color=INK, loc="left")
    ax2.set_title("(b) GPU speed-up over the CPU", fontsize=10, color=INK, loc="left")
    handles = [Line2D([], [], color=COLOR[k], marker=MARKER[k], linewidth=1.8,
                      markeredgecolor=SURF, label=LABEL[k]) for k in KINDS]
    handles += [Line2D([], [], color=INK2, linestyle="-", linewidth=1.8, label="GPU"),
                Line2D([], [], color=INK2, linestyle="--", linewidth=1.3, marker="o",
                       markerfacecolor=SURF, markeredgecolor=INK2, label="CPU")]
    ax1.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    if top_ticks:
        for ax in (ax1, ax2):
            sec = ax.secondary_xaxis("top")
            sec.set_xticks([c for _, c in top_ticks], labels=[lab for lab, _ in top_ticks])
            sec.tick_params(labelsize=7.5, colors=INK2, length=2)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    gdev = gpu[0]["device"] if gpu else "GPU"
    cdev = cpu[0]["device"] if cpu else "CPU"
    fig.text(0.01, 0.028, f"GPU: {gdev} (12 GB).  CPU: {cdev} (JAX CPU backend, all "
             "cores).  float64 state, float32 sweeps and solve; best of 5 timed steps after "
             "10 warm-ups.", fontsize=7, color=INK2)
    fig.text(0.01, 0.006, "Ringed: run in tracer chunks to fit GPU memory. The GPU sweeps "
             "stop at the 12 GB card's limit (250x250 at 52 tracers; 384 tracers at "
             "150x150x35); CPU cases slower than 10 s per step were not run.", fontsize=7,
             color=INK2)
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)
    print(f"wrote {path}")


def plot_all():
    csvp = lambda s, p: os.path.join(OUT, f"scaling_{s}_{p}.csv")
    g_gpu, g_cpu = read_csv(csvp("grid", "gpu")), read_csv(csvp("grid", "cpu"))
    if g_gpu or g_cpu:
        sizes = sorted({(r["nx"], r["cells"]) for r in g_gpu + g_cpu})
        ticks = [(f"{n}²", c) for n, c in sizes if n in (25, 50, 100, 200, 400)]
        _plot(g_gpu, g_cpu, "cells", f"grid cells (nx = ny, nz = {NZ})",
              f"Runtime vs grid size  ({NT_GRID_SWEEP} tracers, nz = {NZ}, dt = 300 s)",
              os.path.join(OUT, "runtime_vs_grid.png"), top_ticks=ticks)
    t_gpu, t_cpu = read_csv(csvp("tracers", "gpu")), read_csv(csvp("tracers", "cpu"))
    if t_gpu or t_cpu:
        _plot(t_gpu, t_cpu, "nt", "number of tracers",
              "Runtime vs number of tracers  (grid {}x{}x{}, dt = 300 s)".format(*FIXED_GRID),
              os.path.join(OUT, "runtime_vs_tracers.png"))


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=10,
                    help="untimed calls per case before timing; the first compiles")
    ap.add_argument("--repeat", type=int, default=5, help="timed calls per case (best kept)")
    ap.add_argument("--max-step-seconds", type=float, default=None,
                    help="skip larger cases once a step exceeds this (default: none on "
                         "GPU, 10 s on CPU)")
    ap.add_argument("--max-grid", type=int, default=None,
                    help="largest nx = ny in the grid sweep (default: 250 on GPU, where "
                         "a 12 GB card runs out of room for 52 tracers, none on CPU)")
    ap.add_argument("--max-tracers", type=int, default=None,
                    help="largest tracer count in the tracer sweep (default: 384 on GPU, "
                         "beyond which a 12 GB card is left chunking, none on CPU)")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--only", choices=("grid", "tracers"))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if not args.plot_only:
        dev = jax.devices()[0]
        platform = "gpu" if dev.platform in ("gpu", "cuda", "rocm") else dev.platform
        device = cpu_name() if platform == "cpu" else getattr(dev, "device_kind", str(dev))
        repeat, warmup = args.repeat, max(1, args.warmup)
        budget = args.max_step_seconds or (10.0 if platform == "cpu" else float("inf"))
        print(f"platform {platform}: {device}   jax {jax.__version__}")
        if args.only in (None, "grid"):
            cap = args.max_grid or (250 if platform == "gpu" else max(GRID_SIZES))
            sizes = [n for n in GRID_SIZES if n <= cap]
            bench([(n, n, NZ, NT_GRID_SWEEP) for n in sizes], repeat, warmup,
                  f"grid sweep, nt = {NT_GRID_SWEEP}", platform, device, budget,
                  os.path.join(OUT, f"scaling_grid_{platform}.csv"))
        if args.only in (None, "tracers"):
            tcap = args.max_tracers or (384 if platform == "gpu" else max(TRACER_COUNTS))
            bench([(*FIXED_GRID, nt) for nt in TRACER_COUNTS if nt <= tcap], repeat, warmup,
                  "tracer sweep, grid {}x{}x{}".format(*FIXED_GRID), platform, device,
                  budget, os.path.join(OUT, f"scaling_tracers_{platform}.csv"))
    plot_all()


if __name__ == "__main__":
    main()
