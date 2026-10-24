"""Runtime of one transport step against grid size and against tracer count,
on the GPU and on the CPU.

Two sweeps, each timing three jitted functions on the same inputs:

* ``advection`` -- :func:`mint.advect3d` (pressure pre-update plus
  the X, Y and Z Walcek sweeps);
* ``diffusion`` -- :func:`mint.vertical_diffusion` (the implicit Kz
  solve, REAM's three sub-cycles);
* ``mint`` -- the full :func:`mint.mint` step (advection, negative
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
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import mint

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import figstyle as fs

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
    values; they only need to be in range.
    """
    rng = np.random.default_rng(seed)

    def f(*s):
        return rng.random(s)

    dp = 18.0 + 4.0 * f(nx, ny, nz)
    dzq_1d = np.geomspace(1500.0, 40.0, nz)
    adv = mint.AdvectionMet(
        ub=(f(nx + 1, ny, nz) - 0.5) * 30.0,
        vb=(f(nx, ny + 1, nz) - 0.5) * 30.0,
        wb=(f(nx, ny, nz) - 0.5) * 2.0e-5,
        dp=dp,
        psb=dp.sum(axis=2),
        xmsf=0.95 + 0.1 * f(nx, ny),
    )
    prof = 50.0 / (1.0 + np.exp(-(np.arange(nz) - (nz - 8)) * 0.8))
    dif = mint.DiffusionMet(
        dzq=np.broadcast_to(dzq_1d, (nx, ny, nz)).copy(),
        xzb=np.broadcast_to(prof, (nx, ny, nz)) * (0.5 + f(nx, ny, nz)),
        den=dp / dzq_1d * 2.5e23,
    )
    met = mint.TransportMet(advection=adv, diffusion=dif)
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


CPU_CHUNK = None  # --cpu-chunk: tracer chunk on the CPU too (host memory), None = whole
STREAM = False  # --gpu-stream: state stays on the host; each chunk goes over and back


def first_chunk(kind, cells, nt, platform):
    if platform != "gpu":
        return nt if CPU_CHUNK is None else min(nt, CPU_CHUNK)
    chunk = nt
    while chunk > 1 and chunk * cells > GPU_CT_BUDGET[kind]:
        chunk = -(-chunk // 2)
    return chunk


def step_fns(grid, topk=2):
    return {
        "mint": jax.jit(lambda q, m: mint.mint(q, m, grid, DT, topk=topk, fluxes=False)[0]),
        "advection": jax.jit(
            lambda q, m: mint.advect3d(q, m.advection, grid, DT, topk=topk, fluxes=False)[0]
        ),
        "diffusion": jax.jit(lambda q, m: mint.vertical_diffusion(q, m.diffusion, DT)[0]),
    }


# --------------------------------------------------------------------- timing
def _is_oom(exc):
    s = str(exc)
    return "RESOURCE_EXHAUSTED" in s or "out of memory" in s.lower()


def time_chunked(fn, q, met, chunk, repeat, warmup):
    """Run ``fn`` over ``q`` (a host array) in tracer chunks: ``warmup``
    untimed calls (the first also compiles, and its time is returned as
    ``compile_s``), then ``repeat`` timed ones. Returns (compile_s, best_s).
    The chunks are put on the device before the clock starts.
    """
    nt = q.shape[3]
    if STREAM:
        # The state does not fit on the device: keep it on the host and time the
        # transfers too (each chunk to the device, stepped, and back).
        chunks = [np.ascontiguousarray(q[..., i : i + chunk]) for i in range(0, nt, chunk)]

        def run():
            for c in chunks:
                np.asarray(fn(jax.device_put(c), met))
    else:
        chunks = [jax.device_put(q[..., i : i + chunk]) for i in range(0, nt, chunk)]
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


def bench(cases, repeat, warmup, label, platform, device, max_step_s, path, keep=()):
    """``cases`` is a list of (nx, ny, nz, nt), in increasing size. The CSV at
    ``path`` is rewritten after every case, so a crash loses nothing done.
    ``keep``: rows already in that CSV to write back alongside the new ones
    (``--tracers`` adds points without rerunning the rest).
    """
    rows, skip = [], set()
    keep = list(keep)
    print(f"\n== {label} ({platform}) ==")
    print(
        f"{'grid':>14} {'nt':>5} {'cells':>9} {'kind':>10} {'chunk':>6} "
        f"{'compile':>9} {'step':>11} {'Mct/s':>8}"
    )
    for nx, ny, nz, nt in cases:
        todo = [k for k in KINDS if k not in skip]
        if not todo:
            break
        grid = mint.Grid(nx, ny, nz, dx=36000.0)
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
                print(
                    f"{f'{nx}x{ny}x{nz}':>14} {nt:5d} {'':>9} {kind:>10} FAILED: "
                    f"{str(exc).splitlines()[0][:60]}"
                )
                continue
            cells = nx * ny * nz
            row = dict(
                platform=platform,
                device=device,
                nx=nx,
                ny=ny,
                nz=nz,
                nt=nt,
                cells=cells,
                kind=kind,
                chunk=chunk,
                compile_s=comp,
                step_s=t,
                mct_per_s=cells * nt / t / 1e6,
            )
            rows.append(row)
            write_csv(keep + rows, path)
            print(
                f"{f'{nx}x{ny}x{nz}':>14} {nt:5d} {cells / 1e6:8.3f}M {kind:>10} "
                f"{chunk:6d} {comp:8.2f}s {t * 1e3:9.1f}ms {row['mct_per_s']:8.1f}",
                flush=True,
            )
            if t > max_step_s:
                skip.add(kind)
                print(
                    f"{'':>14} {kind}: {t:.0f} s per step > {max_step_s:g} s budget; "
                    "skipping larger cases"
                )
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
# Okabe-Ito colours carry the component; the platform is carried by line style and marker
# fill, so identity never rests on colour alone.
COLOR = {"mint": fs.BLUE, "advection": fs.VERMILLION, "diffusion": fs.GREEN}
MARKER = {"mint": "o", "advection": "s", "diffusion": "^"}
LABEL = {"mint": "full step (mint)", "advection": "advection", "diffusion": "Kz diffusion"}
GREY = "#52514e"


# Tracer counts at or above this ran with the state outside the device's memory
# (GPU: streamed from the host; CPU: chunked), so they are drawn faded (--tracers).
MEMBOUND_NT = 1000
MB_ALPHA = 0.35


def _series(rows, kind, xkey):
    r = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r[xkey])
    return {x[xkey]: x for x in r}


def _plot(gpu, cpu, xkey, xlabel, path, top_ticks=None):
    import matplotlib
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter

    fig = fs.figure(width=fs.FULL, aspect=0.47 if top_ticks else 0.43)
    ax1, ax2 = fig.subplots(1, 2)
    ringed = False
    for kind in KINDS:
        for rows, dev in ((gpu, "GPU"), (cpu, "CPU")):
            s = _series(rows, kind, xkey)
            if not s:
                continue
            x = np.array(sorted(s))
            t = np.array([s[v]["step_s"] for v in x]) * 1e3
            chunked = np.array([s[v]["chunk"] < s[v]["nt"] for v in x])
            gpu_dev = dev == "GPU"
            # Memory-bound points (the state does not fit: streamed / chunked from host
            # memory) are drawn faded and dotted so they don't read as the same regime.
            mb = x >= MEMBOUND_NT if xkey == "nt" else np.zeros(len(x), bool)
            line = dict(
                color=COLOR[kind],
                marker=MARKER[kind],
                markersize=3.5,
                linewidth=1.0,
                markerfacecolor=COLOR[kind] if gpu_dev else "white",
                markeredgecolor="white" if gpu_dev else COLOR[kind],
                markeredgewidth=0.4 if gpu_dev else 0.8,
            )
            ax1.plot(x[~mb], t[~mb], linestyle="-" if gpu_dev else "--", **line)
            if mb.any():
                k0 = max(int(np.argmax(mb)) - 1, 0)  # link from the last normal point
                ax1.plot(x[k0:], t[k0:], linestyle=":", alpha=MB_ALPHA, **{**line, "marker": None})
                ax1.plot(x[mb], t[mb], linestyle="none", alpha=MB_ALPHA, **line)
            ring = chunked & ~mb
            if ring.any():
                ringed = True
                ax1.plot(
                    x[ring],
                    t[ring],
                    linestyle="none",
                    marker="o",
                    markersize=7,
                    markerfacecolor="none",
                    markeredgecolor=COLOR[kind],
                    markeredgewidth=0.5,
                )

        # GPU speed-up where both platforms measured the same case
        sg, sc = _series(gpu, kind, xkey), _series(cpu, kind, xkey)
        common = np.array(sorted(set(sg) & set(sc)))
        if len(common):
            su = np.array([sc[v]["step_s"] / sg[v]["step_s"] for v in common])
            mb = common >= MEMBOUND_NT if xkey == "nt" else np.zeros(len(common), bool)
            line = dict(
                color=COLOR[kind],
                marker=MARKER[kind],
                markersize=3.5,
                linewidth=1.0,
                markeredgecolor="white",
                markeredgewidth=0.4,
            )
            ax2.plot(common[~mb], su[~mb], label=LABEL[kind], **line)
            if mb.any():
                k0 = max(int(np.argmax(mb)) - 1, 0)
                ax2.plot(
                    common[k0:], su[k0:], linestyle=":", alpha=MB_ALPHA, **{**line, "marker": None}
                )
                ax2.plot(common[mb], su[mb], linestyle="none", alpha=MB_ALPHA, **line)

    if xkey == "nt" and any(r["nt"] >= MEMBOUND_NT for r in gpu + cpu):
        for ax in (ax1, ax2):
            ax.axvspan(MEMBOUND_NT / 1.45, MEMBOUND_NT * 1.45, color=GREY, alpha=0.1, lw=0)
            ax.text(
                MEMBOUND_NT,
                0.02,
                "memory-\nbound",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=6,
                color=GREY,
            )

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.spines["top"].set_visible(False)
    ax1.set_ylabel("wall-clock time per step (ms)")
    ax2.set_ylabel("GPU speed-up, CPU time / GPU time (1)")
    ax2.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.yaxis.set_minor_formatter(NullFormatter())
    fs.panel_label(ax1, 0, inside=True)
    fs.panel_label(ax2, 1, inside=True)
    handles = [
        Line2D(
            [],
            [],
            color=COLOR[k],
            marker=MARKER[k],
            linewidth=1.0,
            markersize=3.5,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label=LABEL[k],
        )
        for k in KINDS
    ]
    handles += [
        Line2D([], [], color=GREY, linestyle="-", linewidth=1.0, label="GPU"),
        Line2D(
            [],
            [],
            color=GREY,
            linestyle="--",
            linewidth=1.0,
            marker="o",
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor=GREY,
            label="CPU",
        ),
    ]
    if ringed:
        handles.append(
            Line2D(
                [],
                [],
                color=GREY,
                linestyle="none",
                marker="o",
                markersize=7,
                markerfacecolor="none",
                markeredgewidth=0.5,
                label="GPU, tracer chunks",
            )
        )
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), columnspacing=1.2)
    if top_ticks:
        for ax in (ax1, ax2):
            sec = ax.secondary_xaxis("top")
            sec.set_xticks([c for _, c in top_ticks], labels=[lab for lab, _ in top_ticks])
            sec.tick_params(labelsize=6, length=2, width=0.5)
            sec.set_xlabel("horizontal grid (cells per side)", fontsize=7)
            sec.spines["top"].set_linewidth(0.5)
    fs.save(fig, path)
    print(f"wrote {path}")


def plot_all():
    def csvp(s, p):
        return os.path.join(OUT, f"scaling_{s}_{p}.csv")

    g_gpu, g_cpu = read_csv(csvp("grid", "gpu")), read_csv(csvp("grid", "cpu"))
    if g_gpu or g_cpu:
        sizes = sorted({(r["nx"], r["cells"]) for r in g_gpu + g_cpu})
        ticks = [(f"{n}²", c) for n, c in sizes if n in (25, 50, 100, 200, 400)]
        _plot(
            g_gpu,
            g_cpu,
            "cells",
            "number of grid cells (1)",
            os.path.join(OUT, "runtime_vs_grid.png"),
            top_ticks=ticks,
        )
    t_gpu, t_cpu = read_csv(csvp("tracers", "gpu")), read_csv(csvp("tracers", "cpu"))
    if t_gpu or t_cpu:
        _plot(
            t_gpu,
            t_cpu,
            "nt",
            "number of tracers (1)",
            os.path.join(OUT, "runtime_vs_tracers.png"),
        )


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="untimed calls per case before timing; the first compiles",
    )
    ap.add_argument("--repeat", type=int, default=5, help="timed calls per case (best kept)")
    ap.add_argument(
        "--max-step-seconds",
        type=float,
        default=None,
        help="skip larger cases once a step exceeds this (default: none on GPU, 10 s on CPU)",
    )
    ap.add_argument(
        "--max-grid",
        type=int,
        default=None,
        help="largest nx = ny in the grid sweep (default: 250 on GPU, where "
        "a 12 GB card runs out of room for 52 tracers, none on CPU)",
    )
    ap.add_argument(
        "--max-tracers",
        type=int,
        default=None,
        help="largest tracer count in the tracer sweep (default: 384 on GPU, "
        "beyond which a 12 GB card is left chunking, none on CPU)",
    )
    ap.add_argument(
        "--tracers",
        type=int,
        nargs="+",
        default=None,
        help="run only these tracer counts on the fixed grid and merge them "
        "into the existing scaling_tracers CSV (other rows kept)",
    )
    ap.add_argument(
        "--cpu-chunk",
        type=int,
        default=None,
        help="on the CPU, run the tracers in chunks of this size (host memory); "
        "recorded in the CSV's chunk column",
    )
    ap.add_argument(
        "--gpu-stream",
        action="store_true",
        help="keep the state on the host and stream tracer chunks through the "
        "GPU, transfers included in the step time (for states that do not "
        "fit on the card)",
    )
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--only", choices=("grid", "tracers"))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    global CPU_CHUNK, STREAM
    CPU_CHUNK = args.cpu_chunk
    STREAM = args.gpu_stream

    if args.tracers and not args.plot_only:
        dev = jax.devices()[0]
        platform = "gpu" if dev.platform in ("gpu", "cuda", "rocm") else dev.platform
        device = cpu_name() if platform == "cpu" else getattr(dev, "device_kind", str(dev))
        path = os.path.join(OUT, f"scaling_tracers_{platform}.csv")
        keep = [r for r in read_csv(path) if r["nt"] not in args.tracers]
        print(f"platform {platform}: {device}   jax {jax.__version__}; keeping {len(keep)} rows")
        bench(
            [(*FIXED_GRID, nt) for nt in sorted(args.tracers)],
            args.repeat,
            max(1, args.warmup),
            "tracer points, grid {}x{}x{}".format(*FIXED_GRID),
            platform,
            device,
            float("inf"),
            path,
            keep=keep,
        )
        plot_all()
        return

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
            bench(
                [(n, n, NZ, NT_GRID_SWEEP) for n in sizes],
                repeat,
                warmup,
                f"grid sweep, nt = {NT_GRID_SWEEP}",
                platform,
                device,
                budget,
                os.path.join(OUT, f"scaling_grid_{platform}.csv"),
            )
        if args.only in (None, "tracers"):
            tcap = args.max_tracers or (384 if platform == "gpu" else max(TRACER_COUNTS))
            bench(
                [(*FIXED_GRID, nt) for nt in TRACER_COUNTS if nt <= tcap],
                repeat,
                warmup,
                "tracer sweep, grid {}x{}x{}".format(*FIXED_GRID),
                platform,
                device,
                budget,
                os.path.join(OUT, f"scaling_tracers_{platform}.csv"),
            )
    plot_all()


if __name__ == "__main__":
    main()
