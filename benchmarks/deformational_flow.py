"""Deformational flow (LeVeque 1996) on a closed square: convergence, shape and mixing.

The standard two-dimensional deformational-flow test of an advection scheme. The flow is the
swirling flow of LeVeque (1996)

    u =  sin^2(pi x) sin(2 pi y) cos(pi t / T),
    v = -sin^2(pi y) sin(2 pi x) cos(pi t / T),        (x, y) in [0, 1]^2,

which has zero normal velocity on the whole boundary and reverses at ``t = T / 2``, so that at
``t = T`` the exact solution is the initial field. Every difference after one period is scheme
error. The winds come from the stream function ``psi = sin^2(pi x) sin^2(pi y) cos(pi t / T) /
pi`` at the cell corners, in the way ``mass_conservation.py`` builds its closed flow, so they are
non-divergent in MINT's own discretisation and the pressure pre-update leaves ``dp`` unchanged
(checked at start-up). In time the wind of a step is the time mean of ``cos(pi t / T)`` over the
step.

Set-up. The physical square is the ``M x M`` block of interior cells; MINT's held ring around it
(``M + 2`` cells per side) is outside the flow and has no normal wind. ``nz = 4`` layers of
equal, constant pressure thickness, ``topk = 1``, no vertical wind and no diffusion
(``idifu=False``). The three transported layers start identical but do not stay so: a
difference of one unit in the last place can flip Walcek's extremum switch, and the layers then
differ by up to ~1e-2 after a few steps, in float64 too. Every metric is therefore taken on one
layer, the lowest (:func:`interior`). ``mint.mint`` is the driver;
the sweeps run in float32 and the state in float64, MINT's default, unless ``--sweeps float64``.
The time step is set from the maximum Courant number (``--courant``, default 0.5, the peak of
the wind at ``t = 0``); a number above 0.9 is split into ``nsub`` sub-steps.

Tracers (cell-centre point values, so the discrete initial field is the exact solution at
``t = T``):

* ``bell``: cosine bell, radius 0.15 at (0.25, 0.5), background 0.
* ``gaussian``: Gaussian hill, sigma 0.08 at (0.75, 0.5).
* ``cylinder``: Zalesak slotted cylinder, radius 0.15 at (0.5, 0.75), slot 0.05 wide and up to
  0.1 above the centre, values 0 and 1.
* ``q1``, ``q2``: the correlated pair of Lauritzen and Thuburn (2012), ``q1`` a cosine bell on
  a background of 0.1 with peak 1 (radius 0.15 at (0.25, 0.5)) and ``q2 = -0.8 q1^2 + 0.9``.

Metrics per resolution (``M = 32 ... 512`` cells per side, doubling) and tracer:

* the normalised ``l1``, ``l2`` and ``linf`` errors of Lauritzen et al. (2012): the area-weighted
  ``sum|q - q_exact| / sum|q_exact|``, ``sqrt(sum (q - q_exact)^2) / sqrt(sum q_exact^2)`` and
  ``max|q - q_exact| / max|q_exact|`` over the interior cells, at ``t = T``;
* the empirical convergence order between two resolutions, ``log2(e_h / e_{h/2})``;
* the minimum and maximum, and the overshoot and undershoot relative to the initial range,
  ``max(0, max - max_0) / (max_0 - min_0)`` and the same for the minimum;
* the relative change of the tracer mass.

The mixing diagnostics of Lauritzen and Thuburn (2012) are computed for the pair ``q1, q2`` at
every resolution (the paper reports the finest two). Each cell is a point ``(q1, q2)``; at the
start all points are on the curve ``q2 = f(q1)``. The rectangle spanned by the initial ranges of
``q1`` and ``q2`` and the convex hull of the curve (the curve above, the chord between its end
points below, since ``f`` is concave) divide the points into three classes:

* real mixing: inside the hull, ``d = f(q1) - q2``;
* range-preserving unmixing: inside the rectangle but outside the hull, ``d`` the vertical
  distance to the hull;
* overshooting: outside the rectangle, ``d`` the sum of the excesses of ``q1`` and ``q2`` over
  the rectangle, each divided by its range.

Each diagnostic is the mean of ``d`` over all cells (zero outside its class), divided by the
range of ``q2`` for the first two. This follows the structure of the paper's three diagnostics
with this normalisation; compare with its equations before quoting numbers.

Run (GPU job, a few minutes):
    python benchmarks/deformational_flow.py
Smoke test: JAX_PLATFORMS=cpu python benchmarks/deformational_flow.py --quick
Output: benchmarks/output/deformational_flow.json, .npz, .png, .pdf, deformational_flow_mixing.png
(``--quick`` writes ``*_quick.*`` so that a smoke test never replaces a full result).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import mint

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

NZ = 4  # layers; topk = 1 holds the first
TOPK = 1
DP0 = 100.0  # mb, constant layer thickness
L = 1.0e6  # m, side of the square
U0 = 1.0  # m/s, peak wind at t = 0
T_PERIOD = 1.5 * L / U0  # s, the flow reverses at T / 2 (T = 1.5 in the unit square)

TRACERS = ("bell", "gaussian", "cylinder", "q1", "q2")
PAIR = (3, 4)


def curve(q1):
    """The correlation curve of Lauritzen and Thuburn (2012)."""
    return -0.8 * q1**2 + 0.9


def initial_fields(m):
    """``(M + 2, M + 2, NZ, 5)``: the five tracers on the block with its held ring (the ring is
    the same functions evaluated outside the square, where they are the background).
    """
    n = m + 2
    xc = (np.arange(n) - 0.5) / m  # cell i of the square is (i - 1) / M .. i / M
    x, y = np.meshgrid(xc, xc, indexing="ij")
    q = np.zeros((n, n, len(TRACERS)))

    r = np.hypot(x - 0.25, y - 0.5) / 0.15
    bell = np.where(r < 1.0, 0.5 * (1.0 + np.cos(np.pi * r)), 0.0)
    q[..., 0] = bell

    q[..., 1] = np.exp(-((x - 0.75) ** 2 + (y - 0.5) ** 2) / (2 * 0.08**2))

    disc = np.hypot(x - 0.5, y - 0.75) < 0.15
    slot = (np.abs(x - 0.5) < 0.025) & (y < 0.75 + 0.1)
    q[..., 2] = (disc & ~slot).astype(float)

    q[..., 3] = 0.1 + 0.9 * bell
    q[..., 4] = curve(q[..., 3])
    return np.repeat(q[:, :, None, :], NZ, axis=2)


def corner_psi(m):
    """Dimensionless stream function ``sin^2(pi x) sin^2(pi y) / pi`` at the ``(M + 3)^2`` cell
    corners, zero on the boundary of the square and outside it.
    """
    n = m + 2
    xs = np.zeros(n + 1)
    xs[1 : m + 2] = np.arange(m + 1) / m  # corner I is at (I - 1) / M, I = 1 .. M + 1
    s = np.zeros(n + 1)
    s[1 : m + 2] = np.sin(np.pi * xs[1 : m + 2]) ** 2
    return np.outer(s, s) / np.pi


def build_met(m):
    """Base winds (at ``t = 0``) from the corner stream function; multiplied by the time factor
    each step.
    """
    n = m + 2
    dx = L / m
    psi = corner_psi(m)
    scale = U0 * m  # U0 * L / dx
    ub = scale * (psi[:, 1:] - psi[:, :-1])  # (n + 1, n)
    vb = -scale * (psi[1:, :] - psi[:-1, :])  # (n, n + 1)
    ub = np.repeat(ub[:, :, None], NZ, axis=2)
    vb = np.repeat(vb[:, :, None], NZ, axis=2)
    met = mint.AdvectionMet(
        ub=ub,
        vb=vb,
        wb=np.zeros((n, n, NZ)),
        dp=np.full((n, n, NZ), DP0),
        psb=np.full((n, n), DP0 * NZ),
        xmsf=np.ones((n, n)),
    )
    return mint.Grid(n, n, NZ, dx=dx), jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), met)


def time_factors(nsteps):
    """Time mean of ``cos(pi t / T)`` over each of ``nsteps`` equal steps of ``[0, T]``."""
    t = np.linspace(0.0, T_PERIOD, nsteps + 1)
    s = np.sin(np.pi * t / T_PERIOD)
    return (T_PERIOD / (np.pi * (T_PERIOD / nsteps))) * np.diff(s)


def run_resolution(m, courant, sweeps_dtype, keep_snapshots):
    """Integrate one period. Returns the initial field, the field at ``T/2`` and at ``T``."""
    grid, adv = build_met(m)
    dx = L / m
    nsteps = math.ceil(T_PERIOD * U0 / (courant * dx))
    nsteps += nsteps % 2  # an even number, so that T/2 is a step boundary
    dt = T_PERIOD / nsteps
    cmax = float(jnp.abs(adv.ub).max()) * dt / dx
    nsub = max(1, math.ceil(cmax / 0.9))
    facs = jnp.asarray(time_factors(nsteps))
    met_zero = mint.TransportMet(
        advection=adv,
        diffusion=mint.DiffusionMet(
            dzq=jnp.ones(grid.shape), xzb=jnp.zeros(grid.shape), den=jnp.ones(grid.shape)
        ),
    )
    # the pre-update must leave dp alone: the wind is non-divergent in MINT's own discretisation
    tpsz = mint.pressure_pre_update(adv, grid, dt)[2]
    nondiv = float(jnp.abs(tpsz[1:-1, 1:-1] / adv.dp[1:-1, 1:-1] - 1.0).max())

    def one(q, f):
        a = adv._replace(ub=adv.ub * f, vb=adv.vb * f)
        q, _ = mint.mint(
            q,
            met_zero._replace(advection=a),
            grid,
            dt,
            topk=TOPK,
            nsub=nsub,
            idifu=False,
            dtype=sweeps_dtype,
        )
        return q, None

    @jax.jit
    def half(q, fs):
        return lax.scan(one, q, fs)[0]

    q0 = jnp.asarray(initial_fields(m))
    t0 = time.perf_counter()
    qh = half(q0, facs[: nsteps // 2])
    qt = half(qh, facs[nsteps // 2 :])
    jax.block_until_ready(qt)
    wall = time.perf_counter() - t0
    info = dict(
        M=m,
        nsteps=nsteps,
        dt=dt,
        nsub=nsub,
        courant_max=cmax,
        nondivergence=nondiv,
        wall_s=wall,
        layer_spread=[
            float(jnp.abs(qt[1:-1, 1:-1, 1:, t] - qt[1:-1, 1:-1, -1:, t]).max())
            for t in range(len(TRACERS))
        ],
    )
    snap = (np.asarray(q0), np.asarray(qh), np.asarray(qt)) if keep_snapshots else None
    return np.asarray(q0), np.asarray(qt), info, snap


def interior(q):
    """The square, one layer: ``(M, M, nt)``."""
    return q[1:-1, 1:-1, NZ - 1, :]


def errors(q, qe):
    """Normalised l1, l2, linf of Lauritzen et al. (2012); ``q`` and ``qe`` are ``(M, M)``."""
    d = q - qe
    return dict(
        l1=float(np.abs(d).sum() / np.abs(qe).sum()),
        l2=float(np.sqrt((d**2).sum()) / np.sqrt((qe**2).sum())),
        linf=float(np.abs(d).max() / np.abs(qe).max()),
    )


def mixing_diagnostics(q1, q2, q1_0, q2_0, tol=1e-6):
    """Real mixing, range-preserving unmixing and overshooting (module docstring).

    ``tol``: a point within ``tol`` times the range of the rectangle's edge, or of the curve or
    chord, counts as on it. Without it the round-off of the float32 sweeps (1e-8) puts every
    background cell of the pair outside the rectangle.
    """
    lo1, hi1 = q1_0.min(), q1_0.max()
    lo2, hi2 = q2_0.min(), q2_0.max()
    e1, e2 = tol * (hi1 - lo1), tol * (hi2 - lo2)
    top = curve(q1)
    chord = curve(lo1) + (curve(hi1) - curve(lo1)) * (q1 - lo1) / (hi1 - lo1)
    in_rect = (q1 >= lo1 - e1) & (q1 <= hi1 + e1) & (q2 >= lo2 - e2) & (q2 <= hi2 + e2)
    real = in_rect & (q2 >= chord - e2) & (q2 <= top + e2)
    unmix = in_rect & ~real
    d_real = np.where(real, top - q2, 0.0)
    d_unmix = np.where(unmix, np.where(q2 > top, q2 - top, chord - q2), 0.0)
    exc1 = np.maximum(lo1 - q1, 0.0) + np.maximum(q1 - hi1, 0.0)
    exc2 = np.maximum(lo2 - q2, 0.0) + np.maximum(q2 - hi2, 0.0)
    d_over = np.where(~in_rect, exc1 / (hi1 - lo1) + exc2 / (hi2 - lo2), 0.0)
    n = q1.size
    return dict(
        real_mixing=float(d_real.sum() / n / (hi2 - lo2)),
        unmixing=float(d_unmix.sum() / n / (hi2 - lo2)),
        overshooting=float(d_over.sum() / n),
        fraction_real=float(real.mean()),
        fraction_unmixing=float(unmix.mean()),
        fraction_overshooting=float((~in_rect).mean()),
    )


def analyse(m, q0, qt, mix_tol):
    a, b = interior(q0), interior(qt)
    out = {}
    for t, name in enumerate(TRACERS):
        e = errors(b[..., t], a[..., t])
        lo0, hi0 = a[..., t].min(), a[..., t].max()
        rng = hi0 - lo0
        e.update(
            min=float(b[..., t].min()),
            max=float(b[..., t].max()),
            min0=float(lo0),
            max0=float(hi0),
            overshoot=float(max(0.0, b[..., t].max() - hi0) / rng),
            undershoot=float(max(0.0, lo0 - b[..., t].min()) / rng),
            mass_change=float(b[..., t].sum() / a[..., t].sum() - 1.0),
        )
        out[name] = e
    mix = mixing_diagnostics(
        b[..., PAIR[0]], b[..., PAIR[1]], a[..., PAIR[0]], a[..., PAIR[1]], mix_tol
    )
    return out, mix


def add_orders(results, resolutions):
    for name in TRACERS:
        for key in ("l1", "l2", "linf"):
            prev = None
            for m in resolutions:
                r = results[m]["tracers"][name]
                r[f"order_{key}"] = (
                    None if prev is None else float(math.log2(prev / r[key]) if r[key] > 0 else 0.0)
                )
                prev = r[key]


def report(results, resolutions):
    print("\nnormalised l2 error (convergence order to the next-coarser resolution)")
    print(f"{'M':>5} " + " ".join(f"{n:>20}" for n in TRACERS))
    for m in resolutions:
        cells = []
        for n in TRACERS:
            r = results[m]["tracers"][n]
            o = r["order_l2"]
            cells.append(f"{r['l2']:11.3e} ({'--' if o is None else f'{o:5.2f}'})")
        print(f"{m:5d} " + " ".join(f"{c:>20}" for c in cells))
    print("\novershoot / undershoot relative to the initial range, mass change")
    for m in resolutions:
        print(
            f"M={m:4d} "
            + "  ".join(
                f"{n}: +{results[m]['tracers'][n]['overshoot']:.1e} "
                f"-{results[m]['tracers'][n]['undershoot']:.1e} "
                f"dM {results[m]['tracers'][n]['mass_change']:+.1e}"
                for n in TRACERS
            )
        )
    print("\nmixing diagnostics of the pair (real mixing, unmixing, overshooting)")
    for m in resolutions:
        d = results[m]["mixing"]
        print(
            f"M={m:4d}  l_r {d['real_mixing']:.3e}  l_u {d['unmixing']:.3e}  "
            f"l_o {d['overshooting']:.3e}  (cells: {100 * d['fraction_real']:.1f}% real, "
            f"{100 * d['fraction_unmixing']:.2f}% unmixing, "
            f"{100 * d['fraction_overshooting']:.2f}% outside)"
        )


def make_figures(results, resolutions, snap_m, snaps, pairs, stem):
    import figstyle as fs
    import matplotlib.pyplot as plt

    q0, qh, qt = snaps
    cmap, norm = fs.discrete(np.linspace(0.0, 1.0, 11), "viridis", extend="neither")
    fig = fs.figure(width=fs.FULL, height=62 * fs.MM)
    axes = fig.subplots(1, 3)
    for k, (ax, q, name) in enumerate(((axes[0], qh, "t = T/2"), (axes[1], qt, "t = T"))):
        im = ax.imshow(
            q[1:-1, 1:-1, NZ - 1, 2].T,
            origin="lower",
            extent=(0, 1, 0, 1),
            cmap=cmap,
            norm=norm,
        )
        fs.panel_label(ax, k, f"{name}, M = {snap_m}")
        ax.set_xlabel("x (1)")
        ax.set_ylabel("y (1)") if k == 0 else ax.tick_params(labelleft=False)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    fs.colourbar(fig, im, [axes[0], axes[1]], "slotted cylinder (1)", shrink=0.8, pad=0.02)

    ax = axes[2]
    ms = np.array(resolutions, float)
    for t, (name, col, mk) in enumerate(
        (
            ("cosine bell", fs.BLUE, "o"),
            ("Gaussian hill", fs.GREEN, "s"),
            ("slotted cylinder", fs.VERMILLION, "^"),
        )
    ):
        e = [results[m]["tracers"][TRACERS[t]]["l2"] for m in resolutions]
        ax.loglog(ms, e, color=col, marker=mk, label=name)
    e0 = results[resolutions[0]]["tracers"]["bell"]["l2"]
    for p, ls in ((1, ":"), (2, "--")):
        ax.loglog(ms, e0 * (ms[0] / ms) ** p, color=fs.GREY, ls=ls, lw=0.6, label=f"order {p}")
    ax.set_xlabel("cells per side, M (1)")
    ax.set_ylabel("normalised l2 error at t = T (1)")
    ax.set_xticks(ms)
    ax.set_xticklabels([f"{int(v)}" for v in ms])
    ax.minorticks_off()
    ax.legend(loc="lower left")
    fs.panel_label(ax, 2, "convergence")
    path = fs.save(fig, stem + ".png")
    print(f"wrote {path}")

    # scatter of the pair at the two finest resolutions
    fig = fs.figure(width=fs.FULL, height=60 * fs.MM)
    axes = fig.subplots(1, len(pairs), sharey=True)
    axes = np.atleast_1d(axes)
    q1_0 = interior(q0)[..., 3]
    lo1, hi1 = q1_0.min(), q1_0.max()
    xs = np.linspace(lo1, hi1, 100)
    for k, (ax, (m, p1, p2)) in enumerate(zip(axes, pairs)):
        ax.plot(p1, p2, ls="none", marker=".", ms=0.8, color=fs.BLUE, alpha=0.4, rasterized=True)
        ax.plot(xs, curve(xs), color="k", lw=0.6, label="initial curve")
        ax.plot([lo1, hi1], [curve(lo1), curve(hi1)], color="k", lw=0.6, ls="--", label="chord")
        ax.set_xlabel("q1 (1)")
        if k == 0:
            ax.set_ylabel("q2 (1)")
        d = results[m]["mixing"]
        fs.panel_label(ax, k, f"M = {m}")
        ax.text(0.97, 0.97, f"$l_r$ = {d['real_mixing']:.1e}\n$l_u$ = {d['unmixing']:.1e}\n"
                f"$l_o$ = {d['overshooting']:.1e}", transform=ax.transAxes, ha="right", va="top",
                fontsize=6)  # fmt: skip
    axes[0].legend(loc="lower left")
    path = fs.save(fig, stem + "_mixing.png")
    print(f"wrote {path}")
    plt.close("all")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="M = 32, 64, 128 only (CPU smoke test)")
    ap.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    ap.add_argument("--courant", type=float, default=0.5, help="maximum Courant number")
    ap.add_argument("--sweeps", choices=("float32", "float64"), default="float32")
    ap.add_argument("--plot-res", type=int, default=256, help="resolution of the field panels")
    ap.add_argument("--mix-tol", type=float, default=1e-6, help="tolerance of the mixing classes")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    resolutions = [32, 64, 128] if args.quick else sorted(args.resolutions)
    plot_res = min(resolutions, key=lambda m: abs(m - args.plot_res))
    sweeps = jnp.float64 if args.sweeps == "float64" else None
    tag = "_quick" if args.quick else ""
    os.makedirs(OUT, exist_ok=True)
    print(f"device {jax.devices()[0]}; sweeps {args.sweeps}; resolutions {resolutions}")

    results, snaps, pair_points = {}, None, {}
    for m in resolutions:
        q0, qt, info, snap = run_resolution(m, args.courant, sweeps, m == plot_res)
        tr, mix = analyse(m, q0, qt, args.mix_tol)
        results[m] = dict(run=info, tracers=tr, mixing=mix)
        if snap is not None:
            snaps = snap
        b = interior(qt)
        pair_points[m] = (b[..., PAIR[0]].ravel(), b[..., PAIR[1]].ravel())
        print(
            f"M={m:4d}  {info['nsteps']:5d} steps, dt {info['dt']:.0f} s, nsub {info['nsub']}, "
            f"Courant {info['courant_max']:.3f}, |tpsz/dp-1| {info['nondivergence']:.1e}, "
            f"layer spread {max(info['layer_spread']):.1e}, {info['wall_s']:.1f} s",
            flush=True,
        )
    add_orders(results, resolutions)
    report(results, resolutions)

    stem = os.path.join(OUT, f"deformational_flow{tag}")
    with open(stem + ".json", "w") as fh:
        json.dump(
            dict(
                config=dict(
                    courant=args.courant,
                    mix_tol=args.mix_tol,
                    sweeps=args.sweeps,
                    period_nondim=1.5,
                    nz=NZ,
                    topk=TOPK,
                    tracers=list(TRACERS),
                    mixing_definition=__doc__.split("The mixing diagnostics")[1].split("Run (")[0],
                ),
                results={str(m): r for m, r in results.items()},
            ),
            fh,
            indent=1,
        )
    finest = resolutions[-2:]
    np.savez_compressed(
        stem + ".npz",
        resolution=plot_res,
        cylinder_t0=snaps[0][1:-1, 1:-1, NZ - 1, 2],
        cylinder_half=snaps[1][1:-1, 1:-1, NZ - 1, 2],
        cylinder_T=snaps[2][1:-1, 1:-1, NZ - 1, 2],
        **{f"pair_q1_M{m}": pair_points[m][0].astype(np.float32) for m in finest},
        **{f"pair_q2_M{m}": pair_points[m][1].astype(np.float32) for m in finest},
    )
    print(f"wrote {stem}.json and .npz")
    if not args.no_plot:
        pairs = [(m, *pair_points[m]) for m in finest]
        make_figures(results, resolutions, plot_res, snaps, pairs, stem)


if __name__ == "__main__":
    main()
