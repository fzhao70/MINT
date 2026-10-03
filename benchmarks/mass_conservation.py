"""Mass conservation of the full transport step over one model year.

A year of REAM's 5-minute steps (105,120 calls to ``mint``) in three precision
configurations:

* ``default``       -- float64 state, float32 sweeps and solve (library default)
* ``all float64``   -- ``dtype=jnp.float64``: float64 sweeps and solve too

(A ``float32 state`` configuration used to be here as a contrast; ``mint`` now
refuses a float32 state, see the README's Precision section.)

and two problems:

**Closed domain.** A discretely non-divergent 3-D flow -- a horizontal vortex
that reverses with height plus an x-z overturning cell, both built from
stream functions that vanish on the domain edge -- with PBL Kz mixing and
nothing crossing the boundary. The exact answer is that every tracer's mass
stays at its initial value, so any drift is the scheme's own error.

**Open domain.** The overturning cell under a uniform through-wind, a
prescribed inflow on every lateral ring and a continuous point source. Mass
changes every step and the budget must close: the change in domain mass must
equal the source plus the net boundary flux. The flux is taken two ways:
``diag.advection[0].tf`` as ``mint`` reports it, and the boundary faces of the
``xflux``/``yflux``/``zflux`` arrays summed in float64.

Why the flow is exactly non-divergent: the pressure pre-update
(``advection/pressure.py``) is the discrete continuity equation

    dp_k (u[i+1,k] - u[i,k]) / dx  +  psb (W[i,k+1] - W[i,k])  =  0,   W = -wb.

``u = c (Phi[I,K+1] - Phi[I,K]) / dp_k`` and ``W = -c (Phi[I+1,K] -
Phi[I,K]) / (psb dx)`` from a corner-staggered ``Phi`` satisfy it
identically, as do ``u, v`` from a horizontal stream function. With ``dp``
horizontally uniform the pre-update then returns ``tpsz == dp`` to rounding
(checked at start-up). Kz is zero on the interface that touches the held top
layer, and the column is hydrostatic -- ``dzq = dp / (rho g)``, ``den`` from
``rho`` -- so ``den * dzq`` is proportional to ``dp`` and the diffusion
conserves the same mass the advection does.

Steps run inside ``lax.scan``, one model day per device call, so a year takes
minutes rather than hours of host round-trips.

Run:    python benchmarks/mass_conservation.py [--days 365]
        # or the three configurations as parallel processes, then combine:
        python benchmarks/mass_conservation.py --config default   (etc.)
        python benchmarks/mass_conservation.py --combine
Output: benchmarks/output/mass_conservation.png, closed_domain_fields.png,
        mass_conservation.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import mint

NX, NY, NZ = 48, 48, 20
TOPK = 1
DX = 12000.0
DT = 300.0
STEPS_PER_DAY = int(86400 / DT)  # 288
UH_MAX = 12.0  # m/s, horizontal vortex
UXZ_MAX = 5.0  # m/s, horizontal part of the overturning
U_OPEN, V_OPEN = 8.0, 3.0  # m/s, through-wind of the open case
KZ_MAX = 50.0  # m2/s
P_TOP, P_SFC = 100.0, 1000.0  # mb

TRACERS = ("cosine bell", "slotted cylinder", "sharp peak on 1e-12", "uniform 1.0")
OPEN_TRACERS = ("inflow background", "point source")
CONFIGS = {
    "default": dict(state=jnp.float64, dtype=None),
    "all float64": dict(state=jnp.float64, dtype=jnp.float64),
}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


# ------------------------------------------------------------------ geometry
def layers():
    """Hydrostatic column, index 0 = top. Returns ``dp`` (mb), ``dzq`` (m) and
    ``den`` (molec/m3), with ``den * dzq`` exactly proportional to ``dp``.
    """
    # finer near the surface, as sigma levels are
    s = np.linspace(0.0, 1.0, NZ + 1)
    edges = P_TOP + (P_SFC - P_TOP) * (1.0 - (1.0 - s) ** 1.6)
    dp = np.diff(edges)
    p_mid = 0.5 * (edges[1:] + edges[:-1])
    temp = 288.15 * (p_mid / 1013.25) ** 0.190263  # standard atmosphere
    rho = p_mid * 100.0 / (287.05 * temp)  # kg/m3
    dzq = dp * 100.0 / (rho * 9.80665)
    den = rho / 0.028964 * 6.02214076e23
    return dp, dzq, den


def _sin_profile(n, lo, hi):
    """sin(pi s) on points lo..hi, exactly zero at both ends and outside."""
    s = np.zeros(n)
    idx = np.arange(lo + 1, hi)
    s[idx] = np.sin(np.pi * (idx - lo) / (hi - lo))
    return s


def vortex():
    """Horizontal vortex from a corner stream function that is zero on
    corners ``I in {1, nx-1}``, ``J in {1, ny-1}`` and outside, so no face into
    a lateral ring carries any wind. The swirl reverses with height.
    """
    sx = _sin_profile(NX + 1, 1, NX - 1)
    sy = _sin_profile(NY + 1, 1, NY - 1)
    psi = np.outer(sx, sy) ** 2  # (nx+1, ny+1)
    uh = psi[:, 1:] - psi[:, :-1]  # (nx+1, ny)  u =  dPsi/dy
    vh = -(psi[1:, :] - psi[:-1, :])  # (nx, ny+1)  v = -dPsi/dx
    shear = np.cos(np.pi * np.arange(NZ) / (NZ - 1))
    scale = UH_MAX / np.abs(uh).max()
    return scale * uh[:, :, None] * shear, scale * vh[:, :, None] * shear


def overturning(dp, psb):
    """x-z overturning cell from ``Phi`` on (x-corner I, cell j, z-face K),
    zero for ``K <= TOPK`` (the held layer and its lower face), at the surface
    and on the lateral rings. Returns ``(ub, wb)``.
    """
    sx = _sin_profile(NX + 1, 1, NX - 1)
    sz = _sin_profile(NZ + 1, TOPK, NZ)
    sj = np.zeros(NY)
    sj[1:-1] = np.sin(np.pi * (np.arange(1, NY - 1) - 0.5) / (NY - 2))
    phi = sx[:, None, None] * sj[None, :, None] * sz[None, None, :]  # (nx+1, ny, nz+1)
    u = (phi[:, :, 1:] - phi[:, :, :-1]) / dp[None, None, :]  # (nx+1, ny, nz)
    w_up = -(phi[1:, :, :] - phi[:-1, :, :]) / (psb * DX)  # W, (nx, ny, nz+1)
    c = UXZ_MAX / np.abs(u).max()
    return c * u, -c * w_up[:, :, :NZ]  # wb = -W; the surface face is implicit


def build(open_domain):
    """Closed: vortex + overturning. Open: overturning + uniform through-wind."""
    dp, dzq, den = layers()
    psb = dp.sum()
    ub, wb = overturning(dp, psb)
    if open_domain:
        ub = ub + U_OPEN
        vb = np.full((NX, NY + 1, NZ), V_OPEN)
    else:
        uh, vb = vortex()
        ub = ub + uh
    kz = KZ_MAX / (1.0 + np.exp(-(np.arange(NZ) - (NZ - 7)) * 0.9))
    kz[:TOPK] = 0.0  # no exchange with the held top layer
    grid = mint.Grid(NX, NY, NZ, dx=DX)

    def full(a):
        return np.broadcast_to(a, (NX, NY, NZ)).copy()

    met = mint.TransportMet(
        advection=mint.AdvectionMet(
            ub=ub, vb=vb, wb=wb, dp=full(dp), psb=np.full((NX, NY), psb), xmsf=np.ones((NX, NY))
        ),
        diffusion=mint.DiffusionMet(dzq=full(dzq), xzb=full(kz), den=full(den)),
    )
    return grid, jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), met), dp


def courant(met, dp):
    a = met.advection
    dsig = dp / dp.sum()
    return (
        float(jnp.abs(a.ub).max()) * DT / DX,
        float(jnp.abs(a.vb).max()) * DT / DX,
        float((jnp.abs(a.wb) * DT / dsig[None, None, :]).max()),
    )


# ------------------------------------------------------------------ tracers
def initial_closed():
    x, y = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    k = np.arange(NZ)
    q = np.zeros((NX, NY, NZ, 4))
    env = np.where(k >= TOPK, np.sin(np.pi * (k - TOPK + 0.5) / (NZ - TOPK)), 0.0)

    r = np.hypot(x - 0.30 * NX, y - 0.50 * NY) / (0.15 * NX)
    q[..., 0] = np.where(r < 1, np.cos(0.5 * np.pi * r) ** 2, 0.0)[..., None] * env

    cx, cy, rad = 0.70 * NX, 0.50 * NY, 0.15 * NX
    disc = np.hypot(x - cx, y - cy) < rad
    slot = (np.abs(y - cy) < 2.5) & (x < cx + 0.4 * rad)
    q[..., 1] = (disc & ~slot).astype(float)[..., None] * ((k >= NZ // 3) & (k < NZ - 2))

    r = np.hypot(x - 0.50 * NX, y - 0.30 * NY) / 3.0
    q[..., 2] = 1e-12 + np.exp(-(r**2))[..., None] * (k >= NZ - 4)

    q[..., 3] = 1.0
    q[:, :, :TOPK, :3] = 0.0
    q[:, :, :TOPK, 2] = 1e-12
    return q


def interior(a):
    return a[1:-1, 1:-1, TOPK:]


def boundary_flux(adv):
    """Net inflow through the domain faces, and the gross exchange, from the
    face-flux arrays summed in float64. Face conventions from ``advect3d``:
    ``xflux[i]`` is face ``u[i]``, so the x-lines' end faces are ``xflux[1]``
    and ``xflux[nx-1]``; the vertical lines' are ``zflux[..., 0]`` and
    ``zflux[..., nz-1]``.
    """

    def f64(a):
        return a.astype(jnp.float64)

    ks = slice(TOPK, NZ)
    xa, xb = f64(adv.xflux[1, 1:-1, ks]), f64(adv.xflux[NX - 1, 1:-1, ks])
    ya, yb = f64(adv.yflux[1:-1, 1, ks]), f64(adv.yflux[1:-1, NY - 1, ks])
    za, zb = f64(adv.zflux[1:-1, 1:-1, 0]), f64(adv.zflux[1:-1, 1:-1, NZ - 1])
    net = sum(a.sum(axis=(0, 1)) - b.sum(axis=(0, 1)) for a, b in ((xa, xb), (ya, yb)))
    net = net + za.sum((0, 1)) - zb.sum((0, 1))
    gross = sum(
        jnp.abs(a).sum((0, 1)) + jnp.abs(b).sum((0, 1)) for a, b in ((xa, xb), (ya, yb), (za, zb))
    )
    return net, gross


# ------------------------------------------------------------------ runs
def run(cfg, days, open_domain):
    grid, met, dp = build(open_domain)
    st, work = cfg["state"], cfg["dtype"]
    w = jnp.asarray(dp[TOPK:], jnp.float64)[None, None, :, None] * mint.grid.p2m(grid.dx)

    def mass(q):
        return (interior(q).astype(jnp.float64) * w).sum((0, 1, 2))

    if open_domain:
        nt = 2
        q = jnp.zeros((NX, NY, NZ, nt), st)
        bc = mint.constant_boundary(grid, nt, value=[1.0, 0.0], dtype=st, topk=TOPK)
        si, sj, sk, src = NX // 4, NY // 2, NZ - 3, 0.5
        s_mass = jnp.array([0.0, src * dp[sk] * mint.grid.p2m(grid.dx)])
    else:
        q = jnp.asarray(initial_closed(), st)
        bc = None

    def one(carry, _):
        q, acc = carry
        m0 = mass(q)
        q, d = mint.mint(
            q, met, grid, DT, topk=TOPK, dtype=work, fluxes=True, boundary=bc, state_dtype=st
        )
        adv = d.advection[0]
        net, gross = boundary_flux(adv)
        tf_diag = adv.tf.astype(jnp.float64).sum(0)
        src_m = jnp.zeros_like(net)
        if open_domain:
            q = q.at[si, sj, sk, 1].add(jnp.asarray(src, q.dtype))
            src_m = s_mass
        dm = mass(q) - m0
        qi = interior(q)
        acc = dict(
            res=acc["res"] + (dm - net - src_m),  # vs float64-summed faces
            res_diag=acc["res_diag"] + (dm - tf_diag - src_m),
            net=acc["net"] + net,
            gross=acc["gross"] + gross + src_m,
            lo=jnp.minimum(acc["lo"], qi.min((0, 1, 2)).astype(jnp.float64)),
            hi=jnp.maximum(acc["hi"], qi.max((0, 1, 2)).astype(jnp.float64)),
            neg=acc["neg"] + d.n_negative_advection + d.n_negative_diffusion,
        )
        return (q, acc), None

    @jax.jit
    def day(q, acc):
        (q, acc), _ = lax.scan(one, (q, acc), None, length=STEPS_PER_DAY)
        return q, acc, mass(q)

    nt = q.shape[3]
    z = jnp.zeros((nt,), jnp.float64)
    acc = dict(
        res=z,
        res_diag=z,
        net=z,
        gross=z,
        lo=z + jnp.inf,
        hi=z - jnp.inf,
        neg=jnp.zeros((nt,), jnp.int32),
    )
    m_init = np.asarray(mass(q))
    q_init = np.asarray(q, np.float64)
    hist = {k: [] for k in ("mass", "res", "res_diag", "net", "gross")}
    t0 = time.perf_counter()
    for _ in range(days):
        q, acc, m = day(q, acc)
        hist["mass"].append(np.asarray(m))
        for k in ("res", "res_diag", "net", "gross"):
            hist[k].append(np.asarray(acc[k]))
    wall = time.perf_counter() - t0
    out = {k: np.array(v) for k, v in hist.items()}
    out.update(
        m0=m_init,
        q0=q_init,
        q=np.asarray(q, np.float64),
        wall=wall,
        lo=np.asarray(acc["lo"]),
        hi=np.asarray(acc["hi"]),
        neg=int(np.asarray(acc["neg"]).sum()),
        lo0=interior(q_init).min((0, 1, 2)),
        hi0=interior(q_init).max((0, 1, 2)),
    )
    return out


def run_advection_only(nsteps):
    """Walcek's own shape properties, without the Kz operator: new extrema,
    negatives, and whether a uniform field stays uniform.
    """
    grid, met, _ = build(False)
    q = jnp.asarray(initial_closed())

    @jax.jit
    def many(q):
        def one(q, _):
            q = mint.advect3d(q, met.advection, grid, DT, topk=TOPK, fluxes=False)[0]
            qi = interior(q)
            return q, (qi.min((0, 1, 2)), qi.max((0, 1, 2)))

        return lax.scan(one, q, None, length=nsteps)

    qi0 = interior(np.asarray(q))
    q, (lo, hi) = many(q)
    qi = interior(np.asarray(q))
    return dict(
        under=np.maximum(qi0.min((0, 1, 2)) - np.asarray(lo).min(0), 0.0),
        over=np.maximum(np.asarray(hi).max(0) - qi0.max((0, 1, 2)), 0.0),
        uniform=float(np.abs(qi[..., 3] - 1.0).max()),
        nsteps=nsteps,
    )


# ------------------------------------------------------------------ report
def report(closed, opened, adv_only, days):
    rows = []
    yr = days * STEPS_PER_DAY
    print(f"\n=== closed domain: {days} days = {yr} steps of {DT:g} s ===")
    print(
        f"{'config':>14} {'tracer':>22} {'rel. mass drift':>16} {'per step':>10} "
        f"{'phantom bdy flux':>17} {'wall':>7}"
    )
    for name, r in closed.items():
        for t, tn in enumerate(TRACERS):
            drift = (r["mass"][-1, t] - r["m0"][t]) / r["m0"][t]
            phantom = r["net"][-1, t] / r["m0"][t]
            rows.append(
                dict(
                    case="closed",
                    config=name,
                    tracer=tn,
                    days=days,
                    steps=yr,
                    rel_drift=drift,
                    per_step=drift / yr,
                    phantom_flux_rel=phantom,
                    budget_res_rel="",
                    budget_res_diag_rel="",
                    wall_s=r["wall"],
                )
            )
            print(
                f"{name:>14} {tn:>22} {drift:16.2e} {drift / yr:10.1e} "
                f"{phantom:17.2e} {r['wall']:6.0f}s"
            )
        print(f"{'':>14} negatives floored: {r['neg']}")

    print(f"\n=== open domain budget: {days} days ===")
    print(
        f"{'config':>14} {'tracer':>22} {'|res| / gross, f64 faces':>25} "
        f"{'|res| / gross, diag.tf':>23}"
    )
    for name, r in opened.items():
        for t, tn in enumerate(OPEN_TRACERS):
            a = abs(r["res"][-1, t]) / r["gross"][-1, t]
            b = abs(r["res_diag"][-1, t]) / r["gross"][-1, t]
            rows.append(
                dict(
                    case="open",
                    config=name,
                    tracer=tn,
                    days=days,
                    steps=yr,
                    rel_drift="",
                    per_step="",
                    phantom_flux_rel="",
                    budget_res_rel=a,
                    budget_res_diag_rel=b,
                    wall_s=r["wall"],
                )
            )
            print(f"{name:>14} {tn:>22} {a:25.2e} {b:23.2e}")

    print(f"\n=== advection only, default config, {int(adv_only['nsteps'])} steps ===")
    for t, tn in enumerate(TRACERS):
        print(
            f"{tn:>22}: undershoot {adv_only['under'][t]:.1e}  overshoot {adv_only['over'][t]:.1e}"
        )
    print(f"uniform field max |q-1| = {adv_only['uniform']:.1e}")
    r = closed["default"]
    print(
        f"with Kz diffusion (full mint, {days} d): uniform field range "
        f"{r['lo'][3]:.4f} .. {r['hi'][3]:.4f}"
    )
    return rows


# ------------------------------------------------------------------ plots
COLORS = {"default": "#2a78d6", "all float64": "#eb6834", "float32 state": "#1baf7a"}
MARKERS = {"default": "o", "all float64": "s", "float32 state": "^"}
INK, INK2, GRID_INK, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID_INK, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8.5)


def plot(closed, opened, days):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.arange(1, days + 1)
    every = max(1, days // 10)
    eps = np.finfo(np.float64).eps
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    fig.patch.set_facecolor(SURF)

    panels = (
        (
            axes[0],
            closed,
            lambda r: np.abs(r["mass"] - r["m0"]) / r["m0"],
            "|relative mass drift|, worst of 4 tracers",
            "(a) Closed domain: drift from the initial mass",
        ),
        (
            axes[1],
            opened,
            lambda r: np.abs(r["res"]) / r["gross"],
            "|cumulative budget residual| / cumulative flux",
            "(b) Open domain: mass change vs boundary flux + source",
        ),
    )
    for ax, runs, metric, ylab, title in panels:
        ends = []
        for name, r in runs.items():
            e = np.maximum(metric(r).max(axis=1), 1e-18)
            ax.plot(
                d,
                e,
                color=COLORS[name],
                linewidth=1.8,
                label=name,
                marker=MARKERS[name],
                markevery=every,
                markersize=5,
                markeredgecolor=SURF,
                markeredgewidth=1.0,
            )
            ends.append(e[-1])
        # end labels, nudged apart when two lines finish close together
        order = np.argsort(ends)
        dy = np.zeros(len(ends))
        for a, b in itertools.pairwise(order):
            if np.log10(ends[b]) - np.log10(ends[a]) < 0.6:
                dy[a] -= 5
                dy[b] += 5
        for v, off in zip(ends, dy):
            ax.annotate(
                f"{v:.0e}",
                (d[-1], v),
                xytext=(5, off),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK2,
            )
        ax.axhline(eps, color=INK2, linewidth=0.8)
        ax.annotate(
            "float64 epsilon",
            (d[0], eps),
            xytext=(2, 3),
            textcoords="offset points",
            fontsize=7.5,
            color=INK2,
        )
        ax.set_yscale("log")
        ax.set_ylim(1e-18, 1e-1)
        ax.set_xlim(0, days * 1.12)
        ax.set_xlabel("model time (days)", fontsize=9.5, color=INK)
        ax.set_ylabel(ylab, fontsize=9.5, color=INK)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        _style(ax)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    fig.text(
        0.01,
        0.005,
        f"{NX}x{NY}x{NZ} grid, dx = {DX / 1e3:.0f} km, dt = {DT:.0f} s, "
        f"{days * STEPS_PER_DAY:,} full mint steps (advection + Kz diffusion); "
        "non-divergent 3-D flow. benchmarks/mass_conservation.py",
        fontsize=7.5,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = os.path.join(OUT, "mass_conservation.png")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)
    print(f"wrote {path}")


def plot_fields(q0, q1, label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kmid = NZ // 2
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    for t in range(3):
        for row, (q, when) in enumerate(((q0, "initial"), (q1, label))):
            ax = axes[row, t]
            f = q[1:-1, 1:-1, kmid if t != 2 else NZ - 2, t].T
            if t == 2:
                im = ax.imshow(
                    np.log10(np.maximum(f, 1e-13)), origin="lower", cmap="Blues", vmin=-12, vmax=0
                )
            else:
                im = ax.imshow(f, origin="lower", cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID_INK)
            ax.set_title(f"{TRACERS[t]}: {when}", fontsize=9, color=INK, loc="left")
            if row == 1:
                cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
                cb.ax.tick_params(labelsize=7.5, colors=INK2)
                cb.set_label("log10 q" if t == 2 else "q", fontsize=8, color=INK2)
    fig.suptitle(
        "Closed-domain test, plan view (mid layer; near-surface for the peak)",
        fontsize=10.5,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path = os.path.join(OUT, "closed_domain_fields.png")
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)
    print(f"wrote {path}")


def _save(path, closed, opened, adv_only):
    flat = {}
    for tag, r in (("closed", closed), ("open", opened), ("adv", adv_only)):
        for k, v in r.items():
            flat[f"{tag}__{k}"] = np.asarray(v)
    np.savez(path, **flat)


def _load(path):
    out = {"closed": {}, "open": {}, "adv": {}}
    with np.load(path) as z:
        for key in z.files:
            tag, k = key.split("__", 1)
            v = z[key]
            out[tag][k] = v.item() if v.ndim == 0 else v
    return out["closed"], out["open"], out["adv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--advection-steps", type=int, default=2000)
    ap.add_argument(
        "--config",
        choices=list(CONFIGS),
        help="run one configuration and save it, so the three can run "
        "as parallel processes; then --combine",
    )
    ap.add_argument(
        "--combine",
        action="store_true",
        help="report and plot from the saved per-configuration runs",
    )
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    def saved(n):
        return os.path.join(OUT, f"mc_{n.replace(' ', '_')}.npz")

    if not args.combine:
        grid, met, dp = build(False)
        _, met_o, _ = build(True)
        print(f"device {jax.devices()[0]};  grid {NX}x{NY}x{NZ}, topk {TOPK}, dt {DT:g} s")
        print("Courant  closed: x {:.3f} y {:.3f} z {:.3f}".format(*courant(met, dp)))
        print("Courant  open:   x {:.3f} y {:.3f} z {:.3f}".format(*courant(met_o, dp)))
        for name, m in (("closed", met), ("open", met_o)):
            tps = mint.pressure_pre_update(m.advection, grid, DT)[2][1:-1, 1:-1]
            err = float(jnp.abs(tps / m.advection.dp[1:-1, 1:-1] - 1).max())
            print(f"{name}: max |tpsz/dp - 1| = {err:.1e}  (0 = exactly non-divergent)")
        for n in [args.config] if args.config else CONFIGS:
            print(f"{n}: closed ...", flush=True)
            c = run(CONFIGS[n], args.days, open_domain=False)
            print(f"{n}: open ...", flush=True)
            o = run(CONFIGS[n], args.days, open_domain=True)
            a = run_advection_only(args.advection_steps) if n == "default" else {}
            _save(saved(n), c, o, a)
        if args.config:
            return

    closed, opened, adv_only = {}, {}, None
    for n in CONFIGS:
        c, o, a = _load(saved(n))
        closed[n], opened[n] = c, o
        if a:
            adv_only = a
    days = len(closed["default"]["mass"])
    rows = report(closed, opened, adv_only, days)
    with open(os.path.join(OUT, "mass_conservation.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    plot(closed, opened, days)
    # after a year the closed-domain tracers are fully mixed, so the plan
    # view shows the first day of the default configuration instead
    snap = run(CONFIGS["default"], 1, open_domain=False)
    plot_fields(snap["q0"], snap["q"], "after 1 day")


if __name__ == "__main__":
    main()
