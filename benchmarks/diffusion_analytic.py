"""MINT's implicit Kz diffusion against the analytic solution, and on a realistic column.

MINT's Kz diffusion is a backward-Euler finite-volume operator in layer order (index 0 the model
top), with zero flux through the top and the surface. Here it is called as
``mint.vertical_diffusion`` on one column, in the default mixing-ratio form
(``absolute_molec=False``), and stepped as ``mint.mint`` does: ``q <- q + dt * tendency`` with
REAM's 3 sub-cycles per step (``nstep=3``), or one (``--nstep``) to show the plain
backward-Euler order.

**1. Gaussian spreading, constant density and Kz, uniform layers.** With ``K`` constant and zero
flux at both ends of a column of depth ``H`` the solution of ``dq/dt = K d2q/dz2`` from
``q0 = exp(-(z - z0)^2 / (2 s0^2))`` is the Gaussian ``s0/s exp(-(z - z0)^2 / (2 s^2))``,
``s^2 = s0^2 + 2 K t``, plus its images in the two walls (summed over ``n = -3 .. 3``).
The initial layer values and the exact answer are cell means (the error function of the cell
edges), so mass is exact. Two cases: ``interior`` (centre at ``H/2``, the walls 6 sigma away)
and ``wall`` (centre 3 s0 from the top, so the image matters).

* error against the layer thickness ``dz`` at a small time step (relative l2 and linf errors
  at time ``t``, empirical orders);
* error against the time step at a fine ``dz``, for 1 and 3 sub-cycles;
* the error is also split. ``expm(t A) q0``, the semi-discrete operator ``A`` integrated
  exactly in time (a Neumann three-point Laplacian ``K / dz^2`` for this case), separates the
  spatial error (``expm`` against the analytic solution, second order in ``dz``) from the time
  error (MINT against ``expm``, first order in ``dt / nstep``);
* the default float32 solve (``dtype=None``) is run at the finest ``dz`` for its floor.

**2. A realistic column.** 29 layers growing from 20 m at the surface by 12 percent each (4 km
deep, ``--layers`` more for a deeper test), density falling with an 8 km scale height, and a
boundary-layer Kz profile, ``K = Kmax (27/4) (z/h) (1 - z/h)^2`` below ``h = 1.2 km`` and a floor
of 2 m2/s everywhere (so that the column relaxes in tens of days). Run in the float64 solve and
in the default float32 solve (the state is float64 in both):

* the column mass ``sum(q rho dz)`` over 288 steps of 300 s from a random profile;
* a uniform mixing ratio over the same steps (the maximum departure from 1);
* the steady state: a surface-loaded column (``q = 1`` in the lowest 3 layers) run for
  ``--steady-days`` days; the exact steady state of the mixing-ratio form is the uniform mixing
  ratio ``q* = sum(q rho dz) / sum(rho dz)``. The maximum of ``|q/q* - 1|`` against time is
  reported, with REAM's own form (``absolute_molec=True``), whose steady state is a uniform
  number density, for contrast.

Run (GPU job, under a minute; the column work is tiny and runs on any device):
    python benchmarks/diffusion_analytic.py
Smoke test: JAX_PLATFORMS=cpu python benchmarks/diffusion_analytic.py --quick
Output: benchmarks/output/diffusion_analytic.json, .npz, .png, .pdf (``*_quick.*`` with
``--quick``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from math import erf

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import mint

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

H = 6000.0  # m, depth of the idealised column
S0 = 100.0  # m, initial width
KZ = 20.0  # m2/s
T_END = 3600.0  # s
DEN0 = 2.5e25  # molec/m3, constant in the idealised case
_ERF = np.vectorize(erf)


# ----------------------------------------------------------------- analytic solution
def exact_cell_means(edges, z0, t, s0=S0, k=KZ, h=H):
    """Cell means of the Gaussian with its wall images; ``edges`` runs from the top (0) to h."""
    s = math.sqrt(s0**2 + 2.0 * k * t)
    tot = np.zeros(len(edges) - 1)
    for n in range(-3, 4):
        for c in (z0 + 2 * n * h, -z0 + 2 * n * h):
            e = _ERF((edges - c) / (math.sqrt(2.0) * s))
            tot += s0 * math.sqrt(math.pi / 2.0) * np.diff(e)
    return tot / np.diff(edges)


def semi_discrete(q0, dz, t, k=KZ):
    """``expm(t A) q0`` for the Neumann three-point Laplacian ``A = K / dz^2 [1 -2 1]``."""
    n = len(q0)
    a = np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    a[0, 0] = a[-1, -1] = -1.0
    w, v = np.linalg.eigh(a * (k / dz**2))
    return v @ (np.exp(w * t) * (v.T @ q0))


# ----------------------------------------------------------------- stepping
def make_stepper(dzq, kz, den, nstep, dtype, absolute_molec=False):
    """``run(q, dt, nsteps) -> q`` stepping ``q <- q + dt * tendency`` on one column."""
    met = mint.DiffusionMet(
        dzq=jnp.asarray(dzq, jnp.float64)[None, None, :],
        xzb=jnp.asarray(kz, jnp.float64)[None, None, :],
        den=jnp.asarray(den, jnp.float64)[None, None, :],
    )

    def one(q, dt):
        tend, _ = mint.vertical_diffusion(
            q,
            met,
            dt,
            nstep=nstep,
            tendency_dtype=jnp.float64,
            dtype=dtype,
            absolute_molec=absolute_molec,
        )
        return q + dt * tend

    @jax.jit
    def run(q, dt, nsteps):
        return lax.fori_loop(0, nsteps, lambda _, x: one(x, dt), q)

    def go(q0, dt, nsteps):
        q = jnp.asarray(q0, jnp.float64)[None, None, :, None]
        return np.asarray(run(q, dt, nsteps))[0, 0, :, 0]

    return go


def uniform_column(dz):
    n = int(round(H / dz))
    edges = np.linspace(0.0, H, n + 1)
    return n, edges, np.full(n, H / n)


def rel_errors(q, ref):
    d = q - ref
    return float(np.linalg.norm(d) / np.linalg.norm(ref)), float(
        np.abs(d).max() / np.abs(ref).max()
    )


def orders(values, factor):
    """Empirical order between consecutive entries that differ by ``factor``."""
    return [None] + [
        float(math.log(values[i - 1] / values[i]) / math.log(factor)) if values[i] > 0 else None
        for i in range(1, len(values))
    ]


def gaussian_case(name, z0, dz_list, dt_list, nstep_list, fine_dz, steps_fixed):
    res = dict(z0=z0, dz=[], dt=[])
    # --- error against dz at a small step
    rows = []
    for dz in dz_list:
        n, edges, dzq = uniform_column(dz)
        q0 = exact_cell_means(edges, z0, 0.0)
        qa = exact_cell_means(edges, z0, T_END)
        qs = semi_discrete(q0, dz, T_END)
        dt = T_END / steps_fixed
        out = {}
        for tag, dtype in (("f64", jnp.float64), ("f32", None)):
            run = make_stepper(dzq, np.full(n, KZ), np.full(n, DEN0), 3, dtype)
            qm = run(q0, dt, steps_fixed)
            out[tag] = rel_errors(qm, qa)
            if tag == "f64":
                out["time"] = rel_errors(qm, qs)
                out["mass"] = float(abs((qm * dzq).sum() / (q0 * dzq).sum() - 1.0))
        l2s, lis = rel_errors(qs, qa)
        rows.append(
            dict(
                dz=dz,
                n=n,
                l2=out["f64"][0],
                linf=out["f64"][1],
                spatial_l2=l2s,
                temporal_l2=out["time"][0],
                f32_l2=out["f32"][0],
                f32_linf=out["f32"][1],
                mass_change=out["mass"],
            )
        )
    for key in ("l2", "linf", "spatial_l2"):
        for r, o in zip(rows, orders([r[key] for r in rows], 2.0)):
            r[f"order_{key}"] = o
    res["dz"] = rows
    # --- error against dt at a fine dz
    n, edges, dzq = uniform_column(fine_dz)
    q0 = exact_cell_means(edges, z0, 0.0)
    qa = exact_cell_means(edges, z0, T_END)
    qs = semi_discrete(q0, fine_dz, T_END)
    spatial = rel_errors(qs, qa)[0]
    rows = []
    for nstep in nstep_list:
        run = make_stepper(dzq, np.full(n, KZ), np.full(n, DEN0), nstep, jnp.float64)
        part = []
        for steps in dt_list:
            dt = T_END / steps
            qm = run(q0, dt, steps)
            part.append(
                dict(
                    nstep=nstep,
                    steps=steps,
                    dt=dt,
                    dt_effective=dt / nstep,
                    l2=rel_errors(qm, qa)[0],
                    temporal_l2=rel_errors(qm, qs)[0],
                )
            )
        for r, o in zip(part, orders([r["temporal_l2"] for r in part], 2.0)):
            r["order_temporal"] = o
        rows += part
    res["dt"] = rows
    res["dt_fine_dz"] = fine_dz
    res["dt_spatial_floor_l2"] = spatial
    print(f"\n[{name}] error against dz (dt = T/{steps_fixed}, nstep 3), relative l2")
    print(f"{'dz (m)':>8} {'layers':>7} {'total':>10} {'order':>6} {'spatial':>10} "
          f"{'temporal':>10} {'f32 solve':>10} {'mass':>9}")  # fmt: skip
    for r in res["dz"]:
        o = r["order_l2"]
        print(f"{r['dz']:8.1f} {r['n']:7d} {r['l2']:10.3e} {'--' if o is None else f'{o:6.2f}'} "
              f"{r['spatial_l2']:10.3e} {r['temporal_l2']:10.3e} {r['f32_l2']:10.3e} "
              f"{r['mass_change']:9.1e}")  # fmt: skip
    print(f"[{name}] error against dt (dz = {fine_dz} m; spatial floor {spatial:.2e}), time part")
    for r in res["dt"]:
        o = r["order_temporal"]
        print(f"  nstep {r['nstep']}  dt {r['dt']:8.2f} s  total {r['l2']:10.3e}  "
              f"temporal {r['temporal_l2']:10.3e}  order {'--' if o is None else f'{o:5.2f}'}")  # fmt: skip
    return res


# ----------------------------------------------------------------- realistic column
def stretched_column(dz0=20.0, ratio=1.12, top=4000.0, kmax=100.0, h=1200.0, kbg=2.0):
    dzs = [dz0]
    while sum(dzs) < top:
        dzs.append(dzs[-1] * ratio)
    dz_bu = np.array(dzs)  # bottom up
    z_edge = np.concatenate([[0.0], np.cumsum(dz_bu)])
    z_mid = 0.5 * (z_edge[1:] + z_edge[:-1])
    den_bu = DEN0 * np.exp(-z_mid / 8000.0)
    z_if = z_edge[1:]  # height of the top of each layer (bottom up)
    s = np.clip(z_if / h, 0.0, 1.0)
    kz_bu = kmax * (27.0 / 4.0) * s * (1.0 - s) ** 2 + kbg  # at the top interface of each layer
    # top-first order: layer k's lower interface is the top interface of the layer below it
    dzq = dz_bu[::-1].copy()
    den = den_bu[::-1].copy()
    kz = np.zeros(len(dz_bu))
    kz[:-1] = kz_bu[::-1][1:]  # interface below layer k = top of the layer k + 1 (top-first)
    kz[-1] = 0.0
    return dzq, den, kz


def realistic(steady_days, dt_steady):
    dzq, den, kz = stretched_column()
    n = len(dzq)
    rng = np.random.default_rng(1)
    w = den * dzq
    out = dict(layers=n, depth_m=float(dzq.sum()), dz_surface=float(dzq[-1]), dz_top=float(dzq[0]))
    print(f"\n[realistic] {n} layers, depth {dzq.sum():.0f} m, dz {dzq[-1]:.0f} .. {dzq[0]:.0f} m, "
          f"Kz max {kz.max():.1f} m2/s")  # fmt: skip
    for tag, dtype in (("f64", jnp.float64), ("f32", None)):
        run = make_stepper(dzq, kz, den, 3, dtype)
        q0 = rng.uniform(0.5, 1.5, n)
        m0 = (q0 * w).sum()
        worst = 0.0
        q = q0
        for _ in range(288):
            q = run(q, 300.0, 1)
            worst = max(worst, abs((q * w).sum() / m0 - 1.0))
        u = run(np.ones(n), 300.0, 288)
        # steady state
        s0 = np.zeros(n)
        s0[-3:] = 1.0
        qstar = (s0 * w).sum() / w.sum()
        days, dev, devp = [], [], []
        qq = s0
        nsub_day = int(round(86400.0 / dt_steady))
        for d in range(1, steady_days + 1):
            qq = run(qq, dt_steady, nsub_day)
            days.append(d)
            dev.append(float(np.abs(qq / qstar - 1.0).max()))
            devp.append(float(np.abs(qq[-17:] / qstar - 1.0).max()))
        out[tag] = dict(
            mass_drift_max_288_steps=float(worst),
            uniform_max_dev_288_steps=float(np.abs(u - 1.0).max()),
            steady_days=days,
            steady_dev=dev,
            steady_dev_lowest17=devp,
            steady_final_mass_change=float(abs((qq * w).sum() / (s0 * w).sum() - 1.0)),
        )
        print(f"  {tag}: column mass drift (max over 288 steps) {worst:.2e}; uniform q max |q-1| "
              f"{np.abs(u - 1.0).max():.2e}; steady state after {steady_days} d: max |q/q*-1| "
              f"{dev[-1]:.2e} (lowest 17 layers {devp[-1]:.2e})")  # fmt: skip
    # REAM's form: the steady state is a uniform number density, not a uniform mixing ratio
    run = make_stepper(dzq, kz, den, 3, jnp.float64, absolute_molec=True)
    s0 = np.zeros(n)
    s0[-3:] = 1.0
    qstar = (s0 * w).sum() / w.sum()
    qq = s0
    dev = []
    for _ in range(steady_days):
        qq = run(qq, dt_steady, int(round(86400.0 / dt_steady)))
        dev.append(float(np.abs(qq / qstar - 1.0).max()))
    cstar = (s0 * w).sum() / dzq.sum()  # uniform number density at steady state, per layer unit
    cdev = float(np.abs(qq * den / (cstar) - 1.0).max())
    out["ream_form"] = dict(steady_dev=dev, uniform_concentration_dev=cdev)
    print(f"  REAM form (absolute_molec=True): max |q/q*-1| {dev[-1]:.2e} after {steady_days} d "
          f"(the steady state is uniform number density: max |C/C* - 1| = {cdev:.2e})")  # fmt: skip
    out["profile_f64"] = None
    return out


# ----------------------------------------------------------------- figure
def figure(gauss, real, stem, profile):
    import figstyle as fs
    from matplotlib.ticker import NullFormatter

    fig = fs.figure(width=fs.FULL, height=110 * fs.MM)
    ax = fig.subplots(2, 2)
    # (a) profile
    z, qa, qm, qm_f32 = profile
    ax[0, 0].plot(qa, z, color="k", lw=0.8, label="analytic")
    ax[0, 0].plot(qm, z, color=fs.VERMILLION, marker=".", ms=2, ls="none", label="MINT")
    ax[0, 0].set_ylim(z.max(), z.min())
    ax[0, 0].set_xlabel("mixing ratio (1)")
    ax[0, 0].set_ylabel("depth below the model top (m)")
    ax[0, 0].legend(loc="lower right")
    fs.panel_label(ax[0, 0], 0, "profile after 1 h")
    # (b) dz
    for (name, col), mk in zip((("interior", fs.BLUE), ("wall", fs.GREEN)), ("o", "s")):
        rows = gauss[name]["dz"]
        dz = np.array([r["dz"] for r in rows])
        ax[0, 1].loglog(dz, [r["l2"] for r in rows], color=col, marker=mk, label=f"{name}, total")
        ax[0, 1].loglog(
            dz, [r["spatial_l2"] for r in rows], color=col, ls=":", label=f"{name}, space only"
        )
    e0 = gauss["interior"]["dz"][-1]["spatial_l2"]
    dz = np.array([r["dz"] for r in gauss["interior"]["dz"]])
    ax[0, 1].loglog(dz, e0 * (dz / dz[-1]) ** 2, color=fs.GREY, ls="--", lw=0.6, label="order 2")
    ax[0, 1].set_xlabel("layer thickness (m)")
    ax[0, 1].xaxis.set_minor_formatter(NullFormatter())
    ax[0, 1].set_xticks(dz)
    ax[0, 1].set_xticklabels([f"{v:g}" for v in dz])
    ax[0, 1].set_ylabel("relative l2 error (1)")
    ax[0, 1].legend(loc="lower right")
    fs.panel_label(ax[0, 1], 1, "against dz")
    # (c) dt
    rows = gauss["interior"]["dt"]
    for nstep, col, mk in ((1, fs.BLUE, "o"), (3, fs.VERMILLION, "s")):
        sel = [r for r in rows if r["nstep"] == nstep]
        if not sel:
            continue
        dt = np.array([r["dt"] for r in sel])
        ax[1, 0].loglog(dt, [r["temporal_l2"] for r in sel], color=col, marker=mk,
                        label=f"{nstep} sub-cycle{'s' if nstep > 1 else ''}")  # fmt: skip
    sel = [r for r in rows if r["nstep"] == rows[0]["nstep"]]
    dt = np.array([r["dt"] for r in sel])
    ax[1, 0].loglog(dt, sel[0]["temporal_l2"] * dt / dt[0], color=fs.GREY, ls="--", lw=0.6,
                    label="order 1")  # fmt: skip
    ax[1, 0].set_xlabel("time step (s)")
    ax[1, 0].set_ylabel("time error, relative l2 (1)")
    ax[1, 0].legend(loc="lower right")
    fs.panel_label(ax[1, 0], 2, "against dt")
    # (d) steady state
    d = np.array(real["f64"]["steady_days"])
    ax[1, 1].semilogy(d, real["f64"]["steady_dev"], color=fs.BLUE, label="mixing ratio, f64 solve")
    ax[1, 1].semilogy(
        d, real["f32"]["steady_dev"], color=fs.GREEN, ls="--", label="mixing ratio, f32 solve"
    )
    ax[1, 1].semilogy(d, real["ream_form"]["steady_dev"], color=fs.VERMILLION, label="REAM form")
    ax[1, 1].set_xlabel("time (days)")
    ax[1, 1].set_ylabel(r"max |q / q* - 1| (1)")
    ax[1, 1].legend(loc="lower left")
    fs.panel_label(ax[1, 1], 3, "relaxation")
    path = fs.save(fig, stem + ".png")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="coarser sweeps, 20 steady days")
    ap.add_argument("--steady-days", type=int, default=200)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    tag = "_quick" if args.quick else ""
    os.makedirs(OUT, exist_ok=True)
    print(f"device {jax.devices()[0]}")
    t0 = time.perf_counter()

    if args.quick:
        dz_list, dt_list, steps_fixed, fine, steady = (
            [400, 200, 100, 50],
            [4, 8, 16, 32],
            400,
            50.0,
            20,
        )
    else:
        dz_list = [400, 200, 100, 50, 25, 12.5]
        dt_list = [2, 4, 8, 16, 32, 64, 128, 256]
        steps_fixed, fine, steady = 4000, 12.5, args.steady_days
    gauss = {
        "interior": gaussian_case("interior", H / 2, dz_list, dt_list, (1, 3), fine, steps_fixed),
        "wall": gaussian_case("wall", 3 * S0, dz_list, dt_list, (1, 3), fine, steps_fixed),
    }
    real = realistic(steady, 3600.0)

    # profile for the figure: the interior case at dz = 100 m
    n, edges, dzq = uniform_column(50.0 if not args.quick else 100.0)
    q0 = exact_cell_means(edges, H / 2, 0.0)
    run = make_stepper(dzq, np.full(n, KZ), np.full(n, DEN0), 3, jnp.float64)
    qm = run(q0, T_END / 400, 400)
    profile = (0.5 * (edges[1:] + edges[:-1]), exact_cell_means(edges, H / 2, T_END), qm, None)

    stem = os.path.join(OUT, f"diffusion_analytic{tag}")
    with open(stem + ".json", "w") as fh:
        json.dump(
            dict(
                config=dict(H=H, s0=S0, Kz=KZ, t_end=T_END, nstep_default=3,
                            solver_dtypes=["float64", "default (float32 solve)"]),
                gaussian=gauss,
                realistic=real,
            ),
            fh,
            indent=1,
        )  # fmt: skip
    np.savez_compressed(stem + ".npz", z=profile[0], analytic=profile[1], mint=profile[2])
    print(f"\nwrote {stem}.json and .npz  ({time.perf_counter() - t0:.0f} s)")
    if not args.no_plot:
        figure(gauss, real, stem, profile)


if __name__ == "__main__":
    main()
