"""Differentiability of ``mint.mint``: gradients against finite differences, and the adjoint test.

A small 3-D domain (``--quick``: 8 x 7 x 6; default 12 x 10 x 9), two tracers, ``topk = 2``,
smooth positive fields (a background plus a few Gaussian bumps, so no ``q`` is near zero or tied
with a neighbour), smooth map factor and pressure thickness, divergent horizontal winds that
``mint.adjust_winds`` makes mass-consistent (so ``wb`` is non-zero), a smooth Kz profile and
constant inflow on the lateral rings and the top. The map is ``F(q0, ...) = q_N``: ``N`` steps of
``mint.mint`` (advection + Kz diffusion). Every test is run in three configurations:

* ``f64``: float64 sweeps and solve (``dtype=jnp.float64``);
* ``default``: float32 sweeps and solve, float64 state, MINT's default;
* ``gradual``: the default with ``extremum_width = GRADUAL_WIDTH`` (0.25), which replaces
  Walcek's yes/no near-extremum flag by a weight continuous in ``q``; ``gradual_f64`` is the
  same with float64 sweeps.

**(a) Gradient against finite differences.** For the scalar ``J = sum(c * q_N)`` (``c`` a smooth
weight field of both signs) ``jax.grad`` gives the gradient with respect to four input groups:
the initial field ``q0``, the inflow on the west ring, a scalar scale of Kz and a scalar scale of
all winds. For ``n_dir`` random directions ``v`` per group the directional derivative
``<grad J, v>`` is compared with the central difference ``(J(x + e v) - J(x - e v)) / 2e`` for
a range of ``e``; the relative error ``|FD - AD| / |AD|`` is reported for every ``e`` and the best.
In float32 sweeps ``J`` carries round-off of about 1e-7, so a finite difference there is
dominated by noise at small ``e`` and by the limiter's kinks at large ``e``; for those
configurations the gradient is therefore also compared with the gradient of the float64 twin
(relative l2 difference of the whole gradient, per group).

**(b) Dot-product (adjoint) test.** ``J = dF/dq0`` is the Jacobian of the full state map. For
random ``v`` and ``w``, ``<J v, w>`` from ``jax.jvp`` and ``<v, J^T w>`` from ``jax.vjp``; the
relative difference is reported. They are two transposes of the same linearisation, so in float64
they agree to round-off whatever the limiter does.

**(c) Near a limiter switch.** Walcek's flag ``IMXMN`` is a tie comparison: a cell is "at an
extremum" when it is at least (or at most) both its neighbours, a yes/no decision, so the step is
discontinuous in ``q`` where a cell changes from monotone to extremum, and ``jax.grad`` (the
derivative of the branch taken) cannot see the jump. The test field is the smooth field of (a)
with three cells of tracer 0 along x set to ``c - g, c, c + g`` (``g = 1e-3``), a monotone triple,
and the middle cell perturbed by ``e``: for ``|e| < g`` the flag is unchanged and AD and the
finite difference should agree; for ``|e| > g`` the perturbed cell becomes an extremum and they
need not. The same is shown with the gradual rule, which is continuous. Which is seen depends on
the other kinks of the scheme (the limiter's clamps), so read the table, not the intention.

Run (GPU job, a few minutes, dominated by compilation):
    python benchmarks/gradients.py
Smoke test: JAX_PLATFORMS=cpu python benchmarks/gradients.py --quick
Output: benchmarks/output/gradients.json (``gradients_quick.json`` with ``--quick``).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import mint

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

TOPK = 2
NT = 2
DX = 36000.0
DT = 600.0
EPS_LIST = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
CONFIGS = {
    "f64": dict(dtype=jnp.float64, extremum_width=None),
    "default": dict(dtype=None, extremum_width=None),
    "gradual": dict(dtype=None, extremum_width=mint.GRADUAL_WIDTH),
    "gradual_f64": dict(dtype=jnp.float64, extremum_width=mint.GRADUAL_WIDTH),
}
#: the float64 twin of each float32 configuration, for the gradient-against-gradient comparison
TWIN = {"default": "f64", "gradual": "gradual_f64"}


def smooth(shape, rng, nmodes=3, amp=1.0):
    """A smooth random field: a few low-wavenumber cosines in each direction."""
    grids = np.meshgrid(*[np.linspace(0.0, 1.0, n) for n in shape], indexing="ij")
    out = np.zeros(shape)
    for _ in range(nmodes):
        k = rng.uniform(0.5, 2.5, len(shape)) * np.pi
        ph = rng.uniform(0, 2 * np.pi, len(shape))
        out += rng.normal() * np.prod(
            [np.cos(k[a] * grids[a] + ph[a]) for a in range(len(shape))], axis=0
        )
    return amp * out / nmodes


def build(nx, ny, nz, seed=0):
    """Smooth met and fields. Returns ``(grid, met, q0, boundary_west, weights)``."""
    rng = np.random.default_rng(seed)
    grid = mint.Grid(nx, ny, nz, dx=DX)
    sig = np.linspace(0.0, 1.0, nz + 1) ** 1.3
    sig = np.diff(sig)  # layer fractions, top first
    psb = 1000.0 + 8.0 * smooth((nx, ny), rng)
    dp = psb[..., None] * sig[None, None, :]
    xmsf = 1.0 + 0.02 * smooth((nx, ny), rng)
    ub = 10.0 + 6.0 * smooth((nx + 1, ny, nz), rng, 4)
    vb = 3.0 + 6.0 * smooth((nx, ny + 1, nz), rng, 4)
    adv = mint.AdvectionMet(ub=ub, vb=vb, wb=np.zeros((nx, ny, nz)), dp=dp, psb=psb, xmsf=xmsf)
    adv = jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), adv)
    adv = mint.adjust_winds(adv, grid, jnp.zeros((nx, ny, nz)))
    z = np.linspace(0.0, 1.0, nz)
    kz = 30.0 * (0.1 + 0.9 * z) * (1.0 + 0.3 * smooth((nx, ny, nz), rng))
    dzq = (dp * 100.0 / (1.2 * 9.8)) * (1.0 + 0.0 * dp)
    den = (1.2 / 0.029 * 6.022e23) * (0.2 + 0.8 * z)[None, None, :] * np.ones((nx, ny, nz))
    dif = jax.tree.map(
        lambda a: jnp.asarray(a, jnp.float64), mint.DiffusionMet(dzq=dzq, xzb=kz, den=den)
    )
    x, y, k = np.meshgrid(*[np.linspace(0, 1, n) for n in (nx, ny, nz)], indexing="ij")
    q0 = np.zeros((nx, ny, nz, NT))
    for t in range(NT):
        q0[..., t] = 1.0 + 0.5 * smooth((nx, ny, nz), rng)
        for _ in range(2):  # a Gaussian bump or two
            c = rng.uniform(0.25, 0.75, 3)
            q0[..., t] += 0.8 * np.exp(
                -(((x - c[0]) ** 2 + (y - c[1]) ** 2 + (k - c[2]) ** 2) / 0.04)
            )
    bcw = 1.0 + 0.2 * smooth((ny, nz, NT), rng)
    wgt = smooth((nx, ny, nz, NT), rng, 4)
    return grid, mint.TransportMet(adv, dif), jnp.asarray(q0), jnp.asarray(bcw), jnp.asarray(wgt)


def make_map(grid, met, nsteps, cfg):
    """``F(q0, bcw, kzs, ws) -> q_N`` for one configuration."""
    nx, ny, nz = grid.shape

    def fwd(q0, bcw, kzs, ws):
        bc = mint.constant_boundary(grid, NT, 1.0, topk=TOPK)._replace(west=bcw)
        a = met.advection._replace(
            ub=met.advection.ub * ws, vb=met.advection.vb * ws, wb=met.advection.wb * ws
        )
        m = mint.TransportMet(a, met.diffusion._replace(xzb=met.diffusion.xzb * kzs))

        def one(q, _):
            q, _d = mint.mint(q, m, grid, DT, topk=TOPK, boundary=bc, **cfg)
            return q, None

        return lax.scan(one, q0, None, length=nsteps)[0]

    return fwd


def rel(a, b):
    return float(abs(a - b) / max(abs(b), 1e-300))


# ------------------------------------------------------------------ (a)
def test_gradients(grid, met, q0, bcw, wgt, nsteps, ndir, eps_list):
    out, allgrads = {}, {}
    base = dict(q0=q0, bcw=bcw, kzs=jnp.asarray(1.0), ws=jnp.asarray(1.0))
    rng = np.random.default_rng(7)
    for cname, cfg in CONFIGS.items():
        fwd = make_map(grid, met, nsteps, cfg)

        def scalar(q0, bcw, kzs, ws, fwd=fwd):
            return jnp.sum(wgt * fwd(q0, bcw, kzs, ws))

        t0 = time.perf_counter()
        j = jax.jit(scalar)
        g = jax.jit(jax.grad(scalar, argnums=(0, 1, 2, 3)))
        grads = g(*base.values())
        jax.block_until_ready(grads)
        j0 = float(j(*base.values()))
        res = {}
        for gi, name in enumerate(base):
            rows = []
            for _ in range(ndir):
                v = jnp.asarray(rng.normal(size=np.shape(base[name])))
                ad = float(jnp.sum(grads[gi] * v))
                errs = []
                for e in eps_list:
                    args = dict(base)
                    args[name] = base[name] + e * v
                    jp = float(j(*args.values()))
                    args[name] = base[name] - e * v
                    jm = float(j(*args.values()))
                    errs.append(rel((jp - jm) / (2 * e), ad))
                rows.append(dict(ad=ad, rel_err=errs))
            best = [min(r["rel_err"]) for r in rows]
            res[name] = dict(
                eps=list(eps_list),
                median_err_by_eps=[
                    float(np.median([r["rel_err"][k] for r in rows])) for k in range(len(eps_list))
                ],
                best_err_each_direction=best,
                best_err_median=float(np.median(best)),
                best_err_max=float(np.max(best)),
                directional_derivative=[r["ad"] for r in rows],
            )
        out[cname] = dict(J=j0, groups=res, seconds=time.perf_counter() - t0)
        allgrads[cname] = grads
        print(f"\n[{cname}] J = {j0:.6e}  ({out[cname]['seconds']:.0f} s)")
        print(
            f"  {'group':>6} " + " ".join(f"{e:9.0e}" for e in eps_list) + "   best(median / max)"
        )
        for name, r in res.items():
            print(f"  {name:>6} " + " ".join(f"{v:9.1e}" for v in r["median_err_by_eps"])
                  + f"   {r['best_err_median']:.1e} / {r['best_err_max']:.1e}")  # fmt: skip
    print("\ngradient of the float32 sweeps against the gradient of the float64 twin "
          "(relative l2 difference)")  # fmt: skip
    for cname, twin in TWIN.items():
        if cname in allgrads and twin in allgrads:
            d = {
                name: float(jnp.linalg.norm(allgrads[cname][gi] - allgrads[twin][gi])
                            / jnp.linalg.norm(allgrads[twin][gi]))
                for gi, name in enumerate(base)
            }  # fmt: skip
            out[cname]["grad_vs_f64_twin"] = d
            print(f"  {cname:>8} vs {twin}: " + "  ".join(f"{k} {v:.1e}" for k, v in d.items()))
    return out


# ------------------------------------------------------------------ (b)
def test_adjoint(grid, met, q0, bcw, nsteps, npairs):
    out = {}
    rng = np.random.default_rng(11)
    for cname, cfg in CONFIGS.items():
        fwd = make_map(grid, met, nsteps, cfg)

        def f(q, fwd=fwd):
            return fwd(q, bcw, jnp.asarray(1.0), jnp.asarray(1.0))

        jf = jax.jit(lambda q, v: jax.jvp(f, (q,), (v,)))
        jv = jax.jit(lambda q, w: jax.vjp(f, q)[1](w)[0])
        errs, lhs = [], []
        for _ in range(npairs):
            v = jnp.asarray(rng.normal(size=q0.shape))
            w = jnp.asarray(rng.normal(size=q0.shape))
            a = float(jnp.sum(jf(q0, v)[1] * w))
            b = float(jnp.sum(v * jv(q0, w)))
            errs.append(rel(a, b))
            lhs.append(a)
        out[cname] = dict(rel_diff=errs, median=float(np.median(errs)), max=float(np.max(errs)),
                          sample_value=lhs[0])  # fmt: skip
        print(f"[{cname}] <Jv,w> vs <v,J^T w>: median {np.median(errs):.1e}, max {np.max(errs):.1e} "
              f"({npairs} pairs)")  # fmt: skip
    return out


# ------------------------------------------------------------------ (c)
def test_switch(grid, met, q_smooth, bcw, nsteps, gap=1e-3):
    nx, ny, nz = grid.shape
    i0, j0, k0 = nx // 2, ny // 2, nz // 2
    c = float(q_smooth[i0, j0, k0, 0])
    q0 = q_smooth.at[i0 - 1, j0, k0, 0].set(c - gap).at[i0 + 1, j0, k0, 0].set(c + gap)
    wgt = jnp.asarray(np.random.default_rng(3).normal(size=q0.shape))
    out = {}
    print(
        f"\n(c) monotone triple c-g, c, c+g along x (g = {gap:g}) at cell ({i0}, {j0}, {k0}), "
        f"tracer 0; the middle cell perturbed by e"
    )
    for cname in ("f64", "gradual_f64"):
        fwd = make_map(grid, met, nsteps, CONFIGS[cname])

        def scalar(q, fwd=fwd):
            return jnp.sum(wgt * fwd(q, bcw, jnp.asarray(1.0), jnp.asarray(1.0)))

        j = jax.jit(scalar)
        ad = float(jax.jit(jax.grad(scalar))(q0)[i0, j0, k0, 0])
        rows = []
        print(f"[{cname}] AD derivative {ad:+.6e}")
        for f in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.1, 2.0, 10.0, 100.0):
            e = f * gap
            d = jnp.zeros_like(q0).at[i0, j0, k0, 0].set(e)
            jp, jm, jc = float(j(q0 + d)), float(j(q0 - d)), float(j(q0))
            fd = dict(e_over_gap=f, central=(jp - jm) / (2 * e), forward=(jp - jc) / e,
                      backward=(jc - jm) / e)  # fmt: skip
            fd["rel_err_central"] = rel(fd["central"], ad)
            rows.append(fd)
            print(f"   e = {f:8.0e} gap   central {fd['central']:+.6e} (err {fd['rel_err_central']:.1e})"
                  f"  forward {fd['forward']:+.6e}  backward {fd['backward']:+.6e}")  # fmt: skip
        out[cname] = dict(ad=ad, rows=rows, gap=gap, cell=[i0, j0, k0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="8x7x6 domain, 2 steps, 2 directions")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--ndir", type=int, default=5, help="random directions per group")
    args = ap.parse_args()
    nx, ny, nz = (8, 7, 6) if args.quick else (12, 10, 9)
    nsteps = 2 if args.quick else args.steps
    ndir = 2 if args.quick else args.ndir
    npairs = 3 if args.quick else 10
    os.makedirs(OUT, exist_ok=True)
    print(
        f"device {jax.devices()[0]}; domain {nx}x{ny}x{nz}, {NT} tracers, {nsteps} steps of {DT:g} s"
    )

    grid, met, q0, bcw, wgt = build(nx, ny, nz)
    cx = float(jnp.abs(met.advection.ub).max()) * DT / DX
    cz = (
        float((jnp.abs(met.advection.wb) / (met.advection.dp / met.advection.psb[..., None])).max())
        * DT
    )
    print(f"max Courant: x {cx:.2f}, vertical {cz:.2f}")
    result = dict(
        config=dict(domain=[nx, ny, nz], nt=NT, steps=nsteps, dt=DT, topk=TOPK, courant_x=cx,
                    courant_z=cz, eps=list(EPS_LIST)),
        gradients=test_gradients(grid, met, q0, bcw, wgt, nsteps, ndir, EPS_LIST),
    )  # fmt: skip
    print("\n(b) dot-product test")
    result["adjoint"] = test_adjoint(grid, met, q0, bcw, nsteps, npairs)
    result["switch"] = test_switch(grid, met, q0, bcw, nsteps)
    path = os.path.join(OUT, "gradients_quick.json" if args.quick else "gradients.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
