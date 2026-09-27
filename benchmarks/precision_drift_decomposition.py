"""Decompose the float32 diffusion mass drift into its three possible sources:
the matrix coefficients, the per-tracer solve arithmetic, and the state store.
"""
import jax
import jax.numpy as jnp
import numpy as np

from chem_transport.diffusion import tri_solve

f32, f64 = jnp.float32, jnp.float64


def build(layerh, kz, dt, nstep, mdt):
    """The implicit matrix, in dtype `mdt`. Same algebra as diffuse_column."""
    h = jnp.asarray(layerh, mdt); k = jnp.asarray(kz, mdt)
    delt = jnp.asarray(dt, mdt) / nstep
    delh = (h[1:] + h[:-1]) / 2.0
    a_up = delt * k[:-1] / h[1:] / delh
    a_dn = delt * k[:-1] / h[:-1] / delh
    z = jnp.zeros_like(a_up[:1])
    diag = 1.0 + jnp.concatenate([z, a_up]) + jnp.concatenate([a_dn, z])
    return -a_up[::-1], -a_dn[::-1], diag[::-1]


def column_sums(layerh, above, below, diag):
    """Thickness-weighted column sums of the (reversed) matrix, in float64.

    Exact conservation requires these to equal the reversed layer thickness.
    Any deviation is the operator itself failing to conserve.
    """
    h = np.asarray(layerh, np.float64)[::-1]
    a = np.asarray(above, np.float64); b = np.asarray(below, np.float64)
    d = np.asarray(diag, np.float64)
    # (h is already reversed to the solver's ordering)
    out = h * d
    out[1:] += h[:-1] * a          # above[j] sits in row j, column j+1
    out[:-1] += h[1:] * b          # below[j] sits in row j+1, column j
    return out, h


def run(layerh, kz, dt, nstep, mdt, sdt, stdt, nsteps=2000, seed=0):
    above, below, diag = build(layerh, kz, dt, nstep, mdt)
    above, below, diag = (jnp.asarray(x, sdt) for x in (above, below, diag))

    @jax.jit
    def one(c):
        r = jnp.asarray(c[::-1], sdt)
        for _ in range(nstep):
            r = tri_solve(above, below, diag, r)
        return jnp.asarray(r[::-1], stdt)

    rng = np.random.default_rng(seed)
    c = jnp.asarray(rng.uniform(.1, 1., len(layerh)), stdt)
    h = np.asarray(layerh, np.float64)
    d = []
    for _ in range(nsteps):
        m0 = float(np.sum(np.asarray(c, np.float64) * h))
        c = one(c)
        c = c.at[-1].add(jnp.asarray(0.05, stdt))
        d.append((float(np.sum(np.asarray(c, np.float64) * h)) - 0.05 * h[-1] - m0) / m0)
    d = np.array(d)
    return d


def main():
    z = np.load("reference/diffu_cases.npz")
    layerh, kz, _ = np.asarray(z["n3__pbl__random__in"], np.float64)
    dt, nstep = 300.0, 3

    print("Weighted column sums of the implicit matrix vs the exact requirement")
    print("(exact conservation needs every entry to be 0):")
    for name, mdt in (("float64 matrix", f64), ("float32 matrix", f32)):
        a, b, dg = build(layerh, kz, dt, nstep, mdt)
        cs, h = column_sums(layerh, a, b, dg)
        rel = (cs - h) / h
        print(f"  {name}: max |rel dev| {np.abs(rel).max():.3e}   "
              f"mean rel dev {rel.mean():+.3e}   "
              f"sum(dev*1)/sum|dev| {abs(rel.sum())/max(np.abs(rel).sum(),1e-300):.4f}")
    print()

    print(f"{'variant':<34} {'per-step':>12} {'|sum|/sum|.|':>13} {'model year':>13}")
    print("-" * 76)
    for label, mdt, sdt, stdt in [
        ("A all float64",                  f64, f64, f64),
        ("B float64, state stored f32",    f64, f64, f32),
        ("C matrix f32, rest f64",         f32, f64, f64),
        ("D solve f32, matrix+state f64",  f64, f32, f64),
        ("E all float32 (the default)",    f32, f32, f32),
    ]:
        d = run(layerh, kz, dt, nstep, mdt, sdt, stdt)
        ratio = abs(d.sum()) / max(np.abs(d).sum(), 1e-300)
        print(f"{label:<34} {d.mean():+12.2e} {ratio:13.4f} {d.mean()*105120:+13.2e}")


if __name__ == "__main__":
    main()
