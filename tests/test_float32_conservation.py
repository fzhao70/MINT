"""The default precision split -- float64 state, float32 sweeps and solve --
must conserve mass as well as all-float64 does.

Two leaks used to make it drift where float64 did not, both found by the
one-year run in ``benchmarks/mass_conservation.py``:

* **Phantom boundary flux.** A face with ``u >= 0`` takes its flux from the
  Walcek forward recurrence, a running sum of upstream mass changes -- zero at
  a still face in exact arithmetic, float32 round-off in practice. ``ALPHA``
  added it to the line. The surface face is still in every run, so this was
  ~1e-9 of the domain mass per step for everyone.
* **Diffusion rescale into the held top layer.** The float32 solve's per-column
  mass rescale also scaled the layers ``mint`` then overwrites, so the kept
  layers carried an unbalanced remainder whenever the top held tracer.

And the state itself now defaults to float64 in ``mint``.

The Kz diffusion has two forms (``mint.diffusion``): the default, whose flux
follows the mixing ratio, and REAM's, which diffuses the number density. Both
conserve each column's ``sum(q*den*dzq)``, and every diffusion test here runs
for both.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mint

DT = 300.0


# ------------------------------------------------------------ still faces


@pytest.mark.parametrize("return_flux", [True, False])
def test_advect1d_still_end_faces_carry_no_flux(return_flux):
    rng = np.random.default_rng(0)
    n, b = 12, 5
    q = jnp.asarray(0.5 + rng.random((n, b)), jnp.float32)
    u = jnp.asarray(2.0 + 8.0 * rng.random((n + 1, b)), jnp.float32)
    u = u.at[1].set(0.0).at[n - 1].set(0.0)  # both end faces still
    ps = jnp.asarray(20.0 + rng.random((n, b)), jnp.float32)
    dx = jnp.full((n, b), 36000.0, jnp.float32)
    _, _, flux = mint.advect1d(q, u, dx, ps, ps, ps, jnp.float32(DT), return_flux=return_flux)
    first, last = flux if not return_flux else (flux[0], flux[n - 2])
    assert np.all(np.asarray(first) == 0.0)
    assert np.all(np.asarray(last) == 0.0)


@pytest.mark.parametrize("return_flux", [True, False])
def test_vadvct_surface_face_carries_no_flux(return_flux):
    """The surface face is still by construction; its flux must be exactly 0,
    not the forward recurrence's float32 remainder.
    """
    rng = np.random.default_rng(1)
    n, b = 10, 6
    q = jnp.asarray(0.5 + rng.random((n, b)), jnp.float32)
    w = jnp.asarray(1e-5 * (0.2 + rng.random((n + 1, b))), jnp.float32)  # toward surface
    w = w.at[n].set(0.0)
    ps = jnp.asarray(20.0 + rng.random((n, b)), jnp.float32)
    dz = ps / ps.sum(0)
    _, _, flux = mint.vadvct(q, w, dz, ps, ps, ps, jnp.float32(DT), return_flux=return_flux)
    last = flux[1] if not return_flux else flux[n - 1]
    assert np.all(np.asarray(last) == 0.0)


def _closed_met(nx, ny, nz, seed):
    """Random divergent winds with every boundary face of the swept block
    still: x faces 1 and nx-1, y faces 1 and ny-1, the face under the held
    top layer, and (implicitly) the surface.
    """
    rng = np.random.default_rng(seed)
    f = rng.random
    ub = (f((nx + 1, ny, nz)) - 0.5) * 20
    vb = (f((nx, ny + 1, nz)) - 0.5) * 20
    wb = (f((nx, ny, nz)) - 0.5) * 2e-5
    ub[[0, 1, nx - 1, nx]] = 0.0
    vb[:, [0, 1, ny - 1, ny]] = 0.0
    wb[:, :, :2] = 0.0
    dp = 18 + 4 * f((nx, ny, nz))
    return mint.AdvectionMet(
        ub=ub, vb=vb, wb=wb, dp=dp, psb=dp.sum(2), xmsf=0.95 + 0.1 * f((nx, ny))
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_default_split_conserves_a_closed_domain_like_float64(seed):
    """With no flux through any boundary face, ALPHA's line identities make
    ``sum(q1*tpsz/xmsf^2) == sum(q0*dp/xmsf^2)`` over the swept block. Before
    the still-face fix the default split missed this by ~1e-9 per step.
    """
    nx, ny, nz, nt = 11, 9, 8, 3
    met = _closed_met(nx, ny, nz, seed)
    grid = mint.Grid(nx, ny, nz, dx=20000.0)
    q0 = jnp.asarray(0.5 + np.random.default_rng(seed + 10).random((nx, ny, nz, nt)))
    q1, diag = mint.advect3d(q0, met, grid, DT, topk=1)
    w0 = (np.asarray(met.dp) / np.asarray(met.xmsf)[:, :, None] ** 2)[..., None]
    w1 = (np.asarray(diag.tpsz) / np.asarray(met.xmsf)[:, :, None] ** 2)[..., None]
    blk = (slice(1, nx - 1), slice(1, ny - 1), slice(1, nz))
    m0 = (np.asarray(q0) * w0)[blk].sum((0, 1, 2))
    m1 = (np.asarray(q1) * w1)[blk].sum((0, 1, 2))
    np.testing.assert_allclose(m1, m0, rtol=1e-13, atol=0)
    assert np.all(np.asarray(diag.tf) == 0.0)


# ------------------------------------------------------------ held top layer


def _column_case(topk, kz_top, seed=0):
    rng = np.random.default_rng(seed)
    nx, ny, nz, nt = 5, 4, 12, 2
    dp = np.linspace(40.0, 90.0, nz)
    dzq = np.geomspace(1800.0, 60.0, nz)
    den = 2.5e25 * (dp / dzq) / (dp[-1] / dzq[-1])  # den*dzq proportional to dp
    kz = 60.0 * rng.random(nz)
    kz[:topk] = kz_top

    def full(a):
        return np.broadcast_to(a, (nx, ny, nz)).copy()

    met = mint.DiffusionMet(dzq=full(dzq), xzb=full(kz), den=full(den))
    q = 0.5 + rng.random((nx, ny, nz, nt))
    q[:, :, :topk, 1] = 0.0  # tracer 1: empty top
    return met, jnp.asarray(q), dp


FORMS = pytest.mark.parametrize("mixing_ratio", [True, False], ids=["mixing-ratio", "ream"])


@FORMS
@pytest.mark.parametrize("topk", [1, 2, 3])
def test_float32_rescale_does_not_leak_into_the_held_top(topk, mixing_ratio):
    """Kz = 0 into the held layers: the kept layers must conserve exactly,
    whether or not the top holds tracer. The whole-column rescale missed by
    ~5e-9 per step when it did.
    """
    met, q, dp = _column_case(topk, kz_top=0.0)
    tend, _ = mint.vertical_diffusion(
        q, met, DT, tendency_dtype=jnp.float64, keep_from=topk, absolute_molec=not mixing_ratio
    )
    q1 = q + tend * DT
    w = dp[topk:][None, None, :, None]
    m0 = (np.asarray(q)[:, :, topk:] * w).sum((0, 1, 2))
    m1 = (np.asarray(q1)[:, :, topk:] * w).sum((0, 1, 2))
    np.testing.assert_allclose(m1, m0, rtol=1e-13, atol=0)


@FORMS
@pytest.mark.parametrize("topk", [1, 2])
def test_float32_keeps_the_genuine_top_sink(topk, mixing_ratio):
    """Kz > 0 into the held layers is a real sink (REAM discards what diffuses
    up). The float32 default must lose what float64 loses, to float32
    accuracy in that exchange.
    """
    met, q, dp = _column_case(topk, kz_top=15.0)
    w = dp[topk:][None, None, :, None]
    change = {}
    for name, dt in (("f32", None), ("f64", jnp.float64)):
        tend, _ = mint.vertical_diffusion(
            q,
            met,
            DT,
            tendency_dtype=jnp.float64,
            dtype=dt,
            keep_from=topk,
            absolute_molec=not mixing_ratio,
        )
        q1 = q + tend * DT
        change[name] = ((np.asarray(q1) - np.asarray(q))[:, :, topk:] * w).sum((0, 1, 2))
    assert np.all(np.abs(change["f64"]) > 0)
    np.testing.assert_allclose(change["f32"], change["f64"], rtol=1e-5)


@FORMS
def test_keep_from_zero_is_the_whole_column_rescale(mixing_ratio):
    met, q, _ = _column_case(2, kz_top=0.0)
    kw = dict(tendency_dtype=jnp.float64, absolute_molec=not mixing_ratio)
    a, _ = mint.vertical_diffusion(q, met, DT, **kw)
    b, _ = mint.vertical_diffusion(q, met, DT, keep_from=0, **kw)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@FORMS
@pytest.mark.parametrize("dtype", [None, jnp.float64], ids=["float32-solve", "float64-solve"])
def test_whole_column_mass_is_conserved_in_both_forms(dtype, mixing_ratio):
    """``sum(q*den*dzq)`` of every column, unchanged by one call: by the matrix
    in a float64 solve, by the rescale in the default float32 one. Kz reaches
    into every layer here, so nothing hides behind a still interface.
    """
    met, q, _ = _column_case(2, kz_top=15.0)
    tend, rel = mint.vertical_diffusion(
        q, met, DT, tendency_dtype=jnp.float64, dtype=dtype, absolute_molec=not mixing_ratio
    )
    q1 = np.asarray(q) + np.asarray(tend) * DT
    assert np.abs(q1 - np.asarray(q)).max() > 1e-3, "the columns should have mixed"
    w = (np.asarray(met.den) * np.asarray(met.dzq))[..., None]
    m0 = (np.asarray(q) * w).sum(2)
    m1 = (q1 * w).sum(2)
    np.testing.assert_allclose(m1, m0, rtol=1e-13, atol=0)
    # the solve's own error, before any rescale: round-off of its precision
    worst = np.abs(np.asarray(rel)).max()
    assert worst < (1e-13 if dtype is not None else 1e-5)


@FORMS
@pytest.mark.parametrize("topk", [1, 3])
def test_kept_layers_budget_closes_with_the_exchange_in_float64(topk, mixing_ratio):
    """Kz > 0 into the held layers, float64 solve, one sub-cycle: the kept
    layers change by exactly the flux across the interface above them, in the
    form that is being solved -- ``dt*kz*(C[k-1] - C[k])/delh`` for REAM's,
    ``dt*kz*rho*(q[k-1] - q[k])/delh`` for the mixing-ratio form -- and the
    whole column's mass does not change at all.
    """
    met, q, _ = _column_case(topk, kz_top=15.0)
    tend, rel = mint.vertical_diffusion(
        q,
        met,
        DT,
        nstep=1,
        tendency_dtype=jnp.float64,
        dtype=jnp.float64,
        keep_from=topk,
        absolute_molec=not mixing_ratio,
    )
    q0 = np.asarray(q)
    q1 = q0 + np.asarray(tend) * DT
    den, dzq, kz = (np.asarray(a)[..., None] for a in (met.den, met.dzq, met.xzb))
    w = den * dzq
    k = topk
    delh = (dzq[:, :, k - 1] + dzq[:, :, k]) / 2.0
    if mixing_ratio:
        rho = (den[:, :, k - 1] + den[:, :, k]) / 2.0
        flux = DT * kz[:, :, k - 1] * rho * (q1[:, :, k - 1] - q1[:, :, k]) / delh
    else:
        c1 = q1 * den
        flux = DT * kz[:, :, k - 1] * (c1[:, :, k - 1] - c1[:, :, k]) / delh
    m0 = (q0 * w)[:, :, k:].sum(2)
    m1 = (q1 * w)[:, :, k:].sum(2)
    assert np.abs(flux).max() > 1e-6 * m0.max(), "the fixture should exchange a visible amount"
    np.testing.assert_allclose(m1 - m0, flux, rtol=1e-9, atol=1e-13 * m0.max())
    assert np.abs(np.asarray(rel)).max() < 1e-13
    np.testing.assert_allclose((q1 * w).sum(2), (q0 * w).sum(2), rtol=1e-13, atol=0)


@FORMS
def test_float32_diffusion_does_not_drift_over_many_steps(mixing_ratio):
    """The drift this file exists for was systematic: the same float32 matrix
    every step, the same sign of error, linear growth (3e-8 per step unrescaled).
    600 steps of the default float32 solve on a float64 state, the held top
    isolated by Kz = 0: the kept layers' mass must stay where it started.
    """
    topk = 2
    met, q, dp = _column_case(topk, kz_top=0.0)
    w = dp[topk:][None, None, :, None]

    @jax.jit
    def run(q):
        def one(q, _):
            tend, _ = mint.vertical_diffusion(
                q,
                met,
                DT,
                tendency_dtype=jnp.float64,
                keep_from=topk,
                absolute_molec=not mixing_ratio,
            )
            # as ``mint`` does: apply over k = topk-1.., then restore the held top
            new = q.at[:, :, topk - 1 :, :].add(tend[:, :, topk - 1 :, :] * DT)
            return new.at[:, :, :topk, :].set(q[:, :, :topk, :]), None

        return jax.lax.scan(one, q, None, length=600)[0]

    q1 = np.asarray(run(q))
    assert np.abs(q1 - np.asarray(q))[:, :, topk:].max() > 1e-2, "the columns should have mixed"
    m0 = (np.asarray(q)[:, :, topk:] * w).sum(2)  # every column and tracer on its own
    m1 = (q1[:, :, topk:] * w).sum(2)
    np.testing.assert_allclose(m1, m0, rtol=1e-13, atol=0)


def test_keep_from_is_validated():
    met, q, _ = _column_case(1, kz_top=0.0)
    with pytest.raises(ValueError, match="keep_from"):
        mint.vertical_diffusion(q, met, DT, keep_from=q.shape[2])


# ------------------------------------------------------------ state dtype


def _tiny():
    nx, ny, nz = 6, 5, 6
    grid = mint.Grid(nx, ny, nz, dx=36000.0)
    dp = np.full((nx, ny, nz), 20.0)
    adv = mint.AdvectionMet(
        ub=np.full((nx + 1, ny, nz), 3.0),
        vb=np.zeros((nx, ny + 1, nz)),
        wb=np.zeros((nx, ny, nz)),
        dp=dp,
        psb=dp.sum(2),
        xmsf=np.ones((nx, ny)),
    )
    dif = mint.DiffusionMet(
        dzq=np.full((nx, ny, nz), 300.0),
        xzb=np.full((nx, ny, nz), 5.0),
        den=np.full((nx, ny, nz), 2.5e25),
    )
    return grid, mint.TransportMet(adv, dif), np.ones((nx, ny, nz, 2), np.float32), 1


def test_mint_state_defaults_to_float64():
    grid, met, q, topk = _tiny()
    out, _ = mint.mint(q, met, grid, DT, topk=topk)
    assert out.dtype == jnp.float64


def test_mint_rejects_a_non_float64_state():
    """The precision floor (README, "Precision"): the state is float64 always.
    A float32 q is promoted, but asking for a float32 or pass-through state raises.
    """
    grid, met, q, topk = _tiny()
    out, _ = mint.mint(q, met, grid, DT, topk=topk)
    assert out.dtype == jnp.float64
    for bad in (None, jnp.float32, np.float32):
        with pytest.raises(ValueError, match="must be float64"):
            mint.mint(q, met, grid, DT, topk=topk, state_dtype=bad)
    out3, _ = mint.advect3d(q, met.advection, grid, DT, topk=topk)
    assert out3.dtype == jnp.float64
