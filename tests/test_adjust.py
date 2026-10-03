"""``adjust_winds``: REAM's ``ADJUV``/``ADJW`` mass-consistency adjustment.

The property that matters is the one the transport depends on: with the
adjusted winds, the pressure pre-update's ``tpsz`` equals ``dp + dt*dpdt`` --
the air mass the next step will be handed -- so no air, and no tracer, is
created or destroyed between steps. Without it, tracer that reaches a surface
layer the winds keep filling with air drains away (the "ground trap").
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mint


def _met(nx, ny, nz, seed, wind=20.0):
    rng = np.random.default_rng(seed)
    f = rng.random
    dp = 20 + 10 * f((nx, ny, nz))
    return mint.AdvectionMet(
        ub=(f((nx + 1, ny, nz)) - 0.5) * wind,
        vb=(f((nx, ny + 1, nz)) - 0.5) * wind,
        wb=(f((nx, ny, nz)) - 0.5) * 1e-5,
        dp=dp,
        psb=dp.sum(2),
        xmsf=0.9 + 0.2 * f((nx, ny)),
    )


@pytest.mark.parametrize("shape", [(16, 11, 8), (3, 3, 3), (4, 7, 5), (9, 4, 12)])
@pytest.mark.parametrize("dt", [300.0, 45.0])
def test_pre_update_returns_the_next_dp(shape, dt):
    nx, ny, nz = shape
    grid = mint.Grid(nx, ny, nz, dx=20000.0)
    met = _met(nx, ny, nz, seed=sum(shape))
    dpdt = (np.random.default_rng(7).random((nx, ny, nz)) - 0.5) * 1e-3
    adj, res = mint.adjust_winds(met, grid, dpdt, return_residual=True)
    tpsz = mint.pressure_pre_update(adj, grid, dt)[2][1:-1, 1:-1]
    want = (met.dp + dt * dpdt)[1:-1, 1:-1]
    np.testing.assert_allclose(np.asarray(tpsz), want, rtol=1e-13, atol=0)
    assert float(jnp.abs(res).max()) < 1e-15
    # and the raw winds were nowhere near it
    raw = mint.pressure_pre_update(jax.tree.map(jnp.asarray, met), grid, dt)[2][1:-1, 1:-1]
    assert float(jnp.abs(raw - want).max()) > 1e-3


def test_dpdt_defaults_to_holding_dp_fixed():
    grid = mint.Grid(8, 7, 6, dx=20000.0)
    met = _met(8, 7, 6, seed=3)
    tpsz = mint.pressure_pre_update(mint.adjust_winds(met, grid), grid, 300.0)[2]
    np.testing.assert_allclose(np.asarray(tpsz)[1:-1, 1:-1], met.dp[1:-1, 1:-1], rtol=1e-13, atol=0)


def test_incoming_wb_is_ignored():
    """REAM zeroes WB before ADJUV; the result must not depend on it."""
    grid = mint.Grid(8, 7, 6, dx=20000.0)
    met = _met(8, 7, 6, seed=4)
    a = mint.adjust_winds(met, grid)
    b = mint.adjust_winds(met._replace(wb=np.zeros_like(met.wb)), grid)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_consistent_winds_come_back_unchanged():
    """A horizontally non-divergent flow with dp fixed has nothing to adjust:
    u and v are returned as they were and wb is zero.
    """
    nx, ny, nz = 12, 10, 5
    grid = mint.Grid(nx, ny, nz, dx=20000.0)

    def still_ends(n):
        """sin(pi s) on corners 1..n-1, exactly zero there and outside
        (np.sin(np.pi) is 1.2e-16, not 0).
        """
        s = np.zeros(n + 1)
        k = np.arange(2, n - 1)
        s[k] = np.sin(np.pi * (k - 1) / (n - 2))
        return s

    sx, sy = still_ends(nx), still_ends(ny)
    psi = np.outer(sx, sy)
    ub = np.repeat((psi[:, 1:] - psi[:, :-1])[:, :, None], nz, 2) * 10
    vb = np.repeat(-(psi[1:, :] - psi[:-1, :])[:, :, None], nz, 2) * 10
    dp = np.broadcast_to(np.linspace(30, 60, nz), (nx, ny, nz)).copy()
    met = mint.AdvectionMet(
        ub=ub, vb=vb, wb=np.zeros((nx, ny, nz)), dp=dp, psb=dp.sum(2), xmsf=np.ones((nx, ny))
    )
    adj = mint.adjust_winds(met, grid)
    np.testing.assert_allclose(np.asarray(adj.ub), ub, rtol=1e-14, atol=0)
    np.testing.assert_allclose(np.asarray(adj.vb), vb, rtol=1e-14, atol=0)
    # Exactly still, not merely small: a float32 sweep's end-face flux is exact
    # only where the wind is exactly zero, so round-off here would leak mass.
    assert np.all(np.asarray(adj.wb) == 0.0)
    assert np.all(np.asarray(adj.ub)[[1, nx - 1]] == 0.0)
    assert np.all(np.asarray(adj.vb)[:, [1, ny - 1]] == 0.0)


def test_tracer_that_reaches_the_ground_is_not_lost():
    """The ground trap, end to end. A sinking wind with no horizontal outflow
    piles air into the surface layer; the next step re-reads dp and discards
    it, and the tracer with it. With the adjusted winds the same met conserves
    the tracer across steps.
    """
    nx, ny, nz = 8, 8, 12
    grid = mint.Grid(nx, ny, nz, dx=20000.0)
    rng = np.random.default_rng(5)
    dp = np.broadcast_to(np.linspace(40, 90, nz), (nx, ny, nz)).copy()
    raw = mint.AdvectionMet(
        ub=(rng.random((nx + 1, ny, nz)) - 0.5) * 6,
        vb=(rng.random((nx, ny + 1, nz)) - 0.5) * 6,
        wb=np.where(np.arange(nz) >= 2, -1.5e-5, 0.0) * np.ones((nx, ny, nz)),
        dp=dp,
        psb=dp.sum(2),
        xmsf=np.ones((nx, ny)),
    )
    q0 = np.zeros((nx, ny, nz, 1))
    q0[1:-1, 1:-1, nz - 3, 0] = 1.0  # just above the ground
    w = dp[1:-1, 1:-1, 1:, None]

    # Across a step, measured the way the next step sees it (with dp): mass
    # after = mass before + net boundary flux. The adjusted met closes it; the
    # raw one does not.
    def budget_residual(met):
        met = jax.tree.map(jnp.asarray, met)
        q, d = mint.mint(
            jnp.asarray(q0),
            mint.TransportMet(met, _no_diffusion(nx, ny, nz)),
            grid,
            300.0,
            topk=1,
            idifu=False,
        )
        p2m = mint.grid.p2m(grid.dx)
        m0 = float((q0[1:-1, 1:-1, 1:] * w).sum()) * p2m
        m1 = float((np.asarray(q)[1:-1, 1:-1, 1:] * w).sum()) * p2m
        tf = float(np.asarray(d.advection[0].tf).sum())
        return abs(m1 - m0 - tf) / m0

    assert budget_residual(mint.adjust_winds(raw, grid)) < 1e-12
    assert budget_residual(raw) > 1e-3


def _no_diffusion(nx, ny, nz):
    z = jnp.zeros((nx, ny, nz))
    return mint.DiffusionMet(dzq=z + 100.0, xzb=z, den=z + 2.5e25)


@pytest.mark.parametrize("area_weighted", [True, False])
def test_uniform_field_on_a_varying_map_factor(area_weighted):
    """A well-mixed tracer must stay well mixed under divergent, adjusted winds
    on a grid whose map factor varies (README, Deviations item 6). The
    defaults keep it to round-off. REAM's own form (non-area-weighted pressure
    update, and g = 9.81 in the kernel's fluxes against 9.8 in P2M; Deviations
    6-7) moves the air with a different flux from the tracer, and the field
    drifts -- this pins that the switches really are REAM's.
    """
    nx, ny, nz, topk = 24, 18, 8, 2
    grid = mint.Grid(nx, ny, nz, dx=36000.0)
    met = _met(nx, ny, nz, seed=11, wind=10.0)
    yy = np.linspace(0.0, 1.0, ny)[None, :]
    met = met._replace(xmsf=np.broadcast_to(0.99 + 0.07 * yy**2, (nx, ny)).copy())  # Lambert-like
    dpdt = (np.random.default_rng(5).random((nx, ny, nz)) - 0.5) * 2e-4
    adj = mint.adjust_winds(met, grid, dpdt, area_weighted=area_weighted)
    q = jnp.ones((nx, ny, nz, 1))
    q1, _ = mint.advect3d(
        q,
        adj,
        grid,
        100.0,
        topk=topk,
        dtype=jnp.float64,
        area_weighted=area_weighted,
        g_flux=None if area_weighted else 9.81,
    )
    err = float(jnp.abs(q1[1:-1, 1:-1, topk:] - 1).max())
    if area_weighted:
        assert err < 1e-12, err
    else:
        assert err > 1e-6, err
