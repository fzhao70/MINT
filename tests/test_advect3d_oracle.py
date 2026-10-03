"""``advect3d`` against an independent transcription of ``ADVECT``.

``ADVECT`` reads model globals, so unlike the 1-D kernels it cannot be lifted
into a standalone C++ translation unit. Instead ``reference/seq_advect3d.py``
transcribes it as sequential numpy loops on top of the 1-D oracles that *are*
validated against the compiled C++ (see ``test_seq_reference.py``). The two
implementations were written independently from the same C, so agreement is
real evidence about the driver-level logic: the index ranges, the sweep order,
the ``ALPHA`` rescale and where each unit conversion enters.

Run with ``accum_dtype=float32`` so the mass sums match REAM's own arithmetic.
The production default is float64 (see :mod:`mint.advection.advect3d`),
which is checked separately to be a small, one-signed improvement rather than a
behaviour change.
"""

from __future__ import annotations

import os
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from mint import AdvectionMet, Grid, advect3d

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference")))

DT = 300.0
DX = 36000.0


def _fixture(seed, nx=9, ny=8, nz=7, topk=1, background=0.5):
    """Randomised but CFL-sane fields with a nonzero background.

    The background matters: ``ALPHA`` divides by a line's tracer mass, so a
    line of exact zeros is a 0/0 that REAM never encounters and the oracle
    reproduces faithfully as NaN. Real tracers always carry a background.
    """
    rng = np.random.default_rng(seed)

    def f32(*s):
        return rng.random(s).astype(np.float32)

    dp = (18.0 + 4.0 * f32(nx, ny, nz)).astype(np.float32)
    psb = (990.0 + 20.0 * f32(nx, ny)).astype(np.float32)
    met = AdvectionMet(
        # |u| dt/dx <= 0.5 needs |u| <= 60; stay well inside
        ub=((f32(nx + 1, ny, nz) - 0.5) * 40.0).astype(np.float32),
        vb=((f32(nx, ny + 1, nz) - 0.5) * 40.0).astype(np.float32),
        # dz0 = dp/psb ~ 0.02, so |w| dt/dz0 <= 0.5 needs |w| <= 3.3e-5
        wb=((f32(nx, ny, nz) - 0.5) * 4.0e-5).astype(np.float32),
        dp=dp,
        psb=psb,
        xmsf=(0.95 + 0.1 * f32(nx, ny)).astype(np.float32),
    )
    q = (background + f32(nx, ny, nz, 1)).astype(np.float32)
    grid = Grid(nx, ny, nz, dx=DX)
    return grid, met, q, topk


# The oracle transcribes REAM's C, including its two map-factor/gravity
# inconsistencies that advect3d corrects by default (README, Deviations 6-7).
REAM_EXACT = dict(area_weighted=False, g_flux=9.81)


def _run_oracle(grid, met, q, mw, topk, ifhadv=True):
    from seq_advect3d import advect_seq

    return advect_seq(
        np.asarray(q)[..., 0].copy(),
        np.asarray(met.ub),
        np.asarray(met.vb),
        np.asarray(met.wb),
        np.asarray(met.dp),
        np.asarray(met.psb),
        float(grid.dx),
        np.asarray(met.xmsf),
        float(DT),
        topk,
        float(mw),
        ifhadv,
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("topk", [1, 2])
def test_matches_oracle(seed, topk):
    grid, met, q, topk = _fixture(seed, topk=topk)
    mw = 46.0 / 28.9

    q_jax, diag = advect3d(
        q,
        met,
        grid,
        np.float32(DT),
        topk=topk,
        mw_ratio=np.array([mw], np.float32),
        accum_dtype=jnp.float32,
        **REAM_EXACT,
    )
    q_ref, ref = _run_oracle(grid, met, q, mw, topk)

    assert np.all(np.isfinite(q_ref)), "oracle produced non-finite values"

    # The pressure pre-update is pure stencil work; it should agree tightly.
    for name in ("tpsx", "tpsy", "tpsz"):
        got = np.asarray(getattr(diag, name), np.float64)
        want = np.asarray(ref[name], np.float64)
        np.testing.assert_allclose(
            got,
            want,
            rtol=2e-6,
            atol=2e-6 * np.abs(want).max(),
            err_msg=f"{name} (seed={seed}, topk={topk})",
        )

    # q: the two differ only by float32 round-off and the reduction order of
    # the ALPHA mass sums (sequential loop vs jnp.sum).
    got = np.asarray(q_jax, np.float64)[..., 0]
    np.testing.assert_allclose(
        got,
        np.asarray(q_ref, np.float64),
        rtol=5e-5,
        atol=5e-5 * np.abs(q_ref).max(),
        err_msg=f"q (seed={seed}, topk={topk})",
    )

    # ALPHA itself, via the reported per-direction maxima.
    np.testing.assert_allclose(
        np.asarray(diag.alpha_max, np.float64)[:, 0],
        np.asarray(ref["scale"], np.float64),
        rtol=5e-5,
        err_msg=f"alpha_max (seed={seed}, topk={topk})",
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_matches_oracle_flux_diagnostics(seed):
    grid, met, q, topk = _fixture(seed)
    mw = 48.0 / 28.9
    _, diag = advect3d(
        q,
        met,
        grid,
        np.float32(DT),
        topk=topk,
        mw_ratio=np.array([mw], np.float32),
        accum_dtype=jnp.float32,
        **REAM_EXACT,
    )
    _, ref = _run_oracle(grid, met, q, mw, topk)

    for name in ("xflux", "yflux", "zflux"):
        got = np.asarray(getattr(diag, name), np.float64)[..., 0]
        want = np.asarray(ref[name], np.float64)
        scale = max(np.abs(want).max(), 1e-30)
        np.testing.assert_allclose(
            got, want, rtol=0.0, atol=2e-4 * scale, err_msg=f"{name} (seed={seed})"
        )

    for i, name in enumerate(("xtf", "ytf", "ztf")):
        got = float(np.asarray(diag.tf)[i, 0])
        want = float(ref[name])
        assert abs(got - want) <= 2e-4 * max(abs(want), 1e-30), f"{name}: {got} vs {want}"


def test_ifhadv_false_matches_oracle():
    grid, met, q, topk = _fixture(5)
    mw = 1.0
    q_jax, _ = advect3d(
        q,
        met,
        grid,
        np.float32(DT),
        topk=topk,
        mw_ratio=np.array([mw], np.float32),
        accum_dtype=jnp.float32,
        ifhadv=False,
        **REAM_EXACT,
    )
    q_ref, _ = _run_oracle(grid, met, q, mw, topk, ifhadv=False)
    np.testing.assert_allclose(
        np.asarray(q_jax, np.float64)[..., 0],
        np.asarray(q_ref, np.float64),
        rtol=5e-5,
        atol=5e-5 * np.abs(q_ref).max(),
    )


def test_float64_accumulation_is_a_small_improvement_not_a_change():
    """The production default accumulates ``ALPHA`` in float64. Confirm that
    only moves ``q`` by float32 round-off relative to REAM's own float32
    arithmetic -- i.e. it is a precision fix, not a different scheme.
    """
    grid, met, q, topk = _fixture(11)
    mw = np.array([1.0], np.float32)
    q32, d32 = advect3d(
        q, met, grid, np.float32(DT), topk=topk, mw_ratio=mw, accum_dtype=jnp.float32
    )
    q64, d64 = advect3d(
        q, met, grid, np.float32(DT), topk=topk, mw_ratio=mw, accum_dtype=jnp.float64
    )
    a32 = np.asarray(q32, np.float64)
    a64 = np.asarray(q64, np.float64)
    rel = np.abs(a64 - a32).max() / np.abs(a32).max()
    assert rel < 1e-5, f"float64 accumulation changed q by {rel:.2e}"
    # and the alphas agree to the same order
    np.testing.assert_allclose(
        np.asarray(d64.alpha_max, np.float64),
        np.asarray(d32.alpha_max, np.float64),
        rtol=1e-5,
    )
