"""Implicit Kz diffusion against the C++ reference and its own
mathematical properties.

``reference/diffu_cases.npz`` is produced by ``reference/build.sh`` +
``reference/gen_diffu_cases.py``, which lift ``TRI_SOLVER``
(``emissions.cpp:324``) and ``TDIFFU_1D`` (``mint.cpp:55``) verbatim out of
REAM and drive them with 189 structured cases.

The corpus is REAM's own scheme, the number-density form, which is what
``diffuse_column`` solves when it is not given ``den``. The library default one
level up (``vertical_diffusion``, ``mint``) is the mixing-ratio form, a
deliberate deviation from REAM; its tests are at the end of this file and the
column-driver tests run for both forms.

These tests pin the **float64** path explicitly, because the library default
is now float32 (2.6x faster, at the cost of ~0.3% mass drift per model year --
see ``diffusion.diffuse_column``). The C++ reference is float64, so validating
against it means asking for float64.

Unlike the advection kernels this path is all float64 and has no limiter, so the
agreement is tight and the properties are exact rather than approximate: the
matrix rows sum to 1 (a constant profile is a fixed point) and the
thickness-weighted column sums telescope (mass is conserved). Both are checked
directly, which is more than REAM does -- it only compares total mass against
a 2% tolerance at runtime and calls ``exit(0)`` on failure.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mint.diffusion import (
    DiffusionMet,
    diffuse_column,
    tri_solve,
    vertical_diffusion,
)

CASES = os.path.join(os.path.dirname(__file__), "..", "reference", "diffu_cases.npz")
DT = 300.0

_Z = np.load(CASES) if os.path.exists(CASES) else None
_NAMES = sorted(k[: -len("__out")] for k in _Z.files if k.endswith("__out")) if _Z else []

pytestmark = pytest.mark.skipif(
    _Z is None,
    reason="diffusion corpus missing; run reference/build.sh then gen_diffu_cases.py",
)


def _unpack(name):
    layerh, kz, cinit = np.asarray(_Z[name + "__in"], dtype=np.float64)
    nstep = int(name.split("__")[0][1:])
    return layerh, kz, cinit, nstep, np.asarray(_Z[name + "__out"], dtype=np.float64)


# ------------------------------------------------------------------ reference


@pytest.mark.parametrize("name", _NAMES)
def test_matches_reference(name):
    layerh, kz, cinit, nstep, cref = _unpack(name)
    cfinal, rel = diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)
    cfinal = np.asarray(cfinal, np.float64)

    scale = max(float(np.abs(cref).max()), 1e-300)
    np.testing.assert_allclose(cfinal, cref, rtol=1e-12, atol=1e-12 * scale)
    # REAM's own check, as a returned value rather than an abort
    assert abs(float(rel)) < 1e-12, f"{name}: mass changed by {float(rel):.3e}"


# --------------------------------------------------------------- exact properties


@pytest.mark.parametrize("name", [n for n in _NAMES if n.endswith("__constant")])
def test_constant_profile_is_a_fixed_point(name):
    """The implicit matrix has unit row sums, so a spatially constant
    concentration cannot change no matter what ``kz`` does.

    Exact in the matrix structure, but not in floating point: the diagonal is
    ``1 + a_up + a_dn`` while the off-diagonals are ``-a_up`` and ``-a_dn``, so
    the row sum is a cancellation that loses digits as the couplings grow. For
    the ``extreme`` fixture (``kz = 5e4``) the couplings reach ~160, costing
    about two digits, and the residual is ~2e-14 rather than zero. That is a
    property of the scheme, not of this port -- REAM computes the same matrix.
    """
    layerh, kz, cinit, nstep, _ = _unpack(name)
    cfinal, _ = diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(cfinal), cinit, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("name", [n for n in _NAMES if "__zero__" in n])
def test_zero_diffusivity_is_an_exact_noop(name):
    layerh, kz, cinit, nstep, _ = _unpack(name)
    assert not kz.any(), "fixture must have kz == 0"
    cfinal, rel = diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)
    np.testing.assert_array_equal(np.asarray(cfinal), cinit)
    assert float(rel) == 0.0


@pytest.mark.parametrize("name", _NAMES)
def test_mass_is_conserved_to_round_off(name):
    """The thickness-weighted column sum is invariant by construction: each
    ``h`` cancels against the ``1/h`` in its own coupling coefficient, so the
    weighted column sums of the matrix telescope to ``h`` exactly.
    """
    layerh, kz, cinit, nstep, _ = _unpack(name)
    cfinal, _ = diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)
    m0 = float(np.sum(cinit * layerh))
    m1 = float(np.sum(np.asarray(cfinal, np.float64) * layerh))
    if m0 == 0.0:
        assert m1 == 0.0
    else:
        assert abs(m1 - m0) / abs(m0) < 1e-12, f"{name}: {(m1 - m0) / m0:.3e}"


@pytest.mark.parametrize("name", _NAMES)
def test_no_new_extrema(name):
    """Backward-Euler diffusion with a non-negative diffusivity is a positive
    operator: it can only flatten a profile, never overshoot it.
    """
    layerh, kz, cinit, nstep, _ = _unpack(name)
    cfinal = np.asarray(
        diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)[0], np.float64
    )
    tol = 1e-12 * max(abs(cinit).max(), 1e-300)
    assert cfinal.max() <= cinit.max() + tol
    assert cfinal.min() >= cinit.min() - tol


def test_extreme_diffusivity_approaches_the_well_mixed_state():
    """Backward Euler must stay stable far beyond the explicit limit. With a
    huge ``kz`` the answer tends to the mass-weighted mean.
    """
    name = "n3__extreme__step"
    layerh, kz, cinit, nstep, _ = _unpack(name)
    cfinal = np.asarray(
        diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)[0], np.float64
    )
    mean = float(np.sum(cinit * layerh) / np.sum(layerh))
    spread_before = cinit.max() - cinit.min()
    spread_after = cfinal.max() - cfinal.min()
    assert spread_after < 0.5 * spread_before, "extreme kz barely mixed the column"
    assert np.all(np.isfinite(cfinal))
    assert abs(cfinal.mean() - cfinal.mean()) == 0.0  # no NaN
    assert cfinal.min() <= mean <= cfinal.max()


# -------------------------------------------------------------- the solver itself


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tri_solve_matches_a_dense_solve(seed):
    """An independent check of the Thomas implementation: build a random
    diagonally-dominant tridiagonal system and compare against a dense solve.
    REAM's ``TRI_SOLVER`` does no pivoting, so dominance is required -- which
    the diffusion matrix always has.
    """
    rng = np.random.default_rng(seed)
    n = 24
    above = rng.uniform(-1.0, -0.1, n - 1)
    below = rng.uniform(-1.0, -0.1, n - 1)
    diag = np.empty(n)
    diag[0] = 1.0 - above[0]
    diag[-1] = 1.0 - below[-1]
    diag[1:-1] = 1.0 - above[1:] - below[:-1]
    rhs = rng.uniform(-2.0, 2.0, n)

    dense = np.diag(diag) + np.diag(above, 1) + np.diag(below, -1)
    want = np.linalg.solve(dense, rhs)
    got = np.asarray(tri_solve(above, below, diag, rhs), np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)


def test_tri_solve_rejects_bad_shapes():
    with pytest.raises(ValueError, match="length n-1"):
        tri_solve(np.zeros(3), np.zeros(4), np.zeros(5), np.zeros(5))


# ------------------------------------------------------------------- batching


def test_batching_is_independent():
    """A stack of columns must reproduce each column solved alone, bit for
    bit: there is no cross-column reduction anywhere in the solve.
    """
    names = _NAMES[:6]
    singles = [_unpack(n) for n in names]
    nstep = singles[0][3]
    singles = [s for s in singles if s[3] == nstep]
    assert len(singles) >= 2

    ref = [diffuse_column(c, h, k, DT, nstep, dtype=jnp.float64)[0] for h, k, c, _, _ in singles]

    def stack(i):
        return np.stack([s[i] for s in singles], axis=-1)

    batched, _ = diffuse_column(stack(2), stack(0), stack(1), DT, nstep, dtype=jnp.float64)
    for j, one in enumerate(ref):
        np.testing.assert_array_equal(np.asarray(batched[:, j]), np.asarray(one))


# --------------------------------------------------------------- jit / gradients


def test_jit_matches_eager_and_reverse_mode_works():
    """No limiter and no tie comparisons here, so unlike the advection driver
    this is reproducible to round-off and smoothly differentiable.
    """
    layerh, kz, cinit, nstep, _ = _unpack("n3__pbl__random")
    f = jax.jit(lambda c: diffuse_column(c, layerh, kz, DT, nstep, dtype=jnp.float64)[0])
    np.testing.assert_allclose(
        np.asarray(f(cinit)),
        np.asarray(diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)[0]),
        rtol=1e-14,
        atol=0.0,
    )

    def objective(c):
        out, _ = diffuse_column(c, layerh, kz, DT, nstep, dtype=jnp.float64)
        return jnp.sum(out**2)

    g = np.asarray(jax.grad(objective)(jnp.asarray(cinit)))
    assert np.all(np.isfinite(g)) and np.any(g != 0.0)

    # the operator is linear in the concentration, so the gradient of a linear
    # functional must be exactly the transpose applied to the weights
    w = jnp.asarray(np.linspace(0.5, 1.5, cinit.size))
    lin = jax.grad(
        lambda c: jnp.sum(w * diffuse_column(c, layerh, kz, DT, nstep, dtype=jnp.float64)[0])
    )
    g1 = np.asarray(lin(jnp.asarray(cinit)))
    g2 = np.asarray(lin(jnp.asarray(cinit * 3.0 + 1.0)))
    np.testing.assert_allclose(g1, g2, rtol=1e-12, atol=0.0)


# ----------------------------------------------------------- the column driver


def _grid_met(nx, ny, nz, seed=0):
    rng = np.random.default_rng(seed)
    dzq = np.geomspace(1500.0, 40.0, nz)[None, None, :] * np.ones((nx, ny, 1))
    xzb = np.zeros((nx, ny, nz))
    xzb[:, :, -6:] = rng.uniform(10.0, 120.0, (nx, ny, 6))
    den = 2.5e25 * np.geomspace(0.2, 1.0, nz)[None, None, :] * np.ones((nx, ny, 1))
    return DiffusionMet(dzq=dzq, xzb=xzb, den=den)


FORMS = pytest.mark.parametrize("mixing_ratio", [True, False], ids=["mixing-ratio", "ream"])


@FORMS
def test_vertical_diffusion_is_the_column_solve_per_column(mixing_ratio):
    """``TDIFFU_ZYZ`` is a loop over every column, boundaries included, with a
    mixing-ratio/number-density round trip on each. Check it against a direct
    per-column call: REAM's ``TDIFFU_1D`` for ``absolute_molec=True`` (so that
    switch *is* REAM's scheme, tied to the C++ corpus through
    ``test_matches_reference``), the same solve with ``den`` for the default.
    """
    nx, ny, nz, nt = 5, 4, 12, 2
    met = _grid_met(nx, ny, nz)
    rng = np.random.default_rng(3)
    q = rng.uniform(0.1, 1.0, (nx, ny, nz, nt))

    tend, rel = vertical_diffusion(
        q, met, DT, tendency_dtype=jnp.float64, dtype=jnp.float64, absolute_molec=not mixing_ratio
    )
    tend = np.asarray(tend, np.float64)
    assert tend.shape == q.shape
    assert np.asarray(rel).shape == (nx, ny, nt)

    # Not bit-exact: the 4-D pipeline and a 1-D call have different shapes, so
    # XLA fuses them differently. Batching *within* one call is bit-exact and
    # is covered by test_batching_is_independent.
    scale = max(float(np.abs(tend).max()), 1e-300)
    for i in range(nx):
        for j in range(ny):
            for t in range(nt):
                cfinal, _ = diffuse_column(
                    q[i, j, :, t] * met.den[i, j],
                    met.dzq[i, j],
                    met.xzb[i, j],
                    DT,
                    dtype=jnp.float64,
                    den=met.den[i, j] if mixing_ratio else None,
                )
                mr1 = np.asarray(cfinal, np.float64) / met.den[i, j]
                want = (mr1 - q[i, j, :, t]) / DT
                np.testing.assert_allclose(tend[i, j, :, t], want, rtol=1e-11, atol=1e-11 * scale)


def test_tendency_defaults_to_float32_as_ream_declares_it():
    """REAM's ``QMTEN`` is ``fvec3``, so the tendency is rounded to single
    precision before ``MINT`` applies it. Reproduced by default; float64 is
    available and differs only by that rounding.
    """
    nx, ny, nz, nt = 3, 3, 10, 1
    met = _grid_met(nx, ny, nz)
    q = np.full((nx, ny, nz, nt), 0.5)
    q[:, :, -1, :] = 1.0

    t32, _ = vertical_diffusion(q, met, DT, dtype=jnp.float64)
    t64, _ = vertical_diffusion(q, met, DT, tendency_dtype=jnp.float64, dtype=jnp.float64)
    assert t32.dtype == jnp.float32
    assert t64.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(t32, np.float64), np.asarray(t64), rtol=1e-6, atol=0.0)


@FORMS
def test_vertical_diffusion_conserves_column_mass_in_mixing_ratio_terms(mixing_ratio):
    """The solve conserves ``sum(C*dzq)`` with ``C = q*den``, so applying the
    tendency over the same ``dt`` must leave ``sum(q*den*dzq)`` unchanged, in
    either form.
    """
    nx, ny, nz, nt = 4, 3, 14, 1
    met = _grid_met(nx, ny, nz, seed=5)
    rng = np.random.default_rng(9)
    q = rng.uniform(0.05, 2.0, (nx, ny, nz, nt))

    tend, rel = vertical_diffusion(
        q, met, DT, tendency_dtype=jnp.float64, dtype=jnp.float64, absolute_molec=not mixing_ratio
    )
    q_new = q + np.asarray(tend, np.float64) * DT

    w = (met.den * met.dzq)[..., None]
    m0 = (q * w).sum(axis=2)
    m1 = (q_new * w).sum(axis=2)
    np.testing.assert_allclose(m1, m0, rtol=1e-11, atol=0.0)
    assert np.abs(np.asarray(rel)).max() < 1e-11


def test_vertical_diffusion_rejects_mismatched_met():
    nx, ny, nz = 4, 3, 8
    met = _grid_met(nx, ny, nz)
    q = np.ones((nx, ny, nz, 1))
    with pytest.raises(ValueError, match="must be"):
        vertical_diffusion(q, met._replace(xzb=np.ones((nx, ny, nz + 1))), DT)
    with pytest.raises(ValueError, match="ntracer"):
        vertical_diffusion(np.ones((nx, ny, nz)), met, DT)


# ------------------------------------------------------- float32 working path


@pytest.mark.parametrize(
    "kz_profile", ["constant", "pbl", "pbl_noisy", "single_interface", "random"]
)
def test_float32_matches_float64_on_realistic_diffusivities(kz_profile):
    """``dtype=float32`` halves the traffic of a bandwidth-bound kernel for a
    2.6x speedup (the README's scheme summary). Confirm the cost in accuracy is round-off for
    realistic ``kz``.

    Measured across all five realistic profiles and all three ``nstep``
    values: worst relative error 1.3e-6, worst mass drift 7.4e-7. The
    ``extreme`` fixture (``kz = 5e4``, ~1000x a real PBL value) is excluded
    deliberately -- there float32 degrades to 5.5e-5 / 3.6e-5, which is the
    honest limit of the single-precision path and is recorded rather than
    hidden.
    """
    for nstep in (1, 3, 10):
        name = f"n{nstep}__{kz_profile}__random"
        layerh, kz, cinit, _, ref = _unpack(name)
        c32 = np.asarray(
            diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float32)[0],
            np.float64,
        )
        scale = max(float(np.abs(ref).max()), 1e-300)
        assert np.abs(c32 - ref).max() / scale < 5e-6, f"{name}: accuracy"
        m0 = float(np.sum(cinit * layerh))
        m1 = float(np.sum(c32 * layerh))
        assert abs(m1 - m0) / abs(m0) < 5e-6, f"{name}: mass drift"


@FORMS
def test_float32_tendency_path_runs_end_to_end(mixing_ratio):
    nx, ny, nz, nt = 4, 4, 12, 2
    met = _grid_met(nx, ny, nz)
    q = np.random.default_rng(2).uniform(0.1, 1.0, (nx, ny, nz, nt))
    kw = dict(tendency_dtype=jnp.float64, absolute_molec=not mixing_ratio)
    t64, _ = vertical_diffusion(q, met, DT, dtype=jnp.float64, **kw)
    t32, _ = vertical_diffusion(q, met, DT, dtype=jnp.float32, **kw)
    a, b = np.asarray(t64), np.asarray(t32)
    assert np.all(np.isfinite(b))
    np.testing.assert_allclose(b, a, rtol=0.0, atol=1e-5 * np.abs(a).max())


def test_solve_defaults_to_float32_while_the_state_keeps_its_dtype():
    """Pin the split-precision contract so it cannot drift back silently.

    The **solve** defaults to float32 (2.6x faster on this bandwidth-bound
    kernel); the **state** keeps whatever dtype the caller passed. That split
    is what makes the mass rescale exact -- see ``diffuse_column`` and
    the README's Precision section. REAM arranges it the same way: ``Q`` is ``dvec4`` while the
    advection kernels work in ``fvec1``.
    """
    layerh, kz, cinit, nstep, _ = _unpack("n3__pbl__random")

    # the output follows the STATE, i.e. the input
    assert diffuse_column(cinit, layerh, kz, DT, nstep)[0].dtype == jnp.float64
    assert diffuse_column(cinit.astype(np.float32), layerh, kz, DT, nstep)[0].dtype == jnp.float32

    # ...but the solve really did run in float32 by default: the result must
    # differ from an all-float64 solve by float32 round-off, not be identical
    default = np.asarray(diffuse_column(cinit, layerh, kz, DT, nstep)[0], np.float64)
    exact = np.asarray(
        diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)[0], np.float64
    )
    diff = np.abs(default - exact).max() / np.abs(exact).max()
    assert 1e-9 < diff < 1e-5, f"expected float32-level difference, got {diff:.2e}"

    met = _grid_met(3, 3, 10)
    q = np.full((3, 3, 10, 1), 0.5)
    # the tendency dtype is separate again: REAM's QMTEN is fvec3, so float32
    assert vertical_diffusion(q, met, DT)[0].dtype == jnp.float32
    assert vertical_diffusion(q, met, DT, tendency_dtype=jnp.float64)[0].dtype == jnp.float64


def test_mass_rescale_is_exact_with_a_float64_state():
    """The rescale is on by default for a float32 solve, and with a float64
    state it restores conservation to float64 precision.

    This is the fix for the systematic drift documented in
    ``diffuse_column``: a float32 matrix is not conservative, and since the
    matrix is identical every step the error repeats with the same sign and
    accumulates linearly. Rescaling in the state dtype removes it.
    """
    layerh, kz, cinit, nstep, _ = _unpack("n3__pbl__random")
    m0 = float(np.sum(cinit * layerh))

    on, _ = diffuse_column(cinit, layerh, kz, DT, nstep)  # rescale on by default
    off, _ = diffuse_column(cinit, layerh, kz, DT, nstep, conserve_mass=False)

    m_on = float(np.sum(np.asarray(on, np.float64) * layerh))
    m_off = float(np.sum(np.asarray(off, np.float64) * layerh))
    assert abs(m_on - m0) / m0 < 1e-14, f"rescaled mass drifted {(m_on - m0) / m0:.2e}"
    # and it was genuinely needed: without it the float32 solve loses mass
    assert abs(m_off - m0) / m0 > 1e-10, "expected the unrescaled solve to drift"

    # float64 leaves the rescale off, so it matches REAM exactly
    f64, _ = diffuse_column(cinit, layerh, kz, DT, nstep, dtype=jnp.float64)
    m_f64 = float(np.sum(np.asarray(f64, np.float64) * layerh))
    assert abs(m_f64 - m0) / m0 < 1e-12


# ------------------------------------------------- the mixing-ratio form (den=)


def _thinning_column(n=12, seed=0):
    """A column whose air density falls with height, with a mixed layer below.

    Index 0 is the top. ``kz`` is nonzero on the interfaces ``n-7 .. n-2``, the
    lowest six, so interface ``kf - 1`` is active for the ``keep_from`` tests'
    ``kf = n - 4``.
    """
    rng = np.random.default_rng(seed)
    layerh = np.geomspace(1500.0, 40.0, n)
    kz = np.zeros(n)
    kz[-7:-1] = rng.uniform(10.0, 120.0, 6)
    den = 2.5e25 * np.geomspace(0.2, 1.0, n)
    q = rng.uniform(0.2, 2.0, n)
    return layerh, kz, den, q


@pytest.mark.parametrize("dtype", [None, jnp.float64])
@pytest.mark.parametrize("keep_from", [0, 4])
def test_column_solve_is_reams_form_and_a_constant_density_reduces_to_it(dtype, keep_from):
    """Without ``den`` the column solve is REAM's ``TDIFFU_1D``, bit for bit.

    Not passing ``den`` and passing ``None`` are the same call. With a density
    that is the same in every layer the mixing-ratio flux *is* REAM's flux, and
    for a power of two every factor ``rho/den`` is exactly 1, so the two code
    paths must then agree to the last bit -- which pins the placement of every
    coefficient of the new path against the reference-tested one.
    """
    layerh, kz, _, q = _thinning_column()
    kw = dict(dtype=dtype, keep_from=keep_from)
    ream, rel = diffuse_column(q, layerh, kz, DT, **kw)
    same, rel_same = diffuse_column(q, layerh, kz, DT, den=None, **kw)
    np.testing.assert_array_equal(np.asarray(same), np.asarray(ream))
    np.testing.assert_array_equal(np.asarray(rel_same), np.asarray(rel))

    for const in (1.0, 2.0**84):
        flat, rel_flat = diffuse_column(q, layerh, kz, DT, den=np.full(q.shape, const), **kw)
        np.testing.assert_array_equal(np.asarray(flat), np.asarray(ream))
        np.testing.assert_array_equal(np.asarray(rel_flat), np.asarray(rel))


def test_vertical_diffusion_defaults_to_the_mixing_ratio_form():
    """The column driver's default is the mixing-ratio form (a deliberate
    deviation from REAM); ``absolute_molec=True`` selects REAM's, and on a
    column whose density varies the two differ visibly.
    """
    nx, ny, nz, nt = 4, 3, 12, 2
    met = _grid_met(nx, ny, nz)
    q = np.random.default_rng(4).uniform(0.1, 1.0, (nx, ny, nz, nt))
    for kw in ({}, {"keep_from": 3}, {"dtype": jnp.float64, "tendency_dtype": jnp.float64}):
        a, ra = vertical_diffusion(q, met, DT, **kw)
        b, rb = vertical_diffusion(q, met, DT, absolute_molec=False, **kw)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
        n, _ = vertical_diffusion(q, met, DT, absolute_molec=None, **kw)  # None is False
        np.testing.assert_array_equal(np.asarray(a), np.asarray(n))
        c, _ = vertical_diffusion(q, met, DT, absolute_molec=True, **kw)
        assert np.abs(np.asarray(c) - np.asarray(a)).max() > 1e-3 * np.abs(np.asarray(a)).max()


def test_uniform_mixing_ratio_moves_in_reams_form_and_not_in_the_mixing_ratio_form():
    """REAM diffuses the number density, whose steady state is a uniform ``C``:
    where the air thins with height a uniform mixing ratio is pulled apart, the
    surface losing tracer to the thinner air above. With ``den`` given the flux
    follows the mixing ratio and ``C = q0*den`` solves every row exactly.
    """
    layerh, kz, den, _ = _thinning_column()
    c0 = 3.0e-7 * den

    ream = np.asarray(diffuse_column(c0, layerh, kz, DT, dtype=jnp.float64)[0]) / den
    assert ream[-1] < 3.0e-7 * (1 - 1e-3), "REAM's form should lower the surface mixing ratio"
    assert np.abs(ream / 3.0e-7 - 1).max() > 1e-3
    np.testing.assert_array_equal(
        ream[:5], 3.0e-7 * den[:5] / den[:5]
    )  # above the mixed layer: untouched

    new, rel = diffuse_column(c0, layerh, kz, DT, dtype=jnp.float64, den=den)
    np.testing.assert_allclose(np.asarray(new) / den, 3.0e-7, rtol=1e-12, atol=0.0)
    assert abs(float(rel)) < 1e-12

    # the default float32 solve keeps it to float32 round-off
    new32, _ = diffuse_column(c0, layerh, kz, DT, den=den)
    np.testing.assert_allclose(np.asarray(new32) / den, 3.0e-7, rtol=1e-5, atol=0.0)

    # and the same through the column driver
    nx, ny, nz = 4, 3, 12
    met = _grid_met(nx, ny, nz, seed=7)
    q = np.full((nx, ny, nz, 1), 3.0e-7)
    kw = dict(tendency_dtype=jnp.float64, dtype=jnp.float64)
    t_ream = np.asarray(vertical_diffusion(q, met, DT, absolute_molec=True, **kw)[0]) * DT
    t_new = np.asarray(vertical_diffusion(q, met, DT, **kw)[0]) * DT  # the default
    assert np.abs(t_ream).max() > 1e-3 * 3.0e-7
    assert np.all(t_ream[:, :, -1] < 0)
    assert np.abs(t_new).max() < 1e-12 * 3.0e-7


@pytest.mark.parametrize("dtype", [None, jnp.float64])
def test_mixing_ratio_form_conserves_mass(dtype):
    """Each interface's flux leaves one layer and enters the other, so
    ``sum(C*h) = sum(q*den*dzq)`` is conserved exactly as in REAM's form: by
    the matrix in float64, and by the rescale with the default float32 solve.
    """
    layerh, kz, den, q = _thinning_column(seed=1)
    c0 = q * den
    cfinal, rel = diffuse_column(c0, layerh, kz, DT, dtype=dtype, den=den)
    cfinal = np.asarray(cfinal, np.float64)
    assert np.abs(cfinal - c0).max() > 1e-3 * c0.max(), "the column should have mixed"
    m0, m1 = float(np.sum(c0 * layerh)), float(np.sum(cfinal * layerh))
    assert abs(m1 - m0) / m0 < 1e-13
    # the diagnostic is the solve's own error, before any rescale
    assert abs(float(rel)) < (1e-12 if dtype is not None else 1e-5)

    nx, ny, nz, nt = 4, 3, 14, 2
    met = _grid_met(nx, ny, nz, seed=5)
    qg = np.random.default_rng(9).uniform(0.05, 2.0, (nx, ny, nz, nt))
    tend, _ = vertical_diffusion(
        qg, met, DT, tendency_dtype=jnp.float64, dtype=dtype, absolute_molec=False
    )
    w = (met.den * met.dzq)[..., None]
    q_new = qg + np.asarray(tend, np.float64) * DT
    np.testing.assert_allclose((q_new * w).sum(axis=2), (qg * w).sum(axis=2), rtol=1e-11, atol=0.0)


@pytest.mark.parametrize("dtype", [None, jnp.float64])
def test_mixing_ratio_form_relaxes_to_a_uniform_mixing_ratio(dtype):
    """Mixed for long enough, the column ends at the mass-weighted mean mixing
    ratio everywhere; REAM's form ends at a uniform number density instead,
    i.e. a mixing ratio that grows with height as the air thins.
    """
    layerh, _, den, q = _thinning_column(seed=2)
    kz = np.full(q.shape, 300.0)
    mean = float(np.sum(q * den * layerh) / np.sum(den * layerh))

    def run(den_arg):
        step = jax.jit(lambda c: diffuse_column(c, layerh, kz, 3000.0, dtype=dtype, den=den_arg)[0])
        c = jnp.asarray(q * den)
        for _ in range(150):
            c = step(c)
        return np.asarray(c, np.float64) / den

    np.testing.assert_allclose(run(den), mean, rtol=1e-9 if dtype is not None else 1e-3, atol=0.0)

    ream = run(None)
    assert ream[0] / ream[-1] > 4.0, "REAM's form should end with q proportional to 1/den"
    np.testing.assert_allclose(
        ream * den, (ream * den).mean(), rtol=1e-9 if dtype is not None else 1e-3
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_mixing_ratio_form_makes_no_new_extrema(seed):
    """In terms of ``q`` every row is ``q[k] + b_up*(q[k] - q[k-1]) +
    b_dn*(q[k] - q[k+1]) = q_old[k]`` with non-negative ``b``: the new mixing
    ratio is a weighted mean of old ones and cannot leave their range. (The
    number density ``C`` may: it follows ``den``.)
    """
    layerh, kz, den, q = _thinning_column(seed=seed)
    for nstep in (1, 3, 10):
        for dtype, tol in ((jnp.float64, 1e-12), (None, 1e-5)):
            cfinal, _ = diffuse_column(q * den, layerh, kz, DT, nstep, dtype=dtype, den=den)
            q_new = np.asarray(cfinal, np.float64) / den
            assert q_new.max() <= q.max() * (1 + tol)
            assert q_new.min() >= q.min() * (1 - tol)


def test_mixing_ratio_form_with_held_top_layers():
    """``keep_from > 0``: the rescale target is the kept layers' mass plus the
    exchange across the interface above them, and that exchange must be the
    mixing-ratio flux, ``dt*kz*rho*(q[kf-1] - q[kf])/delh``.
    """
    layerh, kz, den, q = _thinning_column(seed=3)
    n = q.size
    kf = n - 4
    assert kz[kf - 1] > 0, "the interface above the kept layers must be active"

    # a uniform mixing ratio does not move, and there is no exchange to account for
    c0 = 2.0e-7 * den
    for dtype, tol in ((jnp.float64, 1e-12), (None, 1e-5)):
        cfinal, rel = diffuse_column(c0, layerh, kz, DT, dtype=dtype, den=den, keep_from=kf)
        np.testing.assert_allclose(np.asarray(cfinal) / den, 2.0e-7, rtol=tol, atol=0.0)
        assert abs(float(rel)) < tol

    # non-uniform, one sub-cycle: the kept layers change by exactly the flux
    # across interface kf-1, evaluated from the new solution (backward Euler)
    c0 = q * den
    c1, rel = diffuse_column(c0, layerh, kz, DT, 1, dtype=jnp.float64, den=den, keep_from=kf)
    c1 = np.asarray(c1, np.float64)
    q1 = c1 / den
    rho = (den[kf - 1] + den[kf]) / 2.0
    delh = (layerh[kf - 1] + layerh[kf]) / 2.0
    exchange = DT * kz[kf - 1] * rho * (q1[kf - 1] - q1[kf]) / delh
    m0 = float(np.sum(c0[kf:] * layerh[kf:]))
    m1 = float(np.sum(c1[kf:] * layerh[kf:]))
    assert abs(exchange) > 1e-4 * m0, "the fixture should exchange a visible amount"
    np.testing.assert_allclose(m1 - m0, exchange, rtol=1e-9, atol=0.0)
    assert abs(float(rel)) < 1e-12
    # what the kept layers gained the held ones lost
    np.testing.assert_allclose(np.sum(c1 * layerh), np.sum(c0 * layerh), rtol=1e-13, atol=0.0)

    # three sub-cycles: the accumulated exchange still closes the kept layers'
    # budget, in float64 without a rescale and in float32 with one
    c64, rel64 = diffuse_column(c0, layerh, kz, DT, dtype=jnp.float64, den=den, keep_from=kf)
    assert abs(float(rel64)) < 1e-12
    c32, rel32 = diffuse_column(c0, layerh, kz, DT, den=den, keep_from=kf)
    assert 0 < abs(float(rel32)) < 1e-5
    c64, c32 = np.asarray(c64, np.float64), np.asarray(c32, np.float64)
    m64 = float(np.sum(c64[kf:] * layerh[kf:]))
    m32 = float(np.sum(c32[kf:] * layerh[kf:]))
    assert abs(m64 - m0) > 1e-4 * m0
    np.testing.assert_allclose(m32 - m0, m64 - m0, rtol=1e-4, atol=0.0)
    np.testing.assert_allclose(c32, c64, rtol=1e-5, atol=0.0)
    # with a wrong exchange (REAM's, on the number density) the budget would not close
    ream_exchange = DT * kz[kf - 1] * (c1[kf - 1] - c1[kf]) / delh
    assert abs(ream_exchange - exchange) > 1e-2 * abs(exchange)


def test_mixing_ratio_form_is_differentiable():
    layerh, kz, den, q = _thinning_column(seed=4)
    w = jnp.asarray(np.linspace(0.5, 1.5, q.size))
    lin = jax.grad(
        lambda c: jnp.sum(w * diffuse_column(c, layerh, kz, DT, dtype=jnp.float64, den=den)[0])
    )
    g1 = np.asarray(lin(jnp.asarray(q * den)))
    g2 = np.asarray(lin(jnp.asarray(q * den * 3.0 + 1.0)))
    assert np.all(np.isfinite(g1)) and np.any(g1 != 0.0)
    np.testing.assert_allclose(g1, g2, rtol=1e-12, atol=0.0)  # linear in C
