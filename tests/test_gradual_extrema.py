"""The gradual near-extremum rule (``extremum_width``): what the weights are, that it is
Walcek's scheme away from ties, that it keeps the scheme's guarantees, and that it removes the
steady-state jitter the yes/no flag leaves.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_plume as tp

import mint
from mint.advection.face_value import extremum_flags, extremum_weights, face_value

W = mint.GRADUAL_WIDTH


def weights(*cells, width=W, dtype=jnp.float64):
    q = jnp.asarray(cells, dtype)
    return np.asarray(extremum_weights(q, 1, len(cells) - 2, width))[1:-1]


# ------------------------------------------------------------------ the weights


def test_weight_values():
    assert weights(0.0, 1.0, 0.0)[0] == 1.0  # a peak
    assert weights(1.0, 0.0, 1.0)[0] == 1.0  # a dip
    assert weights(0.0, 1.0, 2.0)[0] == 0.0  # a straight slope
    assert weights(0.0, 1.0, 1.0)[0] == pytest.approx(0.5, abs=1e-4)  # one side flat
    assert weights(3.0, 3.0, 3.0)[0] == pytest.approx(0.5)  # a flat stretch
    assert weights(0.0, 0.0, 0.0)[0] == pytest.approx(0.5)  # an empty one
    # linear in between: smaller slope 10% of the larger, same sign and opposite sign
    assert weights(0.0, 1.0, 1.1)[0] == pytest.approx(0.5 - 0.1 / (2 * W), abs=1e-4)
    assert weights(0.0, 1.0, 0.9)[0] == pytest.approx(0.5 + 0.1 / (2 * W), abs=1e-4)


def test_weights_do_not_depend_on_the_scale():
    base = np.array([0.3, 1.0, 1.07, 0.9, 0.2, 0.25])
    ref = weights(*base)
    for scale in (1e-25, 1e-9, 1e6):
        np.testing.assert_allclose(weights(*(base * scale)), ref, rtol=1e-12)
        np.testing.assert_allclose(weights(*(base * scale), dtype=jnp.float32), ref, atol=2e-5)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_round_off_on_a_flat_background_does_not_move_a_weight(dtype):
    """The cells upwind of a plume hold the same value to the last bit or two. Walcek's flag
    there follows the round-off; the weight must not.
    """
    eps = float(jnp.finfo(dtype).eps)
    for level in (1e-25, 1.0):
        up = weights(level * (1 + 4 * eps), level, level * 1e6 if level < 1 else 2.0, dtype=dtype)
        down = weights(level, level * (1 + 4 * eps), level * 1e6 if level < 1 else 2.0, dtype=dtype)
        assert abs(up[0] - down[0]) < 1e-3
        assert abs(up[0] - 0.5) < 1e-3
    flags = [
        bool(extremum_flags(jnp.asarray(c, dtype), 1, 1)[1])
        for c in ((1 + 4 * eps, 1.0, 2.0), (1.0, 1 + 4 * eps, 2.0))
    ]
    assert flags == [True, False]  # the yes/no rule does flip


def test_the_weight_is_continuous_across_a_tie():
    """A maximum moving from one cell to the next: the weights of both change by little."""
    ws = np.array([weights(0.2, 1.0 + d, 1.0 - d, 0.3) for d in np.linspace(-1e-3, 1e-3, 21)])
    assert np.abs(np.diff(ws, axis=0)).max() < 1e-3
    flags = [
        np.asarray(extremum_flags(jnp.asarray([0.2, 1.0 + d, 1.0 - d, 0.3]), 1, 2))[1:3].tolist()
        for d in (-1e-9, 1e-9)
    ]
    assert flags == [[False, True], [True, False]]


def test_weights_of_zero_and_one_give_walceks_coefficients():
    rng = np.random.default_rng(0)
    q_c, q_up, q_dn, x1 = (jnp.asarray(rng.uniform(0.1, 1.0, 200)) for _ in range(4))
    for up in (False, True):
        for dn in (False, True):
            a = face_value(q_c, q_up, q_dn, x1, jnp.full(200, up), jnp.full(200, dn))
            b = face_value(q_c, q_up, q_dn, x1, jnp.full(200, float(up)), jnp.full(200, float(dn)))
            np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-14)


def test_gradient_of_the_weights_is_finite_near_the_floor():
    """Float32 sweeps on mixing ratios at the 1e-25 floor: 1/slope**2 overflows there, the
    weights and their derivative must not.
    """
    q = jnp.asarray([1e-25, 1e-25, 1.0000001e-25, 3e-20, 1e-12, 0.0, 0.0, 0.0], jnp.float32)
    w, jac = extremum_weights(q, 1, 6), jax.jacfwd(lambda x: extremum_weights(x, 1, 6))(q)
    assert np.all(np.isfinite(np.asarray(w))) and np.all(np.isfinite(np.asarray(jac)))


# ------------------------------------------------------------ the scheme with it


def _fields(seed=0, nt=2):
    rng = np.random.default_rng(seed)
    grid = mint.Grid(14, 12, 9, dx=4000.0)
    nx, ny, nz = grid.shape
    adv = mint.AdvectionMet(
        ub=rng.uniform(-6, 6, (nx + 1, ny, nz)),
        vb=rng.uniform(-6, 6, (nx, ny + 1, nz)),
        wb=np.zeros((nx, ny, nz)),
        dp=np.full((nx, ny, nz), 100.0),
        psb=np.full((nx, ny), 900.0),
        xmsf=np.ones((nx, ny)),
    )
    adv = mint.adjust_winds(jax.tree.map(jnp.asarray, adv), grid, jnp.zeros((nx, ny, nz)))
    dif = mint.DiffusionMet(
        dzq=np.full((nx, ny, nz), 200.0),
        xzb=rng.uniform(0.5, 20.0, (nx, ny, nz)),
        den=np.broadcast_to(2.5e25 * np.linspace(0.4, 1.0, nz), (nx, ny, nz)).copy(),
    )
    met = mint.TransportMet(advection=adv, diffusion=jax.tree.map(jnp.asarray, dif))
    q = jnp.asarray(rng.uniform(0.2, 1.0, (nx, ny, nz, nt)))
    return grid, met, q


@pytest.fixture
def default_is_walcek(request):
    """These compare the option with the default, which ``--extremum-width`` replaces."""
    if request.config.getoption("--extremum-width") is not None:
        pytest.skip("the default rule is overridden by --extremum-width")


@pytest.mark.usefixtures("default_is_walcek")
def test_a_vanishing_width_is_walceks_scheme_where_nothing_is_tied():
    """Random fields have no ties, so every weight is 0 or 1 at a tiny width, in all three sweeps."""
    grid, met, q = _fields()
    a, _ = mint.mint(q, met, grid, 120.0, topk=2, dtype=jnp.float64)
    b, _ = mint.mint(q, met, grid, 120.0, topk=2, dtype=jnp.float64, extremum_width=1e-9)
    np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-11)
    c, _ = mint.mint(q, met, grid, 120.0, topk=2, dtype=jnp.float64, extremum_width=W)
    assert float(jnp.abs(c - a).max()) > 1e-5  # and at the real width it is a different scheme


@pytest.mark.usefixtures("default_is_walcek")
def test_all_three_sweeps_use_it():
    grid, met, q = _fields(1)
    a = mint.advect3d(q, met.advection, grid, 120.0, topk=2)[0]
    b = mint.advect3d(q, met.advection, grid, 120.0, topk=2, extremum_width=W)[0]
    c = mint.advect3d(q, met.advection, grid, 120.0, topk=2, extremum_width=W, ifhadv=False)[0]
    d = mint.advect3d(q, met.advection, grid, 120.0, topk=2, ifhadv=False)[0]
    assert float(jnp.abs(b - a).max()) > 1e-6
    assert float(jnp.abs(c - d).max()) > 1e-6  # the vertical sweep alone differs too


@pytest.mark.parametrize("dtype", [None, jnp.float64], ids=["float32-sweeps", "float64-sweeps"])
def test_a_uniform_field_stays_uniform(dtype):
    """As well as with Walcek's flag: to the sweeps' round-off."""
    grid, met, q = _fields(2)
    dev = {}
    for width in (None, W):
        u = jnp.full(q.shape, 0.7)
        for _ in range(5):
            u, _ = mint.mint(u, met, grid, 120.0, topk=2, dtype=dtype, extremum_width=width)
        dev[width] = float(jnp.abs(u / 0.7 - 1).max())
    assert dev[W] < (1e-5 if dtype is None else 1e-12)
    assert dev[W] < 3 * dev[None] + 1e-15


def test_no_new_extrema_and_no_negatives():
    """The bounds come from the bracket and the clamp, which the rule does not touch."""
    grid, met, q = _fields(3)
    lo, hi = float(q.min()), float(q.max())
    for _ in range(8):
        q, d = mint.mint(q, met, grid, 120.0, topk=2, idifu=False, extremum_width=W)
        assert int(d.n_negative_advection.sum()) == 0
    assert float(q.min()) >= lo * (1 - 1e-5) and float(q.max()) <= hi * (1 + 1e-5)


def test_the_step_is_differentiable_with_an_empty_background():
    grid, met, _, _ = tp.build()
    src = jnp.asarray(tp.SRC_K)
    nt = len(tp.SRC_K)

    def total_after(rate):
        q = jnp.zeros((tp.NX, tp.NY, tp.NZ, nt), jnp.float64)
        for _ in range(10):
            q, _ = mint.mint(q, met, grid, tp.DT, topk=tp.TOPK, extremum_width=W)
            q = q.at[tp.SRC_I, tp.SRC_J, src, jnp.arange(nt)].add(rate)
        return jnp.sum(q**2)

    g = float(jax.grad(total_after)(jnp.asarray(tp.RATE, jnp.float64)))
    assert np.isfinite(g) and g > 0


# -------------------------------------------------------------------- the jitter


@pytest.mark.parametrize("mixing_ratio", [False, True], ids=["ream", "mixing-ratio"])
@pytest.mark.parametrize("nsub", [1, 2, 4])
def test_a_steady_wind_and_source_give_a_steady_plume(mixing_ratio, nsub):
    """The fixture of ``test_plume.py``, where Walcek's flag leaves 1e-3 of the peak per step
    in half of these six cases (and which half depends on the form of the diffusion). With the
    gradual rule every one of them settles, to the float32 sweeps' round-off. Cells near the
    outflow end are left out: they are still filling in after three transits.
    """
    grid, met, _, _ = tp.build(u=5.0, kz_max=20.0)
    nt = len(tp.SRC_K)
    src = jnp.asarray(tp.SRC_K)

    @jax.jit
    def step(q):
        for _ in range(nsub):
            q, _ = mint.mint(
                q,
                met,
                grid,
                tp.DT / nsub,
                topk=tp.TOPK,
                diffuse_absolute_molec=not mixing_ratio,
                extremum_width=W,
            )
            q = q.at[tp.SRC_I, tp.SRC_J, src, jnp.arange(nt)].add(
                jnp.asarray(tp.RATE / nsub, q.dtype)
            )
        return q

    q = jnp.zeros((tp.NX, tp.NY, tp.NZ, nt), jnp.float64)
    for _ in range(int(3 * tp.transit_steps(5.0))):
        q = step(q)
    worst = 0.0
    for _ in range(20):
        prev, q = q, step(q)
        worst = max(worst, float(jnp.abs(q - prev)[:30].max() / jnp.abs(q).max()))
    assert worst < 5e-6, f"per-step change {worst:.1e} of the peak"
