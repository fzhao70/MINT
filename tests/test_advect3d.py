"""Idealized properties of the 3-D driver.

These tests do not compare against REAM; they assert the properties the scheme
is supposed to have, which is what catches a driver-level mistake (a wrong
index range, a sweep reading the pre-sweep ``q``, ``ALPHA`` applied to the
wrong cells) that a reference comparison on random data can mask.
``test_advect3d_oracle.py`` does the reference comparison.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mint
from mint import AdvectionMet, Grid, advect3d, check_grid

DX = 36000.0
DT = 300.0
DP0 = 20.0
PSB0 = 1000.0


def uniform_met(nx, ny, nz, *, u=0.0, v=0.0, w=0.0, dtype=np.float32):
    """Constant winds, constant layer thickness, unit map-scale factor.

    With any of these winds constant, the upwind pressure pre-update leaves
    ``DP`` unchanged, so ``PS0 == PS1`` on every sweep -- the only setting in
    which exact conservation is a meaningful thing to ask for (the README's scheme summary).
    """

    def f(*s, val):
        return np.full(s, val, dtype)

    return AdvectionMet(
        ub=f(nx + 1, ny, nz, val=u),
        vb=f(nx, ny + 1, nz, val=v),
        wb=f(nx, ny, nz, val=w),
        dp=f(nx, ny, nz, val=DP0),
        psb=f(nx, ny, val=PSB0),
        xmsf=f(nx, ny, val=1.0),
    )


def cone(nx, ny, nz, nt, *, centre=None, dtype=np.float32):
    """A smooth cosine-squared blob well inside the domain."""
    centre = centre or (nx // 2, ny // 2, nz // 2)
    g = np.meshgrid(*[np.arange(s) for s in (nx, ny, nz)], indexing="ij")
    r = np.sqrt(sum(((a - c) / 3.0) ** 2 for a, c in zip(g, centre)))
    blob = np.where(r < 1.0, np.cos(0.5 * np.pi * r) ** 2, 0.0)
    return np.repeat(blob[..., None], nt, axis=3).astype(dtype)


def interior_mass(q, ps, grid, t=0, mw=1.0):
    """Mass of tracer ``t`` over the block the sweeps conserve, in float64.

    With ``topk == 1`` the horizontal sweeps' active layers and the vertical
    sweep's coincide, which is what makes the telescoping identity in
    :func:`test_mass_budget_identity` exact. Per-tracer, because the reported
    ``tf`` diagnostics are per-tracer.
    """
    nx, ny, nz = grid.shape
    sl = (slice(1, nx - 1), slice(1, ny - 1), slice(1, nz))
    # xmsf == 1 in these fixtures, so the 1/xmsf**2 weight drops out
    return float(
        np.sum(
            np.asarray(ps, np.float64)[sl]
            * np.asarray(q, np.float64)[sl + (t,)]
            * mint.grid.p2m(grid.dx)
            * mw
        )
    )


# ---------------------------------------------------------------- exactness


def test_zero_wind_is_an_exact_noop():
    """No wind, constant thickness: every sweep must be the identity, and
    ``ALPHA`` must come out exactly 1 in all three directions.
    """
    nx, ny, nz, nt = 9, 8, 7, 2
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz)
    q = cone(nx, ny, nz, nt) + 0.5
    q_new, diag = advect3d(q, met, grid, DT, topk=topk)
    np.testing.assert_array_equal(np.asarray(q_new), q)
    np.testing.assert_array_equal(np.asarray(diag.alpha_max), np.ones((3, nt)))
    for f in (diag.xflux, diag.yflux, diag.zflux):
        np.testing.assert_array_equal(np.asarray(f), np.zeros_like(np.asarray(f)))


def test_constant_field_is_preserved_under_uniform_flow():
    """A spatially constant tracer is an exact steady state of advection."""
    nx, ny, nz, nt = 9, 8, 7, 1
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=10.0, v=-6.0)
    q = np.full((nx, ny, nz, nt), 2.5, np.float32)
    q_new, _ = advect3d(q, met, grid, DT, topk=topk)
    np.testing.assert_allclose(np.asarray(q_new), q, rtol=1e-6, atol=1e-6)


# ------------------------------------------------------------- conservation


def test_mass_budget_identity():
    """``ALPHA``'s defining property, composed over the three sweeps.

    Each sweep forces every line's new mass to equal its old mass plus the net
    flux through that line's two ends. Summing the x relation over the active
    y and layer ranges, then the y relation, then the z relation, telescopes to

        mass(tpsz, q_final) == mass(dp, q_initial) + tf_x + tf_y + tf_z

    with ``tf`` the reported per-direction boundary totals. This holds only
    because ``topk == 1`` makes the horizontal and vertical layer ranges
    coincide; see :func:`interior_mass`.
    """
    nx, ny, nz, nt = 11, 10, 9, 2
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=9.0, v=-5.0, w=1.0e-5)
    q = cone(nx, ny, nz, nt) + 0.2

    q_new, diag = advect3d(q, met, grid, DT, topk=topk)

    for t in range(nt):
        m0 = interior_mass(q, met.dp, grid, t)
        m1 = interior_mass(q_new, diag.tpsz, grid, t)
        tf = float(np.asarray(diag.tf, np.float64)[:, t].sum())
        np.testing.assert_allclose(m1, m0 + tf, rtol=1e-6, err_msg=f"tracer {t}")


def test_mass_budget_holds_over_many_steps():
    """The same identity, accumulated over ten steps.

    A uniform wind leaves ``DP`` unchanged, so the mass weight stays ``dp``
    throughout and the budget telescopes across steps: the final mass must
    equal the initial mass plus every step's reported boundary flux. Note that
    "closing" the domain by zeroing a boundary face is *not* a way to test
    this -- that creates a real pressure divergence at the adjacent column,
    which is exactly what the pressure pre-update is for.
    """
    nx, ny, nz, nt = 13, 12, 8, 1
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=10.0)  # Courant 0.083
    q = cone(nx, ny, nz, nt) + 0.1

    m0 = interior_mass(q, met.dp, grid)
    total_tf = 0.0
    for _ in range(10):
        q, diag = advect3d(q, met, grid, DT, topk=topk)
        total_tf += float(np.asarray(diag.tf, np.float64)[:, 0].sum())
        # a uniform wind is non-divergent, so the pressure never moves
        np.testing.assert_allclose(np.asarray(diag.tpsz)[1:-1, 1:-1], DP0, rtol=1e-6)
    m1 = interior_mass(q, met.dp, grid)
    np.testing.assert_allclose(m1, m0 + total_tf, rtol=1e-5)


# ------------------------------------------------------------- monotonicity


def test_no_new_extrema_beyond_the_alpha_rescale():
    """The limiter bounds each cell by its own and its upwind neighbours'
    values, so the only way the global range can grow is the ``ALPHA``
    rescale. Assert exactly that, rather than plain boundedness, because
    ``ALPHA`` genuinely can and does push values outside the original range
    (the README's scheme summary).
    """
    nx, ny, nz, nt = 11, 10, 9, 1
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=12.0, v=8.0)
    q = cone(nx, ny, nz, nt)

    q_new, diag = advect3d(q, met, grid, DT, topk=topk)
    a = float(np.asarray(diag.alpha_max).max())
    assert np.asarray(q_new).max() <= q.max() * max(a, 1.0) + 1e-6
    assert np.asarray(q_new).min() >= -1e-12, "advection produced negatives"


# --------------------------------------------------------- structure / ranges


def test_tracers_are_independent():
    """Several tracers in one call must equal the same tracers run alone.
    The met fields are shared, so this checks the tracer axis is genuinely a
    batch axis and nothing leaks across it.
    """
    nx, ny, nz = 9, 8, 7
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=11.0, v=-7.0, w=2e-5)
    rng = np.random.default_rng(7)
    q = rng.random((nx, ny, nz, 3)).astype(np.float32) + 0.1
    mw = np.array([1.0, 46.0 / 28.9, 48.0 / 28.9], np.float32)

    together, _ = advect3d(q, met, grid, DT, topk=topk, mw_ratio=mw)
    for t in range(3):
        alone, _ = advect3d(q[..., t : t + 1], met, grid, DT, topk=topk, mw_ratio=mw[t : t + 1])
        # Not bit-exact: the ALPHA mass sums are reductions whose shape depends
        # on the number of tracers, so XLA may order them differently, and a
        # 1-ulp change in ALPHA moves every cell on that line by 1 ulp.
        # Not bit-exact, and the tolerance is a few float32 ulp rather than
        # one: the ALPHA mass sums are reductions whose shape depends on the
        # tracer count, so XLA may order them differently; a 1-ulp change in
        # ALPHA moves the whole line, and three sweeps compound it. Real
        # cross-tracer leakage would be O(1), so this still bites.
        np.testing.assert_allclose(
            np.asarray(together)[..., t],
            np.asarray(alone)[..., 0],
            rtol=2e-6,
            atol=0.0,
            err_msg=f"tracer {t}",
        )


def test_mw_ratio_cancels_in_alpha_but_scales_the_fluxes():
    """``FMWL`` appears in ``CMS0``, ``CMS1`` and the boundary fluxes, so it
    cancels out of ``ALPHA`` and cannot affect ``q`` -- but it does scale the
    reported fluxes linearly (the README's Deviations section).
    """
    nx, ny, nz = 9, 8, 7
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=11.0, v=-7.0)
    q = cone(nx, ny, nz, 1) + 0.3

    q1, d1 = advect3d(q, met, grid, DT, topk=topk, mw_ratio=np.array([1.0], np.float32))
    q2, d2 = advect3d(q, met, grid, DT, topk=topk, mw_ratio=np.array([4.0], np.float32))
    np.testing.assert_allclose(np.asarray(q1), np.asarray(q2), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(d2.xflux), 4.0 * np.asarray(d1.xflux), rtol=1e-6, atol=1e-3
    )


def test_ifhadv_false_leaves_only_vertical_transport():
    """C ``IFHADV`` gates the two horizontal updates but not the vertical one
    (``advection.cpp:602,652,727``).
    """
    nx, ny, nz = 9, 8, 7
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=11.0, v=-7.0)  # no vertical wind
    q = cone(nx, ny, nz, 1) + 0.3

    q_off, _ = advect3d(q, met, grid, DT, topk=topk, ifhadv=False)
    # with w == 0 the vertical sweep is the identity, so nothing should move
    np.testing.assert_allclose(np.asarray(q_off), q, rtol=1e-6, atol=1e-7)

    q_on, _ = advect3d(q, met, grid, DT, topk=topk, ifhadv=True)
    assert not np.allclose(np.asarray(q_on), q), "horizontal advection did nothing"


def test_topk_holds_the_upper_layers_out_of_horizontal_transport():
    """When ``topk > 1``, layers ``1..topk-1`` get vertical advection but no
    horizontal advection -- REAM's own asymmetry, since the horizontal sweeps
    run ``K = TOPK+1..KX`` while the vertical runs ``K = 2..KX``.
    """
    nx, ny, nz = 9, 8, 8
    topk = 3
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=12.0, v=-8.0)  # horizontal only
    q = cone(nx, ny, nz, 1, centre=(nx // 2, ny // 2, 2)) + 0.3

    q_new, _ = advect3d(q, met, grid, DT, topk=topk)
    qn = np.asarray(q_new)
    # layers above topk are untouched (no vertical wind to move them either),
    # up to the float32 sweep's round-off on the float64 state
    np.testing.assert_allclose(qn[:, :, :topk], q[:, :, :topk], rtol=1e-7, atol=0)
    # the first horizontally-advected layer did change
    assert not np.allclose(qn[1:-1, 1:-1, topk], q[1:-1, 1:-1, topk])


def test_grid_rejects_bad_configuration():
    with pytest.raises(ValueError, match="topk"):
        check_grid(Grid(9, 8, 7, dx=DX), topk=0)
    with pytest.raises(ValueError, match="at least 3"):
        check_grid(Grid(2, 8, 7, dx=DX), topk=1)
    with pytest.raises(ValueError, match="interior layers"):
        check_grid(Grid(9, 8, 7, dx=DX), topk=6)


# ------------------------------------------------------------ jit / gradients


def _float64_cone_case(nx=9, ny=8, nz=7, nt=1, *, u=11.0, v=-7.0, w=1e-5):
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=u, v=v, w=w, dtype=np.float64)
    q = jnp.asarray(cone(nx, ny, nz, nt, dtype=np.float64) + 0.2)
    return grid, met, q, topk


def test_jit_matches_eager_for_a_single_sweep():
    """With only one direction active there is no sweep-to-sweep cascade, so
    ``jit`` and eager agree to a few float64 ulp. They are not bit-identical:
    eager dispatches each op separately while ``jit`` fuses the scan body, and
    the ``optimization_barrier`` in ``mass_change`` interacts with that.
    """
    grid, met, q, topk = _float64_cone_case(v=0.0, w=0.0)
    # dtype=float64 explicitly: the library default runs the sweeps in float32
    # (the README's Precision section), and this test is about jit-vs-eager determinism, which
    # only has a 1e-14 answer in double.
    f = jax.jit(lambda qq: advect3d(qq, met, grid, DT, topk=topk, dtype=jnp.float64)[0])
    a = np.asarray(f(q))
    b = np.asarray(advect3d(q, met, grid, DT, topk=topk, dtype=jnp.float64)[0])
    np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-15)


def test_imxmn_ties_amplify_round_off_across_sweeps():
    """Pin a real discontinuity in the scheme, so it is known rather than
    discovered later as a mystery.

    ``IMXMN`` is a tie comparison, ``q[i] >= max(q[i-1], q[i+1])``. On a flat
    region every cell satisfies it exactly, so a 1-ulp perturbation flips the
    classification. The flag of a flat cell feeds its *neighbour's* face-value
    widening (1.0 vs 1.5-1.75), so the flip produces an O(1e-4) change. One
    sweep is therefore reproducible to round-off, but composing sweeps -- where
    one sweep's output is the next one's input -- amplifies round-off to ~1e-3
    on fields with flat regions.

    Consequences, all real and all documented in the README's Deviations section: ``jit``
    vs eager, CPU vs GPU, and float32 vs float64 cannot be expected to agree
    beyond ~1e-3 for a multi-sweep step on a field with ties; and the gradient
    treats the classification as constant, which is the correct subgradient but
    means it carries no information about that term.
    """

    # a cone on a flat background: the background cells are all exact ties.
    # float64 sweeps throughout, so the only perturbation is jit-vs-eager
    # round-off -- which is the point of the test.
    def run(qq, met, grid, jit):
        def f(x):
            return advect3d(x, met, grid, DT, topk=topk, dtype=jnp.float64)[0]

        return np.asarray((jax.jit(f) if jit else f)(qq))

    grid, met, q, topk = _float64_cone_case(v=0.0, w=0.0)
    one = run(q, met, grid, True)
    assert np.abs(one - run(q, met, grid, False)).max() < 1e-14

    grid, met, q, topk = _float64_cone_case()  # all three sweeps
    three_jit = run(q, met, grid, True)
    three_eager = run(q, met, grid, False)
    spread = np.abs(three_jit - three_eager).max()
    assert spread > 1e-8, (
        "expected IMXMN ties to amplify round-off across sweeps; if this now "
        "passes exactly, the extremum test or the flat background changed"
    )
    assert spread < 1e-2, f"amplification larger than documented: {spread:.2e}"


def test_reverse_mode_works_through_the_driver():
    """Gradients need the whole driver differentiable, not just the kernels."""
    grid, met, q, topk = _float64_cone_case()

    def objective(q_):
        out, _ = advect3d(q_, met, grid, DT, topk=topk)
        return jnp.sum(out**2)

    g = np.asarray(jax.grad(objective)(q))
    assert np.all(np.isfinite(g))
    assert np.any(g != 0.0)


def test_zero_mass_line_does_not_produce_nan():
    """A tracer that is identically zero on some line makes ``CMS1`` zero, so
    REAM's unguarded ``ALPHA`` division would be 0/0. See
    ``advect3d._alpha``: the guard returns 1 and keeps gradients finite.
    """
    nx, ny, nz, nt = 9, 8, 7, 1
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=11.0, v=-7.0, w=1e-5)
    q = np.zeros((nx, ny, nz, nt), np.float32)
    q[4, 4, 3, 0] = 1.0  # a single nonzero cell; most lines are empty

    q_new, diag = advect3d(q, met, grid, DT, topk=topk)
    assert np.all(np.isfinite(np.asarray(q_new))), "zero-mass line produced NaN"
    assert np.all(np.isfinite(np.asarray(diag.alpha_max)))

    def objective(q_):
        out, _ = advect3d(q_, met, grid, DT, topk=topk)
        return jnp.sum(out**2)

    g = np.asarray(jax.grad(objective)(jnp.asarray(q, jnp.float64)))
    assert np.all(np.isfinite(g)), "gradient through a zero-mass line is not finite"


# ------------------------------------------------------- direction & transport


def _centroid(q, axis, t=0):
    """Mass-weighted centre of tracer ``t`` along ``axis``, in cell units."""
    a = np.asarray(q, np.float64)[..., t]
    other = tuple(i for i in range(3) if i != axis)
    profile = a.sum(axis=other)
    idx = np.arange(a.shape[axis], dtype=np.float64)
    return float((profile * idx).sum() / profile.sum())


@pytest.mark.parametrize(
    ("axis", "wind", "sign"),
    [
        # A positive x or y wind carries tracer toward increasing index.
        ("x", 12.0, +1),
        ("x", -12.0, -1),
        ("y", 12.0, +1),
        ("y", -12.0, -1),
        # Vertical is the one that is easy to get backwards. REAM applies
        # W = -WB because "the Walcek scheme sets positive direction from 1 to
        # KX (top to surface), but in our model the positive direction is from
        # KX to 1" (advection.cpp:425-430). So positive WB moves tracer toward
        # SMALLER k, i.e. upward, away from the surface.
        ("z", 2.0e-5, -1),
        ("z", -2.0e-5, +1),
    ],
)
def test_blob_moves_downwind(axis, wind, sign):
    """The sign and axis conventions, checked physically.

    This is the test that catches a shared misreading of the C: the oracle in
    ``test_advect3d_oracle.py`` was transcribed from the same source as the
    driver, so the two agreeing does not prove either reads the wind
    convention the way REAM means it. Displacement direction does.
    """
    nx, ny, nz, nt = 15, 15, 13, 1
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    kwargs = {"x": "u", "y": "v", "z": "w"}[axis]
    met = uniform_met(nx, ny, nz, **{kwargs: wind})
    q = cone(nx, ny, nz, nt, centre=(nx // 2, ny // 2, nz // 2)) + 0.05

    iax = "xyz".index(axis)
    c0 = _centroid(q, iax)
    for _ in range(4):
        q, _ = advect3d(q, met, grid, DT, topk=topk)
    c1 = _centroid(q, iax)

    moved = c1 - c0
    assert np.sign(moved) == sign, (
        f"{axis}-wind {wind:+g} moved the centroid {moved:+.4f} cells; expected sign {sign:+d}"
    )
    assert abs(moved) > 0.05, f"centroid barely moved ({moved:+.4f} cells)"


def test_horizontal_translation_speed_is_right():
    """Beyond direction: the displacement must match ``u*dt/dx`` per step.
    A factor-of-two error in the Courant number, or ``dx`` vs ``dx/xmsf``
    confusion, would show up here and nowhere else in the suite.
    """
    nx, ny, nz, nt = 21, 9, 7, 1
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    u = 24.0  # Courant 0.2 per step
    met = uniform_met(nx, ny, nz, u=u)
    # No background here, deliberately: a uniform background has its centroid
    # at the domain centre and dilutes the blob's, which understates the
    # displacement by roughly half. Zero background also exercises the
    # zero-mass-line ALPHA guard on every line the blob misses.
    q = cone(nx, ny, nz, nt, centre=(5, ny // 2, nz // 2))

    nsteps = 10
    c0 = _centroid(q, 0)
    for _ in range(nsteps):
        q, _ = advect3d(q, met, grid, DT, topk=topk)
    moved = _centroid(q, 0) - c0
    expected = nsteps * u * DT / DX  # 2.0 cells
    # Walcek is not exactly centroid-preserving, but it is close; allow 10%
    assert abs(moved - expected) < 0.1 * expected, (
        f"moved {moved:.3f} cells, expected {expected:.3f}"
    )


def test_solid_body_rotation_conserves_and_stays_bounded():
    """A non-divergent rotating wind, which is the classic advection test.

    ``u = -omega*(y-y0)``, ``v = +omega*(x-x0)`` has zero divergence, and
    because ``u`` depends only on ``y`` and ``v`` only on ``x`` the upwind
    pressure pre-update leaves ``DP`` exactly unchanged -- so this exercises
    two sweeps against each other with a consistent pressure field.
    """
    n, nz, nt = 21, 5, 1
    topk = 1
    grid = Grid(n, n, nz, dx=DX)
    c = (n - 1) / 2.0
    omega = 0.2 * DX / (DT * c)  # keeps the corner Courant number near 0.2

    iy = np.arange(n, dtype=np.float32)
    ix = np.arange(n, dtype=np.float32)
    # ub is x-face indexed: face i sits at cell centre i-0.5 in y terms it is
    # cell-centred, so u depends on the cell's y index only
    ub = np.broadcast_to((-omega * (iy - c))[None, :, None], (n + 1, n, nz))
    vb = np.broadcast_to((omega * (ix - c))[:, None, None], (n, n + 1, nz))
    met = uniform_met(n, n, nz)._replace(
        ub=np.ascontiguousarray(ub, np.float32),
        vb=np.ascontiguousarray(vb, np.float32),
    )

    q = cone(n, n, nz, nt, centre=(n // 2 + 4, n // 2, nz // 2)) + 0.05
    q0 = q.copy()
    m0 = interior_mass(q, met.dp, grid)

    total_tf = 0.0
    for _ in range(20):
        q, diag = advect3d(q, met, grid, DT, topk=topk)
        total_tf += float(np.asarray(diag.tf, np.float64)[:, 0].sum())
        np.testing.assert_allclose(np.asarray(diag.tpsz)[1:-1, 1:-1], DP0, rtol=1e-6)

    m1 = interior_mass(q, met.dp, grid)
    np.testing.assert_allclose(m1, m0 + total_tf, rtol=1e-5)
    qn = np.asarray(q)
    assert qn.min() >= -1e-12, "rotation produced negatives"
    assert qn.max() <= q0.max() * 1.05, "rotation grew the peak"
    # the blob must actually have gone somewhere
    assert abs(_centroid(q, 1) - _centroid(q0, 1)) > 0.2


# ----------------------------------------------------- optional flux output


def test_fluxes_off_changes_nothing_but_the_flux_fields():
    """``fluxes=False`` must be bit-identical in everything that propagates.

    ``ALPHA`` needs only the two boundary fluxes, and both are recoverable
    from the scans' final carries, so skipping the assembled face-flux arrays
    cannot change ``q``. If this ever drifts, the carry-based derivation in
    ``walcek_h``/``walcek_v`` is wrong. See the README's Performance section.
    """
    nx, ny, nz, nt = 11, 10, 9, 3
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    rng = np.random.default_rng(4)
    met = uniform_met(nx, ny, nz, u=13.0, v=-9.0, w=2e-5)
    met = met._replace(
        ub=((rng.random((nx + 1, ny, nz)) - 0.5) * 30).astype(np.float32),
        vb=((rng.random((nx, ny + 1, nz)) - 0.5) * 30).astype(np.float32),
        wb=((rng.random((nx, ny, nz)) - 0.5) * 2e-5).astype(np.float32),
    )
    q = cone(nx, ny, nz, nt) + 0.3
    mw = np.array([1.0, 46.0 / 28.9, 48.0 / 28.9], np.float32)

    on_q, on_d = advect3d(q, met, grid, DT, topk=topk, mw_ratio=mw)
    off_q, off_d = advect3d(q, met, grid, DT, topk=topk, mw_ratio=mw, fluxes=False)

    np.testing.assert_array_equal(np.asarray(off_q), np.asarray(on_q))
    for name in ("em", "tf", "alpha_max", "tpsz"):
        np.testing.assert_array_equal(
            np.asarray(getattr(off_d, name)),
            np.asarray(getattr(on_d, name)),
            err_msg=name,
        )
    assert off_d.xflux is None and off_d.yflux is None and off_d.zflux is None


@pytest.mark.parametrize("kind", ["h", "v"])
def test_kernel_boundary_fluxes_match_the_full_array(kind):
    """The pair returned by ``return_flux=False`` must equal the first and last
    entries of the full array, which is what ``ALPHA`` reads.
    """
    from mint import advect1d, vadvct

    n, b = 24, 5
    rng = np.random.default_rng(11)

    def f32(*s):
        return rng.random(s).astype(np.float32)

    q = (0.5 + f32(n, b)).astype(np.float32)
    wind = ((f32(n + 1, b) - 0.5) * 20).astype(np.float32)
    ps0 = (18 + 4 * f32(n, b)).astype(np.float32)
    ps1 = (ps0 * (1 + 1e-3 * (f32(n, b) - 0.5))).astype(np.float32)
    geom = (np.full((n, b), DX) if kind == "h" else np.full((n, b), 0.02)).astype(np.float32)
    if kind == "v":
        wind = (wind * 3e-5 / 20).astype(np.float32)
        wind[-1] = 0.0
    kernel = advect1d if kind == "h" else vadvct

    _, _, full = kernel(q, wind, geom, ps0, ps1, ps0, np.float32(DT))
    _, _, pair = kernel(q, wind, geom, ps0, ps1, ps0, np.float32(DT), return_flux=False)
    last = n - 1 if kind == "v" else n - 2
    np.testing.assert_array_equal(np.asarray(pair[0]), np.asarray(full[0]))
    np.testing.assert_array_equal(np.asarray(pair[1]), np.asarray(full[last]))


def test_split_precision_makes_alpha_conserve_exactly():
    """``dtype=float32`` with a float64 state: sweeps at float32 speed,
    ``ALPHA`` exact.

    A float32 *state* drifts systematically because ``ALPHA``'s rescale
    multiply rounds; a float64 state with float32 sweeps does not, because the
    mass sums and the multiply both land in float64. This is REAM's own
    arrangement (``Q`` is ``dvec4``, ``ADVECT1D`` works in ``fvec1``).
    Measured over the rotation case: -1.9e-12 per model year against
    -1.9e-5 for a float32 state. See the README's Precision section.
    """
    nx, ny, nz, nt = 11, 10, 5, 1
    topk = 1
    grid = Grid(nx, ny, nz, dx=DX)
    met = jax.tree.map(
        lambda a: jnp.asarray(a, jnp.float64),
        uniform_met(nx, ny, nz, u=11.0, v=-7.0, dtype=np.float64),
    )
    q = jnp.asarray(cone(nx, ny, nz, nt, dtype=np.float64) + 0.2)

    def drift(dtype):
        # jit rather than run eagerly: eager mode compiles a few hundred
        # separate kernels per call, and the suite's cumulative in-process
        # compilation cache is large enough to matter.
        step = jax.jit(lambda qq: advect3d(qq, met, grid, DT, topk=topk, fluxes=False, dtype=dtype))
        qq, total = q, 0.0
        for _ in range(10):
            qq, d = step(qq)
            total += float(np.asarray(d.tf, np.float64)[:, 0].sum())
        m0 = float(np.sum(np.asarray(q, np.float64)[1:-1, 1:-1, 1:]))
        m1 = float(np.sum(np.asarray(qq, np.float64)[1:-1, 1:-1, 1:]))
        return abs(m1 - m0 - total / (mint.grid.p2m(grid.dx) * DP0)) / m0, qq

    d_split, q_split = drift(jnp.float32)  # the library default
    d_full, q_full = drift(jnp.float64)  # float64 state and float64 sweeps
    assert d_split < 1e-12, f"split-precision drift {d_split:.2e}"
    assert d_full < 1e-12, f"float64 drift {d_full:.2e}"

    # The sweeps really ran in float32: the answer differs from the all-float64
    # run rather than being identical. The difference is ~2% after ten steps,
    # not ~1e-7, and that is expected -- the IMXMN tie comparison is
    # discontinuous, so a float32-level perturbation flips extremum
    # classifications and amplifies across sweeps (the README's Reproducibility section). The point of
    # the split is that **mass** is still conserved to 1e-12 (asserted above)
    # while the field carries float32-grade accuracy.
    rel = np.abs(np.asarray(q_split) - np.asarray(q_full)).max() / float(
        np.abs(np.asarray(q_full)).max()
    )
    assert 1e-10 < rel < 1e-1, f"expected float32-level difference, got {rel:.2e}"
    assert np.asarray(q_split).dtype == np.float64, "state must keep its dtype"


# ------------------------------------------------- vertical sweep in sub-steps


def test_nsub_vertical_one_is_the_single_sweep():
    """The default must be the code it always was, bit for bit."""
    nx, ny, nz, nt = 11, 10, 9, 2
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=9.0, v=-5.0, w=1.0e-5)
    q = cone(nx, ny, nz, nt) + 0.2
    a, da = advect3d(q, met, grid, DT, topk=1)
    b, db = advect3d(q, met, grid, DT, topk=1, nsub_vertical=1)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for x, y in zip(da, db):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_nsub_vertical_keeps_a_constant_field_and_the_mass_budget():
    """Splitting the vertical sweep must not cost either exactness property: a constant
    field stays constant, and ``mass(tpsz, q_final) == mass(dp, q_initial) + sum(tf)`` with
    ``tf[2]`` now the sum over the vertical sweeps.
    """
    nx, ny, nz, nt = 11, 10, 9, 2
    grid = Grid(nx, ny, nz, dx=DX)
    met = uniform_met(nx, ny, nz, u=9.0, v=-5.0, w=1.0e-5)

    flat = np.full((nx, ny, nz, nt), 2.5, np.float32)
    out, _ = advect3d(flat, met, grid, DT, topk=1, nsub_vertical=3)
    np.testing.assert_allclose(np.asarray(out), flat, rtol=1e-6, atol=1e-6)

    q = cone(nx, ny, nz, nt) + 0.2
    q_new, diag = advect3d(q, met, grid, DT, topk=1, nsub_vertical=3)
    for t in range(nt):
        m0 = interior_mass(q, met.dp, grid, t)
        m1 = interior_mass(q_new, diag.tpsz, grid, t)
        tf = float(np.asarray(diag.tf, np.float64)[:, t].sum())
        np.testing.assert_allclose(m1, m0 + tf, rtol=1e-6, err_msg=f"tracer {t}")


def test_nsub_vertical_keeps_a_constant_field_when_the_pressure_moves():
    """With divergent winds the layer pressure changes during the step, and the vertical
    sweeps see it in ``nsub_vertical`` equal parts. Winds built by ``adjust_winds`` are
    mass-consistent, so a constant field must still come out constant.
    """
    nx, ny, nz, nt = 12, 11, 8, 1
    grid = Grid(nx, ny, nz, dx=DX)
    rng = np.random.default_rng(3)
    raw = AdvectionMet(
        ub=(rng.random((nx + 1, ny, nz)) - 0.5) * 30,
        vb=(rng.random((nx, ny + 1, nz)) - 0.5) * 30,
        wb=np.zeros((nx, ny, nz)),
        dp=18 + 4 * rng.random((nx, ny, nz)),
        psb=np.zeros((nx, ny)),
        xmsf=0.95 + 0.1 * rng.random((nx, ny)),
    )
    raw = raw._replace(psb=raw.dp.sum(-1))
    met = mint.adjust_winds(raw, grid)
    flat = np.full((nx, ny, nz, nt), 1.7)
    for nv in (1, 2, 4):
        out, _ = advect3d(flat, met, grid, DT, topk=1, nsub_vertical=nv, dtype=jnp.float64)
        np.testing.assert_allclose(
            np.asarray(out)[1:-1, 1:-1], 1.7, rtol=1e-9, err_msg=f"nsub_vertical={nv}"
        )


def test_nsub_vertical_handles_a_vertical_courant_number_above_one():
    """The case it exists for: a vertical wind that crosses more than one layer per step.
    Two sweeps bring every sweep's Courant number under one, the field stays inside its
    range (up to ``ALPHA``), and the blob moves as far as it does with the whole step
    halved.
    """
    nx, ny, nz, nt = 9, 8, 12, 1
    grid = Grid(nx, ny, nz, dx=DX)
    w = 1.3 * (DP0 / PSB0) / DT  # Courant number 1.3 at dt
    met = uniform_met(nx, ny, nz, w=w)
    q = cone(nx, ny, nz, nt, centre=(nx // 2, ny // 2, 5))

    split, diag = advect3d(q, met, grid, DT, topk=1, nsub_vertical=2)
    a = float(np.asarray(diag.alpha_max).max())
    assert np.asarray(split).max() <= q.max() * max(a, 1.0) + 1e-6
    assert np.asarray(split).min() >= -1e-12

    halves = q
    for _ in range(2):
        halves, _ = advect3d(halves, met, grid, DT / 2, topk=1)
    # no horizontal wind and a pressure that does not move: the two are the same sweeps
    np.testing.assert_allclose(np.asarray(split), np.asarray(halves), rtol=1e-6, atol=1e-7)
    assert abs(_centroid(split, 2) - _centroid(q, 2)) > 1.0


def test_nsub_vertical_must_be_a_positive_integer():
    grid = Grid(9, 8, 7, dx=DX)
    met = uniform_met(9, 8, 7)
    q = cone(9, 8, 7, 1)
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError, match="nsub_vertical"):
            advect3d(q, met, grid, DT, topk=1, nsub_vertical=bad)
