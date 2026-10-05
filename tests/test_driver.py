"""``mint`` against a hand-composed stage sequence.

There is no reference to compare against here -- ``MINT`` is pure orchestration
over globals -- so the gate is that the driver equals the stages composed by
hand in REAM's documented order and over REAM's documented index ranges, plus
the structural properties (boundary save/restore, the two clipping floors, the
sub-step split, differentiability).

The three vertical ranges are the thing most likely to be got wrong, and they
genuinely differ: the horizontal sweeps cover ``k = topk..``, the vertical
sweep ``k = 1..``, and the diffusion application and the post-advection floor
``k = topk-1..``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mint
from mint.driver import FLOOR_ADVECTED, FLOOR_ENTRY

DX = 36000.0
DT = 300.0


def case(nx=13, ny=12, nz=9, nt=3, topk=3, seed=0, calm=False):
    rng = np.random.default_rng(seed)
    f = rng.random
    scale = 0.0 if calm else 1.0
    adv = mint.AdvectionMet(
        ub=(f((nx + 1, ny, nz)) - 0.5) * 30 * scale,
        vb=(f((nx, ny + 1, nz)) - 0.5) * 30 * scale,
        wb=(f((nx, ny, nz)) - 0.5) * 2e-5 * scale,
        dp=18 + 4 * f((nx, ny, nz)),
        psb=990 + 20 * f((nx, ny)),
        xmsf=0.95 + 0.1 * f((nx, ny)),
    )
    dzq = np.broadcast_to(np.geomspace(1500.0, 40.0, nz), (nx, ny, nz)).copy()
    xzb = np.zeros((nx, ny, nz))
    if not calm:
        xzb[:, :, -4:] = rng.uniform(10, 120, (nx, ny, 4))
    den = np.broadcast_to(2.5e25 * np.geomspace(0.2, 1.0, nz), (nx, ny, nz)).copy()
    met = mint.TransportMet(advection=adv, diffusion=mint.DiffusionMet(dzq=dzq, xzb=xzb, den=den))
    grid = mint.Grid(nx, ny, nz, dx=DX)
    return grid, met, 0.5 + f((nx, ny, nz, nt)), topk


# ------------------------------------------------------------ stage composition


@pytest.mark.parametrize("mixing_ratio", [False, True], ids=["ream", "mixing-ratio"])
def test_matches_the_stages_composed_by_hand(mixing_ratio):
    """``mint`` must equal advect -> floor -> diffuse+apply, bit for bit, over
    exactly REAM's ranges (``mint.cpp:369-410``): with REAM's own Kz diffusion
    (``diffuse_absolute_molec=True``) and with the default mixing-ratio form.
    """
    grid, met, q0, topk = case()
    nz = grid.nz
    ka = slice(topk - 1, nz)  # C K = TOPK..KX

    got, _ = mint.mint(
        q0,
        met,
        grid,
        DT,
        topk=topk,
        restore_boundaries=False,
        diffuse_absolute_molec=not mixing_ratio,
    )

    q = jnp.maximum(jnp.asarray(q0), FLOOR_ENTRY)
    q, _ = mint.advect3d(q, met.advection, grid, jnp.asarray(DT, q.dtype), topk=topk, fluxes=False)
    q = q.at[:, :, ka, :].set(jnp.where(q[:, :, ka, :] < 0, FLOOR_ADVECTED, q[:, :, ka, :]))
    # The float32 solve's mass rescale is confined to the transported interior.
    tend, _ = mint.vertical_diffusion(
        q,
        met.diffusion,
        jnp.asarray(DT, q.dtype),
        tendency_dtype=q.dtype,
        keep_from=topk,
        absolute_molec=not mixing_ratio,
    )
    q = q.at[:, :, ka, :].set(q[:, :, ka, :] + tend[:, :, ka, :] * DT)

    np.testing.assert_array_equal(np.asarray(got), np.asarray(q))


def test_stage_switches():
    """``IDIFU`` and ``IFHADV`` gate their stages, as in REAM."""
    grid, met, q0, topk = case()
    full, _ = mint.mint(q0, met, grid, DT, topk=topk, restore_boundaries=False)
    no_dif, _ = mint.mint(q0, met, grid, DT, topk=topk, idifu=False, restore_boundaries=False)
    no_hadv, _ = mint.mint(q0, met, grid, DT, topk=topk, ifhadv=False, restore_boundaries=False)

    assert not np.allclose(np.asarray(full), np.asarray(no_dif))
    assert not np.allclose(np.asarray(full), np.asarray(no_hadv))

    # with idifu off, mint is advection alone
    adv_only, _ = mint.advect3d(
        jnp.maximum(jnp.asarray(q0), FLOOR_ENTRY),
        met.advection,
        grid,
        jnp.asarray(DT),
        topk=topk,
        fluxes=False,
    )
    ka = slice(topk - 1, grid.nz)
    adv_only = adv_only.at[:, :, ka, :].set(
        jnp.where(adv_only[:, :, ka, :] < 0, FLOOR_ADVECTED, adv_only[:, :, ka, :])
    )
    np.testing.assert_array_equal(np.asarray(no_dif), np.asarray(adv_only))


# ------------------------------------------------------------------ boundaries


def test_boundaries_are_saved_and_restored():
    """``Q_BOUND``: the outer rings in x and y and the top ``topk`` layers come
    back untouched, while the interior moves. These are not ghost cells --
    REAM lets transport scribble on them and then overwrites
    (``mint.cpp:269-290, 656-681``).
    """
    grid, met, q0, topk = case(topk=3)
    q, _ = mint.mint(q0, met, grid, DT, topk=topk)
    q = np.asarray(q)

    np.testing.assert_array_equal(q[:, 0], q0[:, 0])
    np.testing.assert_array_equal(q[:, grid.ny - 1], q0[:, grid.ny - 1])
    np.testing.assert_array_equal(q[0, :], q0[0, :])
    np.testing.assert_array_equal(q[grid.nx - 1, :], q0[grid.nx - 1, :])
    np.testing.assert_array_equal(q[:, :, :topk], q0[:, :, :topk])
    assert not np.allclose(q[1:-1, 1:-1, topk:], q0[1:-1, 1:-1, topk:])


def test_restore_can_be_disabled():
    grid, met, q0, topk = case(topk=3)
    kept, _ = mint.mint(q0, met, grid, DT, topk=topk, restore_boundaries=True)
    free, _ = mint.mint(q0, met, grid, DT, topk=topk, restore_boundaries=False)
    # the interior is identical either way; only the saved cells differ
    ka = slice(topk, grid.nz)
    np.testing.assert_array_equal(
        np.asarray(kept)[1:-1, 1:-1, ka], np.asarray(free)[1:-1, 1:-1, ka]
    )
    assert not np.allclose(np.asarray(kept)[:, :, :topk], np.asarray(free)[:, :, :topk])


# ----------------------------------------------------------------- the floors


def test_entry_floor_is_applied():
    """``mint.cpp:312`` floors the whole field at 1e-25 before transporting."""
    grid, met, q0, topk = case(calm=True)
    q0 = q0.copy()
    q0[5, 5, 5, 0] = -1.0
    q0[6, 6, 6, 0] = 0.0
    q, _ = mint.mint(q0, met, grid, DT, topk=topk, restore_boundaries=False)
    q = np.asarray(q)
    # calm case: no wind and no kz, so the floor is the only thing that acts
    assert q[5, 5, 5, 0] == pytest.approx(FLOOR_ENTRY, rel=1e-9)
    assert q[6, 6, 6, 0] == pytest.approx(FLOOR_ENTRY, rel=1e-9)
    assert q.min() >= FLOOR_ENTRY * (1 - 1e-9)


def test_negatives_are_counted_and_reported():
    """The diagnostics stand in for REAM's ``printf``/``exit(0)``: advection
    negatives are floored and counted (``mint.cpp:373``), diffusion negatives
    are counted where REAM would abort (``mint.cpp:404``).
    """
    grid, met, q0, topk = case()
    _, d = mint.mint(q0, met, grid, DT, topk=topk)
    assert d.n_negative_advection.shape == (q0.shape[3],)
    assert d.n_negative_diffusion.shape == (q0.shape[3],)
    assert d.min_after.shape == (q0.shape[3],)
    # a well-posed case should not trip either
    assert int(np.asarray(d.n_negative_advection).sum()) == 0
    assert int(np.asarray(d.n_negative_diffusion).sum()) == 0
    assert np.all(np.asarray(d.min_after) > 0)


# ----------------------------------------------------------------- sub-stepping


def test_nsub_splits_the_step():
    """``nsub`` sub-steps of ``dt/nsub`` must equal that many single-sub-step
    calls, which is what makes the fixed schedule a faithful stand-in for
    REAM's (broken) adaptive one.
    """
    grid, met, q0, topk = case()
    together, _ = mint.mint(q0, met, grid, DT, topk=topk, nsub=3, restore_boundaries=False)

    q = jnp.asarray(q0)
    for _ in range(3):
        q, _ = mint.mint(q, met, grid, DT / 3, topk=topk, nsub=1, restore_boundaries=False)
    # the entry floor runs once per call rather than once per sub-step, so this
    # is equal only where nothing hits the floor -- true for this case
    np.testing.assert_allclose(np.asarray(together), np.asarray(q), rtol=1e-12, atol=0.0)


def test_nsub_must_be_positive():
    grid, met, q0, topk = case()
    with pytest.raises(ValueError, match="nsub"):
        mint.mint(q0, met, grid, DT, topk=topk, nsub=0)


def test_rejects_mismatched_shapes():
    grid, met, q0, topk = case()
    with pytest.raises(ValueError, match="ntracer"):
        mint.mint(q0[..., 0], met, grid, DT, topk=topk)
    with pytest.raises(ValueError, match="does not match grid"):
        mint.mint(q0[:-1], met, grid, DT, topk=topk)


# ---------------------------------------------------------------- conservation


def test_calm_case_is_a_noop():
    """No wind, no diffusivity: transport must do nothing.

    Exact only when the sweeps run in float64. With the default float32
    sweeps it is a no-op to float32 round-off -- the pressure field is
    consistent so ``ALPHA`` is 1 and the line mass is preserved exactly, but
    the individual cell values still carry the sweeps' rounding.
    """
    grid, met, q0, topk = case(calm=True)

    exact, d = mint.mint(q0, met, grid, DT, topk=topk, restore_boundaries=False, dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(exact), q0, rtol=1e-12, atol=0.0)
    assert int(np.asarray(d.n_negative_advection).sum()) == 0

    default, _ = mint.mint(q0, met, grid, DT, topk=topk, restore_boundaries=False)
    np.testing.assert_allclose(np.asarray(default), q0, rtol=2e-6, atol=0.0)


def test_diffusion_mass_diagnostic_reports_the_pre_rescale_error():
    """``diffusion_mass_rel`` is what the solve did *before* its rescale, so
    with the default float32 solve it is ~1e-7 -- that is the point of it,
    since after the rescale it would always read zero.

    The post-rescale mass being exact is a property of the Kz operator and is
    asserted in ``test_diffusion.py``; it cannot be isolated from here,
    because ``ifhadv=False`` still runs the *vertical* advection sweep (as
    REAM does) and that moves column mass in its own right.
    """
    grid, met, q0, topk = case()
    _, d32 = mint.mint(q0, met, grid, DT, topk=topk)
    _, d64 = mint.mint(q0, met, grid, DT, topk=topk, dtype=jnp.float64)
    assert len(d32.diffusion_mass_rel) == 1
    r32 = np.abs(np.asarray(d32.diffusion_mass_rel[0])).max()
    r64 = np.abs(np.asarray(d64.diffusion_mass_rel[0])).max()
    assert 1e-10 < r32 < 1e-5, f"expected float32-level solve error, got {r32:.2e}"
    assert r64 < 1e-12, f"float64 solve should be exact, got {r64:.2e}"


# ------------------------------------------------------------- jit / gradients


def test_jit_and_reverse_mode_work():
    grid, met, q0, topk = case(nx=9, ny=8, nz=7, nt=2)
    q = jnp.asarray(q0)

    f = jax.jit(lambda x: mint.mint(x, met, grid, DT, topk=topk)[0])
    np.testing.assert_allclose(
        np.asarray(f(q)),
        np.asarray(mint.mint(q, met, grid, DT, topk=topk)[0]),
        rtol=1e-6,
        atol=0.0,
    )

    g = np.asarray(jax.grad(lambda x: jnp.sum(mint.mint(x, met, grid, DT, topk=topk)[0] ** 2))(q))
    assert np.all(np.isfinite(g)), "gradient through mint is not finite"
    assert np.any(g != 0.0)

    # the boundary restore makes the gradient at a restored cell exactly the
    # gradient of the identity, which is a useful structural check
    assert np.all(g[:, :, :topk] != 0.0)


# ---------------------------------------------------------- boundary conditions


def _uniform(nx, ny, nz, *, u=0.0, v=0.0, w=0.0, kz=0.0, dp=50.0):
    adv = mint.AdvectionMet(
        ub=np.full((nx + 1, ny, nz), u),
        vb=np.full((nx, ny + 1, nz), v),
        wb=np.full((nx, ny, nz), w),
        dp=np.full((nx, ny, nz), dp),
        psb=np.full((nx, ny), 400.0),
        xmsf=np.ones((nx, ny)),
    )
    dif = mint.DiffusionMet(
        dzq=np.full((nx, ny, nz), 100.0),
        xzb=np.full((nx, ny, nz), kz),
        den=np.full((nx, ny, nz), 2.5e25),
    )
    return jax.tree.map(jnp.asarray, mint.TransportMet(advection=adv, diffusion=dif))


def test_lateral_boundary_is_dirichlet_and_feeds_inflow():
    """The rings are not inert: the sweeps read them as the inflow source, so
    whatever sits there advects into the domain. That is the whole mechanism by
    which a lateral boundary condition acts -- see the README.
    """
    nx, ny, nz = 12, 10, 8
    topk = 2
    grid = mint.Grid(nx, ny, nz, dx=4000.0)
    met = _uniform(nx, ny, nz, u=5.0)

    q = np.zeros((nx, ny, nz, 1))
    q[0, :, :, :] = 1.0  # hold the west ring at 1
    out = np.asarray(mint.mint(q, met, grid, DT, topk=topk)[0])

    assert out[1, 1:-1, topk:, 0].max() > 0.1, "no inflow from the west ring"
    np.testing.assert_array_equal(out[0], q[0])  # and the ring itself is held

    # with the ring at zero, nothing enters
    q0 = np.zeros((nx, ny, nz, 1))
    assert float(np.asarray(mint.mint(q0, met, grid, DT, topk=topk)[0]).max()) <= 1e-24


def test_surface_is_a_zero_flux_wall():
    """A downward wind against the closed bottom must pile mass up rather than
    lose it. The conserved quantity is ``sum(q*ps)``, not ``sum(q)``, because
    the pressure thickness itself changes under a divergent wind.
    """
    nx, ny, nz = 12, 10, 8
    topk = 2
    grid = mint.Grid(nx, ny, nz, dx=4000.0)
    met = _uniform(nx, ny, nz, w=-2e-5)  # WB < 0 is downward

    q = np.zeros((nx, ny, nz, 1))
    q[:, :, nz - 2, :] = 1.0
    out, d = mint.mint(q, met, grid, DT, topk=topk, restore_boundaries=False)
    out = np.asarray(out)
    tpsz = np.asarray(d.advection[0].tpsz)
    i, j = 5, 5

    before = (q[i, j, :, 0] * 50.0).sum()
    after = (out[i, j, :, 0] * tpsz[i, j]).sum()
    np.testing.assert_allclose(after, before, rtol=1e-9)
    assert tpsz[i, j, nz - 1] > 50.0, "no convergence against the closed bottom"
    assert out[i, j, nz - 1, 0] > 0.0, "nothing reached the surface layer"


def test_held_top_layers_are_a_sink_for_diffusion():
    """``mint`` applies the Kz tendency over ``k = topk-1 ..`` only, so mass the
    implicit solve moved into the held layers above is discarded. The implicit
    solve couples the whole column at once, so this is nonzero even in a single
    step. In REAM's float64 arithmetic it accounts for the loss exactly; the
    float32 default, whose mass rescale is confined to the transported
    interior, loses the same amount to float32 accuracy.
    """
    nx, ny, nz, topk = 12, 10, 8, 2
    grid = mint.Grid(nx, ny, nz, dx=4000.0)
    met = _uniform(nx, ny, nz, kz=50.0)
    i, j = 5, 5

    q = np.zeros((nx, ny, nz, 1))
    q[:, :, nz - 1, :] = 1.0

    tend, _ = mint.vertical_diffusion(
        jnp.asarray(np.maximum(q, FLOOR_ENTRY)),
        met.diffusion,
        DT,
        tendency_dtype=jnp.float64,
        dtype=jnp.float64,
    )
    discarded = float((np.asarray(tend)[i, j, : topk - 1, 0] * DT).sum())

    def lost(dtype):
        out = np.asarray(
            mint.mint(q, met, grid, DT, topk=topk, restore_boundaries=False, dtype=dtype)[0]
        )
        return float(q[i, j, :, 0].sum() - out[i, j, :, 0].sum())

    lost64 = lost(jnp.float64)
    assert lost64 > 0, "expected the held layers to absorb some mass"
    np.testing.assert_allclose(lost64, discarded, rtol=1e-9)
    np.testing.assert_allclose(lost(None), lost64, rtol=1e-6)


def test_outflow_is_reported_so_the_budget_closes():
    """Mass advected into a ring is discarded by the restore, which is why an
    open run reaches steady state. The amount is in ``diag.advection[k].tf``.
    """
    nx, ny, nz = 16, 10, 8
    topk = 1
    grid = mint.Grid(nx, ny, nz, dx=4000.0)
    met = _uniform(nx, ny, nz, u=8.0)

    q = np.zeros((nx, ny, nz, 1))
    q[4:7, 1:-1, 1:, 0] = 1.0
    out, d = mint.mint(q, met, grid, DT, topk=topk, restore_boundaries=False, fluxes=True)

    sl = (slice(1, nx - 1), slice(1, ny - 1), slice(1, nz))
    m0 = float((q[sl] * 50.0 * mint.grid.p2m(grid.dx)).sum())
    tpsz = np.asarray(d.advection[0].tpsz)[sl][..., None]
    m1 = float((np.asarray(out)[sl] * tpsz * mint.grid.p2m(grid.dx)).sum())
    tf = float(np.asarray(d.advection[0].tf, np.float64)[:, 0].sum())
    np.testing.assert_allclose(m1, m0 + tf, rtol=1e-6)


# ------------------------------------------------- customising the boundaries


def _bc_case(nx=12, ny=10, nz=8, nt=2, topk=2, u=5.0):
    grid = mint.Grid(nx, ny, nz, dx=4000.0)
    return grid, _uniform(nx, ny, nz, u=u), np.zeros((nx, ny, nz, nt)), topk


def test_constant_boundary_drives_inflow_per_tracer():
    """``constant_boundary`` accepts a per-tracer value, and the inflow it
    produces is linear in that value -- these are Dirichlet inflow
    concentrations, not a mask.
    """
    grid, met, q, topk = _bc_case()
    nt = q.shape[3]
    bc = mint.constant_boundary(grid, nt, value=[1.0, 0.25], topk=topk)

    out = np.asarray(mint.mint(q, met, grid, DT, topk=topk, boundary=bc)[0])

    assert out[0, 5, 5, 0] == 1.0 and out[0, 5, 5, 1] == 0.25
    inflow = out[1, 5, 5, :]
    assert inflow[0] > 0.1, "no inflow from the prescribed west ring"
    np.testing.assert_allclose(inflow[1] / inflow[0], 0.25, rtol=1e-9)
    np.testing.assert_allclose(out[5, 5, :topk, 0], 1.0)


def test_boundary_is_applied_before_transport_not_only_after():
    """Applying the values only at the end would advect the *previous* step's
    boundary inward. REAM avoids that by having ``UPDBD`` overwrite the cells
    before ``MINT`` runs, so ``mint`` applies them first as well as last.
    """
    grid, met, q, topk = _bc_case()
    nt = q.shape[3]
    bc = mint.constant_boundary(grid, nt, value=1.0, topk=topk)

    supplied = np.asarray(mint.mint(q, met, grid, DT, topk=topk, boundary=bc)[0])
    # the same thing done by hand: write the boundary in, then hold it
    by_hand = np.asarray(mint.mint(mint.apply_boundary(q, bc, grid), met, grid, DT, topk=topk)[0])
    np.testing.assert_array_equal(supplied, by_hand)

    # and it really matters: without it, nothing enters on the first step
    none_supplied = np.asarray(mint.mint(q, met, grid, DT, topk=topk)[0])
    assert none_supplied[1, 5, 5, 0] <= 1e-24


def test_partial_boundary_leaves_the_other_faces_alone():
    """A ``None`` face means "keep what is in ``q`` there", so a caller can
    prescribe only the top, or only one ring.
    """
    grid, met, q, topk = _bc_case()
    nt = q.shape[3]
    q = q.copy()
    q[0, :, :, :] = 0.5  # a west ring already in the field

    bc = mint.BoundaryValues(top=np.full((grid.nx, grid.ny, topk, nt), 9.0))
    out = np.asarray(mint.mint(q, met, grid, DT, topk=topk, boundary=bc)[0])

    np.testing.assert_allclose(out[5, 5, :topk, 0], 9.0)
    np.testing.assert_allclose(out[0, 5, topk:, 0], 0.5)


def test_boundary_round_trips_through_a_full_field():
    """``boundary_from_field`` then ``apply_boundary`` is the identity on the
    boundary cells, which is the path a whole-domain boundary file takes.
    """
    grid, _, q, topk = _bc_case()
    rng = np.random.default_rng(3)
    source = rng.random(q.shape)

    bc = mint.boundary_from_field(source, grid, topk=topk)
    out = np.asarray(mint.apply_boundary(np.zeros_like(source), bc, grid))

    for sl in (
        np.s_[:, 0],
        np.s_[:, grid.ny - 1],
        np.s_[0, :],
        np.s_[grid.nx - 1, :],
        np.s_[:, :, :topk],
    ):
        np.testing.assert_array_equal(out[sl], source[sl])


def test_top_wins_where_a_ring_and_the_top_overlap():
    """REAM restores the rings first and the top layers second, so a corner
    cell in both ends up with the top value (``mint.cpp:656-681``).
    """
    grid, _, q, topk = _bc_case()
    nt = q.shape[3]
    bc = mint.BoundaryValues(
        west=np.full((grid.ny, grid.nz, nt), 1.0),
        top=np.full((grid.nx, grid.ny, topk, nt), 2.0),
    )
    out = np.asarray(mint.apply_boundary(q, bc, grid))
    assert out[0, 5, 0, 0] == 2.0  # in both -> top
    assert out[0, 5, topk, 0] == 1.0  # ring only


def test_boundary_shape_errors_are_specific():
    grid, _, q, topk = _bc_case()
    nt = q.shape[3]
    bad = mint.BoundaryValues(west=np.zeros((grid.ny, grid.nz)))
    with pytest.raises(ValueError, match=r"boundary\.west must have shape"):
        mint.apply_boundary(q, bad, grid)
    with pytest.raises(ValueError, match="value must be scalar"):
        mint.constant_boundary(grid, nt, value=[1.0, 2.0, 3.0], topk=topk)


def test_boundary_top_depth_must_match_topk():
    """``mint`` must reject a ``boundary.top`` whose depth does not match the
    ``topk`` it was called with, rather than silently misreading the array.
    """
    grid, met, q, topk = _bc_case()
    nt = q.shape[3]
    bc = mint.constant_boundary(grid, nt, value=1.0, topk=topk + 1)
    with pytest.raises(ValueError, match="topk"):
        mint.mint(q, met, grid, DT, topk=topk, boundary=bc)


def test_gradient_flows_to_the_boundary_values():
    """The inflow concentration is differentiable, which is what a
    boundary-condition inversion needs -- the lateral boundary is often as
    uncertain as the emissions.
    """
    grid, met, q, topk = _bc_case()
    nt = q.shape[3]

    def total(w):
        bc = mint.constant_boundary(grid, nt, value=jnp.stack([w] * nt), topk=topk)
        out, _ = mint.mint(jnp.asarray(q), met, grid, DT, topk=topk, boundary=bc)
        return jnp.sum(out**2)

    g = float(jax.grad(total)(jnp.asarray(1.0, jnp.float64)))
    assert np.isfinite(g) and g > 0, f"gradient wrt the boundary value is {g}"


# ------------------------------------------------- the documented input spec


def test_readme_input_spec_is_what_the_code_accepts():
    """Build every input exactly as the README's Inputs table specifies and run
    a step. If a shape, dtype or staggering claim there goes stale, this fails.
    """
    nx, ny, nz, nt, topk = 9, 8, 7, 3, 2
    grid = mint.Grid(nx, ny, nz, dx=36000.0)
    assert mint.P2M_GRAVITY == 9.8, "README states REAM uses 9.8 in P2M"

    rng = np.random.default_rng(0)
    adv = mint.AdvectionMet(
        ub=np.zeros((nx + 1, ny, nz)),  # one longer in x
        vb=np.zeros((nx, ny + 1, nz)),  # one longer in y
        wb=np.zeros((nx, ny, nz)),  # not staggered
        dp=np.full((nx, ny, nz), 20.0),
        psb=np.full((nx, ny), 1000.0),
        xmsf=np.ones((nx, ny)),
    )
    dif = mint.DiffusionMet(
        dzq=np.full((nx, ny, nz), 100.0),
        xzb=np.zeros((nx, ny, nz)),
        den=np.full((nx, ny, nz), 2.5e25),
    )
    met = mint.TransportMet(advection=adv, diffusion=dif)
    q = np.full((nx, ny, nz, nt), 0.5)  # float64 state
    assert q.dtype == np.float64

    out, d = mint.mint(
        q, met, grid, 300.0, topk=topk, mw_ratio=np.array([1.0, 46.0 / 28.9, 48.0 / 28.9])
    )
    assert np.asarray(out).shape == (nx, ny, nz, nt)
    assert np.asarray(out).dtype == np.float64, "the state keeps its dtype"

    bc = mint.BoundaryValues(
        south=np.zeros((nx, nz, nt)),
        north=np.zeros((nx, nz, nt)),
        west=np.zeros((ny, nz, nt)),
        east=np.zeros((ny, nz, nt)),
        top=np.zeros((nx, ny, topk, nt)),
    )
    mint.apply_boundary(q, bc, grid)  # all five shapes accepted

    del rng, d


def test_staggered_wind_shapes_are_enforced():
    """The `nx+1` / `ny+1` staggering is the easiest thing to get wrong, so the
    error has to name the expected length.
    """
    nx, ny, nz, nt = 9, 8, 7, 1
    topk = 1
    grid = mint.Grid(nx, ny, nz, dx=36000.0)
    good = _uniform(nx, ny, nz)
    q = np.full((nx, ny, nz, nt), 0.5)

    unstaggered_u = good.advection._replace(ub=jnp.zeros((nx, ny, nz)))
    with pytest.raises(ValueError, match=r"met\.ub must have shape.*one longer"):
        mint.mint(q, good._replace(advection=unstaggered_u), grid, DT, topk=topk)

    unstaggered_v = good.advection._replace(vb=jnp.zeros((nx, ny, nz)))
    with pytest.raises(ValueError, match=r"met\.vb must have shape.*one longer"):
        mint.mint(q, good._replace(advection=unstaggered_v), grid, DT, topk=topk)

    wrong_psb = good.advection._replace(psb=jnp.zeros((nx, ny, nz)))
    with pytest.raises(ValueError, match=r"met\.psb must have shape"):
        mint.mint(q, good._replace(advection=wrong_psb), grid, DT, topk=topk)

    bad_dzq = good.diffusion._replace(dzq=jnp.zeros((nx, ny, nz + 1)))
    with pytest.raises(ValueError, match="met fields must be"):
        mint.mint(q, good._replace(diffusion=bad_dzq), grid, DT, topk=topk)


def test_last_diffusivity_entry_is_never_read():
    """README: ``xzb[..., nz-1]`` is the interface below the bottom layer, which
    does not exist, so its value cannot matter.
    """
    nx, ny, nz, nt = 9, 8, 7, 1
    topk = 1
    grid = mint.Grid(nx, ny, nz, dx=36000.0)
    q = np.full((nx, ny, nz, nt), 0.5)
    q[:, :, nz - 1, :] = 1.0

    base = _uniform(nx, ny, nz, kz=30.0)
    poisoned = np.asarray(base.diffusion.xzb).copy()
    poisoned[:, :, nz - 1] = 1e9
    met2 = base._replace(diffusion=base.diffusion._replace(xzb=poisoned))

    a = np.asarray(mint.mint(q, base, grid, DT, topk=topk)[0])
    b = np.asarray(mint.mint(q, met2, grid, DT, topk=topk)[0])
    np.testing.assert_array_equal(a, b)


# ------------------------------------------------------- vertical sub-stepping


def test_nsub_vertical_default_changes_nothing():
    grid, met, q0, topk = case()
    a, _ = mint.mint(q0, met, grid, DT, topk=topk, nsub=2)
    b, _ = mint.mint(q0, met, grid, DT, topk=topk, nsub=2, nsub_vertical=1)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_nsub_vertical_is_close_to_sub_stepping_the_whole_step():
    """Sub-stepping only the vertical sweep is another valid splitting of the same step,
    not the same arithmetic, so it agrees with full sub-stepping to the order of the
    splitting error: far closer to it than either is to the starting field.
    """
    grid, met, q0, topk = case()
    full, _ = mint.mint(q0, met, grid, DT, topk=topk, nsub=2)
    split, d = mint.mint(q0, met, grid, DT, topk=topk, nsub=1, nsub_vertical=2)
    assert np.all(np.isfinite(np.asarray(split)))
    assert int(np.asarray(d.n_negative_advection).sum()) == 0
    change = np.abs(np.asarray(full) - np.asarray(q0)).max()
    assert np.abs(np.asarray(split) - np.asarray(full)).max() < 0.1 * change


def test_reverse_mode_works_with_nsub_vertical():
    grid, met, q0, topk = case()

    def objective(q_):
        out, _ = mint.mint(q_, met, grid, DT, topk=topk, nsub_vertical=2)
        return jnp.sum(out**2)

    g = jax.grad(objective)(jnp.asarray(q0))
    assert np.all(np.isfinite(np.asarray(g))) and float(jnp.abs(g).max()) > 0


# ------------------------------------------------ mixing-ratio form of the Kz


def test_diffusion_defaults_to_the_mixing_ratio_form_and_keeps_a_uniform_field():
    """``diffuse_absolute_molec`` reaches the Kz solve and nothing else.

    Off (the default, a deliberate deviation from REAM; ``None`` is the same) the
    Kz flux follows the mixing ratio; on is REAM's scheme, the diffusion of the
    absolute number of molecules per volume. In a calm column with Kz and a density
    that falls with height, REAM's form pulls a uniform mixing ratio apart (the
    surface loses to the thinner air above); the default leaves it alone,
    exactly in float64 and to round-off with the default float32 sweeps and
    solve.
    """
    grid, met, q0, topk = case()
    a, _ = mint.mint(q0, met, grid, DT, topk=topk)
    b, d = mint.mint(q0, met, grid, DT, topk=topk, diffuse_absolute_molec=False)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    n, _ = mint.mint(q0, met, grid, DT, topk=topk, diffuse_absolute_molec=None)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(n))
    assert int(np.asarray(d.n_negative_diffusion).sum()) == 0
    c, _ = mint.mint(q0, met, grid, DT, topk=topk, diffuse_absolute_molec=True)
    assert np.all(np.isfinite(np.asarray(c)))
    assert np.abs(np.asarray(c) - np.asarray(a)).max() > 1e-4, "the switch changed nothing"

    grid, met, _, topk = case(calm=True)
    xzb = np.zeros(grid.shape)
    xzb[:, :, -4:] = 60.0
    met = met._replace(diffusion=met.diffusion._replace(xzb=xzb))
    q = np.full((*grid.shape, 1), 2.0e-7)
    kw = dict(topk=topk, restore_boundaries=False)

    ream = mint.mint(q, met, grid, DT, dtype=jnp.float64, diffuse_absolute_molec=True, **kw)[0]
    ream = np.asarray(ream) / 2.0e-7
    assert ream[:, :, -1].max() < 1 - 1e-3, "REAM's form should lower the surface mixing ratio"

    exact = np.asarray(mint.mint(q, met, grid, DT, dtype=jnp.float64, **kw)[0])
    np.testing.assert_allclose(exact / 2.0e-7, 1.0, rtol=1e-12, atol=0.0)
    default = np.asarray(mint.mint(q, met, grid, DT, **kw)[0])
    np.testing.assert_allclose(default / 2.0e-7, 1.0, rtol=1e-5, atol=0.0)

    # reverse mode goes through the default form
    g = jax.grad(lambda q_: jnp.sum(mint.mint(q_, met, grid, DT, **kw)[0] ** 2))(jnp.asarray(q))
    assert np.all(np.isfinite(np.asarray(g))) and float(jnp.abs(g).max()) > 0
