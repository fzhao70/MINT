"""``periodic_x``: ``x`` as a ring, for a grid that goes once around a latitude band.

Off by default, and the default path is REAM's, covered by every other file here. With it on
there are no west and east boundary cells; the properties that then have to hold are

* **the seam is nowhere**: moving every input a number of columns along the ring moves the
  result by the same number and changes nothing else;
* **a ring keeps its mass**: nothing leaves in ``x``, so what the domain gains or loses is what
  crosses the south, north and top boundaries;
* a uniform field stays uniform, as on REAM's domain;
* away from the seam the result is the line's.

The x sweep runs the ring as a line with a few of its own cells copied onto each end
(``mint.advection.PERIODIC_HALO``). ``halo`` larger than the ring copies it whole more than
once, which is the reference the default is measured against.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mint
from mint.advection import PERIODIC_HALO
from mint.grid import p2m

DX = 36000.0
DT = 300.0


# ------------------------------------------------------------------- 1-D kernel


def ring(n, seed, wind, dtype=np.float64, dt=DT):
    """One ring: a wind of the given kind, a grid distance and a pressure that vary along it,
    and the pressure after the sweep that this wind implies (the pressure pre-update's rule).
    """
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    if wind == "eastward":
        u = 20 + 8 * np.sin(2 * np.pi * x / n) + 3 * rng.standard_normal(n)
    elif wind == "westward":
        u = -(20 + 8 * np.sin(2 * np.pi * x / n) + 3 * rng.standard_normal(n))
    else:  # reversing: converging and diverging faces, wherever they fall
        u = 25 * np.sin(4 * np.pi * (x + rng.integers(n)) / n) + 5 * rng.standard_normal(n)
    dx0 = DX / (1 + 0.2 * np.sin(2 * np.pi * x / n + 1.0))
    ps0 = 20 * (1 + 0.1 * np.cos(2 * np.pi * x / n))
    donor = ps0 * dx0
    g = u * np.where(u > 0, np.roll(donor, 1), donor)
    ps1 = ps0 - dt * (np.roll(g, -1) - g) / dx0**2
    q = [
        rng.random(n),  # rough
        1e-3 + np.where((x > n - 6) | (x < 4), 1.0, 0.0),  # a block lying on the seam
        1 + 0.5 * np.sin(6 * np.pi * x / n),  # smooth
    ][seed % 3]
    u = np.concatenate([u, u[:1]])  # u[n] is u[0], and is not read
    return tuple(jnp.asarray(a, dtype) for a in (q, u, dx0, ps0, ps1, ps0, dt))


def moved(args, k):
    """The same ring with every cell and face moved ``k`` places."""
    q, u, dx0, ps0, ps1, xps, dt = args
    n = q.shape[0]
    u_k = jnp.roll(u[:n], k, axis=0)
    cells = [jnp.roll(a, k, axis=0) for a in (dx0, ps0, ps1, xps)]
    return (jnp.roll(q, k, axis=0), jnp.concatenate([u_k, u_k[:1]]), *cells, dt)


@functools.cache
def sweep(halo=None):
    return jax.jit(lambda *a: mint.advect1d(*a, periodic=True, halo=halo))


WINDS = ["eastward", "westward", "reversing"]


@pytest.mark.parametrize("wind", WINDS)
@pytest.mark.parametrize("seed", range(6))
def test_ring_sweep_does_not_depend_on_where_the_seam_is(wind, seed):
    n = 40
    args = ring(n, seed, wind)
    q1, em1, flux1 = sweep()(*args)
    for k in (1, 17, n - 3):
        q2, em2, flux2 = sweep()(*moved(args, k))
        np.testing.assert_allclose(np.roll(q1, k), q2, rtol=1e-13, atol=0)
        # em is a sum of residuals that cancel to round-off of the fluxes
        size = float(abs(flux1).max())
        np.testing.assert_allclose(np.roll(flux1, k), flux2, rtol=1e-12, atol=1e-13 * size)
        np.testing.assert_allclose(em1, em2, rtol=0, atol=1e-12 * size)


@pytest.mark.parametrize("wind", WINDS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_default_halo_gives_what_whole_copies_of_the_ring_give(wind, dtype):
    """The copied cells are enough: the default and the least allowed (3) agree with a line
    made of seven copies of the ring, to round-off, on rough, blocky and smooth fields.
    """
    n = 40
    tol = 1e-13 if dtype == np.float64 else 2e-6
    for seed in range(9):
        args = ring(n, seed, wind, dtype)
        ref = sweep(3 * n)(*args)[0]
        for halo in (None, 3):
            np.testing.assert_allclose(sweep(halo)(*args)[0], ref, rtol=tol, atol=0)


@pytest.mark.parametrize("wind", WINDS)
def test_ring_mass_is_kept_by_the_sweep_itself(wind):
    """Before any line correction: what leaves cell ``n-1`` through the seam is what enters
    cell ``0``, so ``sum(q*ps*dx**2)`` around the ring does not change.
    """
    for seed in range(9):
        q, u, dx0, ps0, ps1, xps, dt = args = ring(40, seed, wind)
        qn = sweep()(*args)[0]
        m0, m1 = np.sum(q * ps0 * dx0**2), np.sum(qn * ps1 * dx0**2)
        np.testing.assert_allclose(m1, m0, rtol=1e-13)


@pytest.mark.parametrize("wind", ["eastward", "westward"])
def test_ring_fluxes_are_face_ordered_with_the_seam_last(wind):
    """``flux[i]`` is face ``i+1`` and the seam, face ``0``, is ``flux[n-1]``: each cell's
    mass change is its west flux minus its east flux, cell ``0`` included.
    """
    g = 9.81
    q, u, dx0, ps0, ps1, xps, dt = args = ring(40, 4, wind)
    qn, em, flux = sweep()(*args)
    assert flux.shape == q.shape
    change = (qn * ps1 - q * ps0) * dx0**2 * 100.0 / g
    np.testing.assert_allclose(change, np.roll(flux, 1) - flux, rtol=0, atol=1e-9 * abs(flux).max())
    assert float(em) == 0.0  # no converging face in a one-signed wind


@pytest.mark.parametrize("wind", WINDS)
def test_ring_agrees_with_the_line_away_from_the_seam(wind):
    """The formulas are the line's. One sweep of a rough field: the line's two boundary cells
    and the ring's seam can only be felt a few cells in, and beyond that both give one answer.
    (One sweep, because over many the yes/no extremum flag turns round-off into visible
    differences on either domain; see the README, "a genuine discontinuity".)
    """
    for seed in (0, 3, 6):
        args = ring(40, seed, wind)
        on_ring = sweep()(*args)[0]
        on_line = jax.jit(mint.advect1d)(*args)[0]
        np.testing.assert_allclose(on_ring[6:-6], on_line[6:-6], rtol=1e-13, atol=0)
        # the line holds its two end cells; the ring advects them
        np.testing.assert_array_equal(on_line[jnp.array([0, -1])], args[0][jnp.array([0, -1])])
        assert float(abs(on_ring - on_line).max()) > 1e-3


def test_tracer_goes_around_the_ring_and_comes_back():
    """Uniform wind at Courant 0.5: after ``2*n`` steps a block that started on the seam has
    been once around. Its mass is exact, its centre is back, and it never stopped at the seam.
    """
    n = 48
    x = np.arange(n)
    q0 = 1e-3 + np.where((x >= n - 4) | (x < 4), 1.0, 0.0)  # centred on the seam, at -0.5
    u = jnp.full((n + 1,), 0.5 * DX / DT)
    dx0, ps = jnp.full((n,), DX), jnp.full((n,), 20.0)
    step = jax.jit(lambda q: mint.advect1d(q, u, dx0, ps, ps, ps, DT, periodic=True)[0])

    def centre(q):  # the circular mean position of the block, in cells
        w = np.asarray(q) - 1e-3
        ang = np.angle(np.sum(w * np.exp(2j * np.pi * x / n)))
        return (ang * n / (2 * np.pi)) % n

    q = jnp.asarray(q0)
    for k in range(1, 2 * n + 1):
        q = step(q)
        np.testing.assert_allclose(float(q.sum()), q0.sum(), rtol=1e-13)
        want = (-0.5 + 0.5 * k) % n
        off = (centre(q) - want + n / 2) % n - n / 2
        assert abs(off) < 0.05, f"step {k}: block centre is {off:+.3f} cells off"
    assert float(q.max()) > 0.9 and float(q.min()) >= 1e-3 * (1 - 1e-12)


def test_ring_argument_errors():
    args = ring(12, 0, "eastward")
    with pytest.raises(ValueError, match="halo"):
        mint.advect1d(*args, periodic=True, halo=2)
    with pytest.raises(ValueError, match="halo"):
        mint.advect1d(*args, periodic=True, halo=3.5)
    with pytest.raises(ValueError, match="n\\+1"):
        mint.advect1d(args[0], args[1][:-1], *args[2:], periodic=True)
    assert PERIODIC_HALO >= 3


# ------------------------------------------------------ 3-D: met, winds, sweeps


def band(nx=14, ny=9, nz=7, seed=0, wind=20.0, raw=False):
    """A band with a map factor that varies with ``y`` (as Mercator's) and a little with
    ``x``, random winds and pressures. Unless ``raw``, the winds are made mass-consistent.
    """
    rng = np.random.default_rng(seed)
    f = rng.random
    dp = 20 + 10 * f((nx, ny, nz))
    ub = (f((nx + 1, ny, nz)) - 0.3) * wind
    ub[nx] = ub[0]
    met = mint.AdvectionMet(
        ub=ub,
        vb=(f((nx, ny + 1, nz)) - 0.5) * wind,
        wb=np.zeros((nx, ny, nz)),
        dp=dp,
        psb=dp.sum(2),
        xmsf=1.0 / np.cos(np.linspace(-0.9, 0.9, ny))[None, :] + 0.05 * f((nx, ny)),
    )
    grid = mint.Grid(nx, ny, nz, dx=DX)
    met = jax.tree.map(jnp.asarray, met)
    return grid, (met if raw else mint.adjust_winds(met, grid, periodic_x=True))


def moved_met(met, k):
    """The band with every column moved ``k`` places around the ring."""
    nx = met.dp.shape[0]
    ub = jnp.roll(met.ub[:nx], k, axis=0)
    return mint.AdvectionMet(
        ub=jnp.concatenate([ub, ub[:1]], axis=0),
        **{name: jnp.roll(getattr(met, name), k, axis=0) for name in ("vb", "wb", "dp", "psb")},
        xmsf=jnp.roll(met.xmsf, k, axis=0),
    )


@pytest.mark.parametrize("area_weighted", [True, False])
def test_pressure_pre_update_on_a_ring(area_weighted):
    grid, met = band(raw=True)
    nx = grid.nx
    kw = {"area_weighted": area_weighted}
    tx, ty, tz = mint.pressure_pre_update(met, grid, DT, periodic_x=True, **kw)

    # written on every x, and equal to the line's wherever the line writes: the stencil is
    # the same and only its neighbours across the seam are new
    lx, ly, lz = mint.pressure_pre_update(met, grid, DT, **kw)
    for ring_field, line_field in ((tx, lx), (ty, ly), (tz, lz)):
        np.testing.assert_allclose(ring_field[1:-1], line_field[1:-1], rtol=1e-14, atol=0)
        assert float(jnp.abs(ring_field[:, 1:-1]).min()) > 0
        assert float(jnp.abs(ring_field[:, [0, -1]]).max()) == 0  # the y rings, as before

    # the seam is nowhere
    for a, b in zip(
        (tx, ty, tz), mint.pressure_pre_update(moved_met(met, 5), grid, DT, **kw, periodic_x=True)
    ):
        np.testing.assert_allclose(np.roll(a, 5, axis=0), b, rtol=1e-14, atol=0)

    # ub[nx] is not read
    other = met._replace(ub=met.ub.at[nx].set(123.0))
    np.testing.assert_array_equal(
        tz, mint.pressure_pre_update(other, grid, DT, periodic_x=True, **kw)[2]
    )

    # the x step moves air around each ring and neither makes nor loses any
    # (REAM's own form weights the two sides of a face differently where xmsf changes along
    # x, so only the area-weighted form has this property on a varying map factor)
    if area_weighted:
        area = (grid.dx / met.xmsf[:, :, None]) ** 2
        np.testing.assert_allclose(
            jnp.sum(tx * area, axis=0)[1:-1], jnp.sum(met.dp * area, axis=0)[1:-1], rtol=1e-13
        )


@pytest.mark.parametrize("area_weighted", [True, False])
@pytest.mark.parametrize("dt", [300.0, 45.0])
def test_adjusted_winds_on_a_ring_return_the_next_dp(area_weighted, dt):
    """The property the transport depends on, on every column of the ring."""
    grid, met = band(seed=3, raw=True)
    nx = grid.nx
    kw = {"area_weighted": area_weighted, "periodic_x": True}
    dpdt = (np.random.default_rng(7).random(grid.shape) - 0.5) * 1e-3
    adj, res = mint.adjust_winds(met, grid, dpdt, return_residual=True, **kw)
    want = (met.dp + dt * dpdt)[:, 1:-1]
    tpsz = mint.pressure_pre_update(adj, grid, dt, **kw)[2][:, 1:-1]
    np.testing.assert_allclose(tpsz, want, rtol=1e-13, atol=0)
    assert float(jnp.abs(res).max()) < 1e-15
    np.testing.assert_array_equal(adj.ub[nx], adj.ub[0])
    raw = mint.pressure_pre_update(met, grid, dt, **kw)[2][:, 1:-1]
    assert float(jnp.abs(raw - want).max()) > 1e-3


def test_adjusted_winds_do_not_depend_on_where_the_seam_is():
    grid, met = band(seed=5, raw=True)
    a = mint.adjust_winds(met, grid, periodic_x=True)
    b = mint.adjust_winds(moved_met(met, 4), grid, periodic_x=True)
    for x, y in zip(moved_met(a, 4), b):
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)


def test_consistent_ring_winds_come_back_unchanged():
    """A uniform zonal wind with ``dp`` fixed has nothing to adjust, and no vertical wind."""
    nx, ny, nz = 12, 8, 5
    grid = mint.Grid(nx, ny, nz, dx=DX)
    met = mint.AdvectionMet(
        ub=np.full((nx + 1, ny, nz), 17.0),
        vb=np.zeros((nx, ny + 1, nz)),
        wb=np.full((nx, ny, nz), 9.0),
        dp=np.full((nx, ny, nz), 20.0),
        psb=np.full((nx, ny), 100.0),
        xmsf=np.broadcast_to(1.0 / np.cos(np.linspace(-0.9, 0.9, ny)), (nx, ny)),
    )
    adj = mint.adjust_winds(met, grid, periodic_x=True)
    np.testing.assert_array_equal(adj.ub, met.ub)
    np.testing.assert_array_equal(adj.vb, met.vb)
    assert float(jnp.abs(adj.wb).max()) == 0.0


def tracers(grid, nt=2, seed=1):
    return 0.5 + np.random.default_rng(seed).random((*grid.shape, nt))


def test_advect3d_on_a_ring_does_not_depend_on_where_the_seam_is():
    grid, met = band()
    q = jnp.asarray(tracers(grid))
    run = jax.jit(
        lambda q, met: mint.advect3d(
            q, met, grid, DT, topk=2, periodic_x=True, dtype=jnp.float64, fluxes=True
        )
    )
    a, da = run(q, met)
    b, db = run(jnp.roll(q, 5, axis=0), moved_met(met, 5))
    np.testing.assert_allclose(np.roll(a, 5, axis=0), b, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.roll(da.xflux, 5, axis=0), db.xflux, rtol=1e-9, atol=1e-3)
    np.testing.assert_allclose(da.tf, db.tf, rtol=1e-9, atol=1e-3)


def test_advect3d_on_a_ring_updates_every_column_and_closes_the_mass_budget():
    """No flux through the ends of ``x``: ``tf[0]`` is zero, columns ``0`` and ``nx-1`` are
    advected like any other, and the domain's mass changes by what ``tf`` reports for ``y``
    and ``z`` alone.
    """
    grid, met = band(seed=2)
    nx, ny, nz = grid.shape
    topk = 1
    q = jnp.asarray(tracers(grid, seed=4))
    out, d = mint.advect3d(q, met, grid, DT, topk=topk, periodic_x=True, fluxes=True)

    assert float(jnp.abs(d.tf[0]).max()) == 0.0
    assert float(jnp.abs(out - q)[0, 1:-1, 1:].min()) > 0
    assert float(jnp.abs(out - q)[nx - 1, 1:-1, 1:].min()) > 0
    np.testing.assert_array_equal(out[:, [0, -1]], q[:, [0, -1]])  # the y rings are held
    np.testing.assert_array_equal(out[:, :, :1], q[:, :, :1])  # and the top layer

    sl = (slice(None), slice(1, ny - 1), slice(1, nz))
    w = (p2m(grid.dx) / met.xmsf**2)[:, :, None, None]
    m0 = float(jnp.sum((q * met.dp[..., None] * w)[sl]))
    m1 = float(jnp.sum((out * d.tpsz[..., None] * w)[sl]))
    tf = float(jnp.sum(d.tf[1:]))
    assert abs(tf) > 1e-6 * m0  # the budget is not trivially closed
    np.testing.assert_allclose(m1 - m0, tf, rtol=1e-9)

    # the seam face carries a flux like any other face (it is unset, zero, on a line)
    assert float(jnp.abs(d.xflux[0, 1:-1, topk:]).min()) > 0
    line = mint.advect3d(q, met, grid, DT, topk=topk, fluxes=True)[1]
    assert float(jnp.abs(line.xflux[0]).max()) == 0.0


@pytest.mark.parametrize("area_weighted", [True, False])
def test_uniform_field_stays_uniform_on_a_ring(area_weighted):
    """With the winds made consistent on the ring. REAM's own pressure update keeps a uniform
    field only where the map factor does not change along the sweep, as on its own domain.
    """
    grid, met = band(seed=6, raw=True)
    if not area_weighted:
        met = met._replace(xmsf=jnp.ones_like(met.xmsf))
    met = mint.adjust_winds(met, grid, periodic_x=True, area_weighted=area_weighted)
    q = jnp.full((*grid.shape, 1), 3.0e-7)
    step = jax.jit(
        lambda q: mint.advect3d(
            q, met, grid, DT, topk=1, periodic_x=True, area_weighted=area_weighted
        )[0]
    )
    for _ in range(20):
        q = step(q)
    assert float(jnp.abs(q / 3.0e-7 - 1).max()) < 2e-6


# ------------------------------------------------------------------ the driver


def transport_met(grid, adv, kz=0.0):
    shape = grid.shape
    dif = mint.DiffusionMet(
        dzq=jnp.full(shape, 100.0),
        xzb=jnp.broadcast_to(jnp.asarray(kz, jnp.float64), shape),
        den=jnp.full(shape, 2.5e25),
    )
    return mint.TransportMet(advection=adv, diffusion=dif)


def zonal(nx, ny, nz, u):
    grid = mint.Grid(nx, ny, nz, dx=DX)
    adv = mint.AdvectionMet(
        ub=jnp.full((nx + 1, ny, nz), u),
        vb=jnp.zeros((nx, ny + 1, nz)),
        wb=jnp.zeros((nx, ny, nz)),
        dp=jnp.full((nx, ny, nz), 20.0),
        psb=jnp.full((nx, ny), 20.0 * nz),
        xmsf=jnp.ones((nx, ny)),
    )
    return grid, adv


def test_mint_carries_tracer_across_the_seam_and_the_default_does_not():
    nx, ny, nz, topk = 12, 6, 5, 1
    grid, adv = zonal(nx, ny, nz, u=0.5 * DX / DT)
    met = transport_met(grid, adv)
    q = np.full((nx, ny, nz, 1), 1e-3)
    q[nx - 2 :, 1:-1, topk:] = 1.0  # the last two columns

    ring_out, d = mint.mint(q, met, grid, DT, topk=topk, periodic_x=True, idifu=False)
    line_out, _ = mint.mint(q, met, grid, DT, topk=topk, idifu=False)

    inner = (slice(1, ny - 1), slice(topk, nz))
    # on the ring, half of column nx-1 moved into column 0 ...
    assert float(ring_out[(0, *inner)].min()) > 0.4
    assert float(ring_out[(nx - 1, *inner)].max()) > 0.99  # ... and nx-2 refilled it
    # on REAM's domain both are boundary cells and come back as they went in
    np.testing.assert_array_equal(line_out[0], q[0])
    np.testing.assert_array_equal(line_out[nx - 1], q[nx - 1])
    # nothing left: the ring kept its mass, the line lost what crossed into the east ring
    np.testing.assert_allclose(float(ring_out.sum()), q.sum(), rtol=1e-12)
    assert float(d.advection[0].tf[0, 0]) == 0.0


def test_mint_takes_a_tracer_all_the_way_around():
    """A block released in a zonal wind passes through every column, the seam included, and
    is back where it started after one circuit with its mass exact. Diffusion is on.
    """
    nx, ny, nz, topk = 24, 7, 6, 2
    grid, adv = zonal(nx, ny, nz, u=0.5 * DX / DT)
    # Kz in the lower layers only: the held top layers are a sink for diffusion (as on REAM's
    # domain), and this test is about what happens in x.
    met = transport_met(grid, adv, kz=jnp.zeros(grid.shape).at[:, :, -3:].set(5.0))
    q0 = np.full((nx, ny, nz, 1), 1e-3)
    q0[16:20, 2:-2, topk:] = 1.0
    bc = mint.constant_boundary(grid, 1, 1e-3, topk=topk, periodic_x=True)
    step = jax.jit(
        lambda q: mint.mint(q, met, grid, DT, topk=topk, periodic_x=True, boundary=bc)[0]
    )

    def mass(q):
        return float(jnp.sum(jnp.asarray(q)[:, 1:-1, topk:]))

    def centre(q):  # circular mean column of the block
        w = np.asarray(q)[:, 3, nz - 1, 0] - 1e-3
        ang = np.angle(np.sum(w * np.exp(2j * np.pi * np.arange(nx) / nx)))
        return (ang * nx / (2 * np.pi)) % nx

    q = jnp.asarray(q0)
    seen = np.zeros(nx)
    for _ in range(2 * nx):
        q = step(q)
        seen = np.maximum(seen, np.asarray(q)[:, 3, nz - 1, 0])
        # exact in the advection; the float32 diffusion solve leaves 1e-10 a step
        np.testing.assert_allclose(mass(q), mass(q0), rtol=1e-8)
    assert seen.min() > 0.8, "the block did not pass through every column"
    assert abs(centre(q) - centre(q0)) < 0.05
    assert float(q[:, 3, nz - 1, 0].max()) > 0.9


def test_mint_refuses_west_and_east_boundaries_on_a_ring():
    grid, adv = zonal(8, 6, 5, u=5.0)
    met = transport_met(grid, adv)
    q = np.ones((8, 6, 5, 2))

    for make in (
        mint.constant_boundary(grid, 2, 0.0, topk=1),
        mint.boundary_from_field(q, grid, topk=1),
    ):
        with pytest.raises(ValueError, match="no west and east boundary"):
            mint.mint(q, met, grid, DT, topk=1, periodic_x=True, boundary=make)

    for bc in (
        mint.constant_boundary(grid, 2, 0.0, topk=1, periodic_x=True),
        mint.boundary_from_field(q, grid, topk=1, periodic_x=True),
    ):
        assert bc.west is None and bc.east is None
        assert bc.south is not None and bc.north is not None and bc.top is not None
        mint.mint(q, met, grid, DT, topk=1, periodic_x=True, boundary=bc)


def test_mint_on_a_ring_holds_the_south_north_and_top_boundaries():
    grid, adv = band(seed=8)
    met = transport_met(grid, adv, kz=20.0)
    q = jnp.asarray(tracers(grid))
    out, _ = mint.mint(q, met, grid, DT, topk=2, periodic_x=True)
    np.testing.assert_array_equal(out[:, 0], q[:, 0])
    np.testing.assert_array_equal(out[:, -1], q[:, -1])
    np.testing.assert_array_equal(out[:, :, :2], q[:, :, :2])
    assert float(jnp.abs(out - q)[0, 1:-1, 2:].min()) > 0
    assert float(jnp.abs(out - q)[-1, 1:-1, 2:].min()) > 0


def test_mint_on_a_ring_under_jit_and_reverse_mode():
    grid, adv = band(nx=9, ny=7, nz=6, seed=9)
    met = transport_met(grid, adv, kz=20.0)
    q = jnp.asarray(tracers(grid))

    def run(x):
        return mint.mint(x, met, grid, DT, topk=2, periodic_x=True)[0]

    np.testing.assert_allclose(jax.jit(run)(q), run(q), rtol=1e-6, atol=0)
    g = np.asarray(jax.grad(lambda x: jnp.sum(run(x) ** 2))(q))
    assert np.all(np.isfinite(g))
    # every transported column feeds the result, the first and the last like the rest
    assert np.all(np.abs(g[:, 1:-1, 2:]).reshape(grid.nx, -1).max(axis=1) > 0)


def test_periodic_x_is_off_by_default():
    grid, adv = band(seed=11, raw=True)
    met = transport_met(grid, mint.adjust_winds(adv, grid), kz=20.0)
    q = jnp.asarray(tracers(grid))
    a, _ = mint.mint(q, met, grid, DT, topk=2)
    b, _ = mint.mint(q, met, grid, DT, topk=2, periodic_x=False)
    np.testing.assert_array_equal(a, b)
    for x, y in zip(mint.adjust_winds(adv, grid), mint.adjust_winds(adv, grid, periodic_x=False)):
        np.testing.assert_array_equal(x, y)
