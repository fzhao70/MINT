"""Mass-consistent winds: REAM's ``ADJUV`` and ``ADJW`` (``intrdat.cpp:2-500``).

The advection scheme conserves tracer mass against the air mass the winds
imply -- the pressure pre-update's ``tpsz`` -- but every step begins again from
the ``dp`` the caller supplies. So unless the winds carry exactly the air mass
change between one ``dp`` and the next, the difference is created or destroyed
at every step, and tracer goes with it. Where air piles up it is worst: a
downward ``wb`` into the surface layer with no matching horizontal outflow
fills that layer with air (``tpsz > dp``) that the next step discards, so tracer
that reaches the ground drains away. Measured: a blob sinking under such a
wind lost 100% of its mass within ~200 steps of reaching the surface layer,
while the same descent under consistent winds conserved to 1e-6 over 2000.

REAM never uses a raw ``wb``. ``INTRDAT`` zeroes it and calls ``ADJUV``
(``intrdat.cpp:937-941``), which

1. computes each column's air-mass residual ``PDIFF = sum_k (DPDT -
   horizontal convergence)``, from the same upwind face fluxes the pressure
   pre-update uses (``UFLUX = DP_upwind * UB * XMSF_upwind / DX``);
2. removes it by adjusting ``u`` and ``v``: the residual is spread over the
   column by ``DSIG(K)``, split half to x and half to y (``UVRATIO = 0.5``), and
   accumulated as face-flux corrections sweeping outward from the domain
   centre, row by row and column by column -- so every column's integrated
   convergence then equals its pressure tendency; and
3. calls ``ADJW``, which integrates continuity down from a zero flux at the
   model top: ``WB(K+1) = WB(K) + (DPDT - HDIVG) / PSB``.

That last line is exactly the condition for :func:`pressure_pre_update` to
return ``tpsz = dp + dt*dpdt``, so a run driven by these winds hands each step
precisely the air mass the next step's ``dp`` expects, and the surface-face
``WB`` -- which the transport assumes is zero -- comes out zero to round-off.

Deliberate differences from the C, none of which changes the algorithm:

* float64 throughout (REAM's ``ADJUV`` works in ``float``);
* ``DSIG`` is taken per column as ``dp / sum_k dp``, which is REAM's ``DSIG``
  exactly whenever ``dp = DSIG * PSB``, and sums to one regardless;
* the adjustment diagnostics (``AU``/``AV``, the ``DOCHECK`` block) are not
  reproduced; the returned surface residual serves the same purpose;
* ``INTRDAT``'s Courant-driven halving of the step is the caller's business.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..grid import AdvectionMet

__all__ = ["adjust_winds"]


def _face_flux(wind, dp, xmsf, dx, axis, area_weighted=True):
    """Upwind air-mass flux through the interior faces ``1..n-1`` along
    ``axis`` (0 for x, 1 for y). Returns an array with the face axis of length
    ``n-1``: entry ``f-1`` is face ``f``, between cells ``f-1`` and ``f``.

    ``area_weighted``: the Walcek kernel's flux ``u*dp_donor*DX0_donor``
    (mb m^2/s), which a cell turns into a pressure tendency by dividing by its
    own area ``DX0**2``. Otherwise REAM's ``UFLUX = DP*UB*XMSF/DX`` (mb/s),
    already a per-cell tendency. See :mod:`.pressure` for why they differ.
    """
    n = dp.shape[axis]

    def take(a, lo, hi):
        return jnp.take(a, jnp.arange(lo, hi), axis=axis)

    w = take(wind, 1, n)
    m = xmsf[:, :, None]
    lo_dp, hi_dp = take(dp, 0, n - 1), take(dp, 1, n)
    lo_m, hi_m = (
        take(jnp.broadcast_to(m, dp.shape), 0, n - 1),
        take(jnp.broadcast_to(m, dp.shape), 1, n),
    )
    # strict test, as the C and the pressure pre-update: u > 0 takes cell f-1
    if area_weighted:
        return jnp.where(w > 0, lo_dp / lo_m, hi_dp / hi_m) * w * dx
    return jnp.where(w > 0, lo_dp * lo_m, hi_dp * hi_m) * w / dx


def _to_wind(flux, dp, xmsf, dx, axis, area_weighted=True):
    """Invert :func:`_face_flux` with the upwind cell chosen by the sign of
    the *new* flux, as ``ADJUV`` does (``UB = FLUX*DX/(PL*MSF)``).
    """
    n = dp.shape[axis]

    def take(a, lo, hi):
        return jnp.take(a, jnp.arange(lo, hi), axis=axis)

    m = jnp.broadcast_to(xmsf[:, :, None], dp.shape)
    if area_weighted:
        denom = jnp.where(
            flux > 0, take(dp, 0, n - 1) / take(m, 0, n - 1), take(dp, 1, n) / take(m, 1, n)
        )
        return flux / (denom * dx)
    denom = jnp.where(
        flux > 0, take(dp, 0, n - 1) * take(m, 0, n - 1), take(dp, 1, n) * take(m, 1, n)
    )
    return flux * dx / denom


def _donor_ring(dp, xmsf, area_weighted):
    """The two donor terms of every x-face of a ring, face ``f`` between columns ``f-1`` and
    ``f`` and face ``0`` the seam: ``(west cell's, east cell's)``.
    """
    m = xmsf[:, :, None]
    east = dp / m if area_weighted else dp * m
    return jnp.roll(east, 1, axis=0), east


def _face_flux_ring(wind, dp, xmsf, dx, area_weighted=True):
    """:func:`_face_flux` along a periodic ``x``: all ``nx`` faces, entry ``f`` is face ``f``."""
    w = wind[: dp.shape[0]]
    west, east = _donor_ring(dp, xmsf, area_weighted)
    don = jnp.where(w > 0, west, east)
    return don * w * dx if area_weighted else don * w / dx


def _to_wind_ring(flux, dp, xmsf, dx, area_weighted=True):
    """:func:`_to_wind` along a periodic ``x``."""
    west, east = _donor_ring(dp, xmsf, area_weighted)
    denom = jnp.where(flux > 0, west, east)
    return flux / (denom * dx) if area_weighted else flux * dx / denom


def _sweep_ring(flux, ptend):
    """The x-face corrections on a ring, where there is no edge to sweep out to.

    ``flux`` and ``ptend`` are ``(nx, ...)``, faces and cells of the ring, and ``ptend`` sums
    to zero around it (the caller hands the ring mean to ``y``). Cell ``i`` gains ``ptend[i]``
    of convergence when face ``i+1`` carries ``ptend[i]`` less than face ``i``, so the
    correction is minus the running sum, and it closes at the seam because the sum is zero.
    A constant may be added to all faces; the one that makes the corrections average to zero
    is taken, so the result does not depend on which face is called the seam.
    """
    delta = -(jnp.cumsum(ptend, axis=0) - ptend)
    return flux + (delta - jnp.mean(delta, axis=0, keepdims=True))


def _sweep_out(flux, ptend, axis):
    """``ADJUV``'s outward accumulation along ``axis`` (0 or 1).

    ``flux`` has the face axis of length ``n-1`` (faces ``1..n-1``); ``ptend``
    has the cell axis of length ``n-2`` (interior cells ``1..n-2``). With the
    centre cell ``c = (n+1)//2 - 1`` (C ``IC = IP/2``), a cell ``i < c`` has
    its *west* face corrected by the running sum of ``ptend`` from ``i`` up to
    ``c-1``, and a cell ``i >= c`` its *east* face by minus the running sum
    from ``c`` up to ``i``. Face ``c`` is left alone. Each interior cell's
    convergence therefore rises by exactly its own ``ptend``.
    """
    n = flux.shape[axis] + 1
    c = (n + 1) // 2 - 1
    pt = jnp.moveaxis(ptend, axis, 0)  # interior cells 1..n-2 -> rows 0..n-3
    fl = jnp.moveaxis(flux, axis, 0)  # faces 1..n-1 -> rows 0..n-2
    west = pt[: c - 1]  # cells 1..c-1
    east = pt[c - 1 :]  # cells c..n-2
    # cells 1..c-1 correct faces 1..c-1 (rows 0..c-2): reverse cumulative sum
    d_west = jnp.flip(jnp.cumsum(jnp.flip(west, 0), 0), 0)
    # cells c..n-2 correct faces c+1..n-1 (rows c..n-2): minus cumulative sum
    d_east = -jnp.cumsum(east, 0)
    zero = jnp.zeros_like(fl[:1])  # face c (row c-1) unchanged
    delta = jnp.concatenate([d_west, zero, d_east], axis=0)
    return jnp.moveaxis(fl + delta, 0, axis)


def _adjust_winds_impl(
    met, grid, dpdt=None, *, return_residual=False, area_weighted=True, periodic_x=False
):
    """Make the winds mass-consistent and derive ``wb``, REAM's ``ADJUV``.

    Parameters
    ----------
    met : :class:`~mint.grid.AdvectionMet`
        ``ub``, ``vb``, ``dp``, ``psb`` and ``xmsf`` are read; ``wb`` is
        **ignored and rebuilt**, as REAM zeroes ``WB`` before ``ADJUV``.
    grid : :class:`chem_grid.Grid`
    dpdt : array ``(nx, ny, nz)``, optional
        Layer pressure-thickness tendency in mb/s, REAM's ``WRF.DPDT =
        (DP_next - DP)/interval`` (``read_wrf.cpp:1549``). Defaults to zero,
        i.e. ``dp`` held fixed.
    return_residual : bool
        Also return the surface-face ``wb`` implied by continuity, which the
        transport assumes is zero. It is round-off after the adjustment; a
        large value means the adjustment could not close the column.

    Returns
    -------
    met : :class:`~mint.grid.AdvectionMet`
        With adjusted ``ub``, ``vb`` and the continuity ``wb`` (s^-1, positive
        upward, REAM's sign), everything else unchanged. With these winds
        :func:`~mint.pressure_pre_update` gives ``tpsz = dp +
        dt*dpdt`` on the interior, for any ``dt``.
    residual : array ``(nx, ny)``, only if ``return_residual``

    ``area_weighted`` (default ``True``) builds the fluxes the way the Walcek
    kernel moves tracer, so the winds are consistent with
    :func:`~mint.pressure_pre_update`'s default and a uniform field stays
    uniform where ``xmsf`` varies. ``False`` is REAM's ``ADJUV``/``ADJW`` exactly;
    pair it with ``mint(..., area_weighted=False)``. Identical for constant
    ``xmsf``.

    ``periodic_x`` (default ``False``): ``x`` is a ring, column ``nx-1`` beside column ``0``;
    pair it with ``mint(..., periodic_x=True)``. Every column is then adjusted, ``ub[0]`` is
    the face between columns ``nx-1`` and ``0``, and the returned ``ub[nx]`` is a copy of
    ``ub[0]``. A ring has no west and east edge for the ``u`` correction to push air out of,
    so ``u`` takes its half of each column's residual less the mean of that half around the
    ring, and ``v`` takes the other half plus that mean, which leaves through the south and
    north edges.
    """
    nx, ny, nz = grid.shape

    def f64(a):
        return jnp.asarray(a, jnp.float64)

    ub, vb, dp = f64(met.ub), f64(met.vb), f64(met.dp)
    psb, xmsf = f64(met.psb), f64(met.xmsf)
    dx = grid.dx
    dpdt = jnp.zeros_like(dp) if dpdt is None else f64(dpdt)
    xs = slice(0, nx) if periodic_x else slice(1, nx - 1)
    ys = slice(1, ny - 1)

    aw = area_weighted
    # Divisor that turns a face-flux difference into a cell's pressure tendency:
    # the cell area DX0**2 for the area-weighted fluxes, 1 for REAM's.
    area = ((dx / xmsf[xs, ys]) ** 2)[:, :, None] if aw else 1.0

    # (1) original fluxes and each interior column's residual (intrdat.cpp:180-231)
    def x_faces(ub):
        """The x-flux and, for each column of ``xs``, its west and east face."""
        if periodic_x:
            uflux = _face_flux_ring(ub, dp, xmsf, dx, aw)  # (nx, ny, nz)
            return uflux, uflux[:, ys], jnp.roll(uflux, -1, axis=0)[:, ys]
        uflux = _face_flux(ub, dp, xmsf, dx, 0, aw)  # (nx-1, ny, nz)
        return uflux, uflux[:-1, ys], uflux[1:, ys]

    uflux, u_w, u_e = x_faces(ub)
    vflux = _face_flux(vb, dp, xmsf, dx, 1, aw)  # (nx, ny-1, nz)
    conv = ((u_w - u_e) + (vflux[xs, :-1] - vflux[xs, 1:])) / area  # (nx-2, ny-2, nz)
    pdiff = jnp.sum(dpdt[xs, ys] - conv, axis=2)  # (nx-2, ny-2)
    # A residual at round-off level is no residual: without this, a met that is
    # already consistent comes back with ~1e-17 m/s on faces that were exactly
    # still, and a float32 sweep's end-face flux is exact only at a face whose
    # wind is exactly zero (walcek_h._still_ends). So consistent input passes
    # through with its still faces still exactly still.
    scale = jnp.sum(
        jnp.abs(dpdt[xs, ys])
        + (jnp.abs(u_w) + jnp.abs(u_e) + jnp.abs(vflux[xs, :-1]) + jnp.abs(vflux[xs, 1:])) / area,
        axis=2,
    )
    pdiff = jnp.where(jnp.abs(pdiff) <= 64 * jnp.finfo(jnp.float64).eps * scale, 0.0, pdiff)
    dsig = dp[xs, ys] / jnp.sum(dp[xs, ys], axis=2, keepdims=True)
    ptend = 0.5 * pdiff[:, :, None] * dsig  # UVRATIO = 0.5
    ptend = ptend * area  # back to face-flux units

    # (2) adjust u on interior rows, v on interior columns (intrdat.cpp:250-395)
    if periodic_x:
        # No edge in x: u closes what it can around the ring, v takes the ring mean.
        ring_mean = jnp.mean(ptend, axis=0, keepdims=True)
        uflux = uflux.at[:, ys].set(_sweep_ring(uflux[:, ys], ptend - ring_mean))
        vflux = vflux.at[xs, :].set(_sweep_out(vflux[xs, :], ptend + ring_mean, 1))
        ub = ub.at[0:nx, ys].set(_to_wind_ring(uflux[:, ys], dp[:, ys], xmsf[:, ys], dx, aw))
        ub = ub.at[nx].set(ub[0])
    else:
        uflux = uflux.at[:, ys].set(_sweep_out(uflux[:, ys], ptend, 0))
        vflux = vflux.at[xs, :].set(_sweep_out(vflux[xs, :], ptend, 1))
        ub = ub.at[1:nx, ys].set(_to_wind(uflux[:, ys], dp[:, ys], xmsf[:, ys], dx, 0, aw))
    vb = vb.at[xs, 1:ny].set(_to_wind(vflux[xs, :], dp[xs, :], xmsf[xs, :], dx, 1, aw))

    # (3) ADJW: continuity down from WB = 0 at the model top (intrdat.cpp:44-104),
    # with the fluxes recomputed from the adjusted winds, as the C does.
    uflux, u_w, u_e = x_faces(ub)
    vflux = _face_flux(vb, dp, xmsf, dx, 1, aw)
    hdivg = ((u_w - u_e) + (vflux[xs, :-1] - vflux[xs, 1:])) / area
    step = (dpdt[xs, ys] - hdivg) / psb[xs, ys, None]  # WB(K+1) - WB(K)
    faces = jnp.cumsum(step, axis=2)  # WB at faces 1..nz
    # Same rule as for PDIFF: a vertical flux at round-off level of the fluxes
    # it was integrated from is zero, so a face that should be still is.
    size = (
        jnp.abs(dpdt[xs, ys])
        + (jnp.abs(u_w) + jnp.abs(u_e) + jnp.abs(vflux[xs, :-1]) + jnp.abs(vflux[xs, 1:])) / area
    )
    tol = 64 * jnp.finfo(jnp.float64).eps * jnp.cumsum(size, axis=2)
    faces = jnp.where(jnp.abs(faces * psb[xs, ys, None]) <= tol, 0.0, faces)
    wb_in = jnp.concatenate([jnp.zeros_like(faces[:, :, :1]), faces[:, :, :-1]], axis=2)
    wb = jnp.zeros_like(dp).at[xs, ys].set(wb_in)

    out = AdvectionMet(ub=ub, vb=vb, wb=wb, dp=dp, psb=psb, xmsf=xmsf)
    if return_residual:
        residual = jnp.zeros((nx, ny), jnp.float64).at[xs, ys].set(faces[:, :, -1])
        return out, residual
    return out


# Jitted public entry. The computation is a fixed graph of array ops (no Python
# branching on array values), so it is compiled once per (shape, static args);
# run eagerly it costs ~1 s per call of op-by-op dispatch on a full domain.
# ``grid`` (a frozen, identity-hashed :class:`chem_grid.Grid`),
# ``return_residual``, ``area_weighted`` and ``periodic_x`` are static.
_adjust_winds_jit = jax.jit(
    _adjust_winds_impl, static_argnames=("grid", "return_residual", "area_weighted", "periodic_x")
)


def adjust_winds(
    met, grid, dpdt=None, *, return_residual=False, area_weighted=True, periodic_x=False
):
    return _adjust_winds_jit(
        met,
        grid,
        dpdt,
        return_residual=return_residual,
        area_weighted=area_weighted,
        periodic_x=periodic_x,
    )


adjust_winds.__doc__ = _adjust_winds_impl.__doc__
