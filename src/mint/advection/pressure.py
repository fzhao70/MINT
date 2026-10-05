"""Tracer-independent pressure pre-update (``advection.cpp:474-540``).

Before advecting any tracer, REAM advects the layer pressure thickness ``DP``
itself with a plain first-order upwind scheme, once per direction, producing
``TPSX`` (after x), ``TPSY`` (after y) and ``TPSZ`` (after z). Each 1-D tracer
sweep then takes ``PS0`` = the pressure after the *previous* direction and
``PS1`` = the pressure after its own, which is what makes the split sequence
mass-consistent: the tracer sees exactly the air-mass change its own sweep
implies.

This is pure stencil work with no recurrence, so it vectorises directly. It is
computed once per step and reused for all tracers.

Three things to preserve:

1. **The flux terms are built from the original ``DP``, not from the
   partially-updated pressure.** Only the *base* accumulates:
   ``TPSY = TPSX - dt*(flux built from DP)``. So this is not a proper
   sequential operator split of the continuity equation, and the port must not
   "fix" it.
2. **Each array is written on a sub-range only** and keeps the C's zero
   initialisation elsewhere: ``TPSX``/``TPSY`` over the interior of x and y,
   ``TPSZ`` over the interior of x and y for all layers. Those zeros are never
   read -- the sweeps only index ``PS0``/``PS1`` on the interior -- but they
   are reproduced so that any future code that does read them sees what REAM
   sees.
3. **The upwind test is strict** (``> 0``), unlike ``ADVECT1D``'s ``>= 0``.

**Map-factor weighting: corrected by default (a deliberate deviation).** REAM
updates ``DP`` with ``u*DP_donor/DXX_donor`` per face and no cell-area
weighting (``advection.cpp:483-499``), but its own Walcek kernel moves tracer
with the area-weighted flux ``u*dt*DP_donor*DX0_donor`` divided by the receiving
cell's area ``DX0**2`` (``DX0 = DX/XMSF``). The two agree only where ``XMSF`` is
the same in both cells; elsewhere they differ by ``(DX0_donor/DX0_i)**2 ~ 1 +
2*dln(XMSF)``, so a uniform tracer does not stay uniform and ``ALPHA`` rescales
each line to the wrong total. On the China 36 km Lambert grid (``XMSF``
0.991-1.065) that is a -1.3e-5 bias per 100 s sub-step and a ~2% loss of a
well-mixed tracer in a week. With ``area_weighted=True`` (the default) this
update uses the kernel's own flux, ``TPSX_i = DP_i - dt*(G_out - G_in)/DX0_i**2``
with ``G = u*DP_donor*DX0_donor``, and a uniform field is kept to round-off.
``area_weighted=False`` reproduces REAM exactly. Both are identical for a
constant ``XMSF``.
"""

from __future__ import annotations

import jax.numpy as jnp

__all__ = ["pressure_pre_update"]


def pressure_pre_update(met, grid, dt, *, area_weighted=True, periodic_x=False):
    """Return ``(tpsx, tpsy, tpsz)``, each ``(nx, ny, nz)``.

    Parameters
    ----------
    met : :class:`~mint.grid.AdvectionMet`
    grid : :class:`chem_grid.Grid`
    dt : scalar
    area_weighted : bool
        ``True`` (default): the map-factor-consistent update matching the
        Walcek kernel (module docstring). ``False``: REAM's own ``TPSX``/``TPSY``.
    periodic_x : bool
        ``False`` (default): REAM's domain. ``True``: ``x`` is a ring, column ``nx-1`` beside
        column ``0``; the three fields are then written on **every** ``x`` (and the interior
        of ``y`` as before), ``ub[0]`` is the face between columns ``nx-1`` and ``0`` and
        ``ub[nx]`` is not read. See :func:`~mint.mint`.
    """
    nx, ny, nz = grid.shape
    dp = jnp.asarray(met.dp)
    ub, vb, wb = jnp.asarray(met.ub), jnp.asarray(met.vb), jnp.asarray(met.wb)
    psb, xmsf = jnp.asarray(met.psb), jnp.asarray(met.xmsf)

    # DXX(I) = DX/XMSF(I,J) and DYY(J) = DX/XMSF(I,J) are the same field; only
    # the axis they vary along differs at the call site.
    dxy = (grid.dx / xmsf)[:, :, None]  # (nx, ny, 1)
    # Donor weight on DP, and the receiving cell's divisor. REAM: DP/DXX, no
    # divisor. Area-weighted (the kernel's own flux): DP*DX0, divided by DX0**2.
    # REAM's branch keeps its exact division (not a reciprocal multiply) so it
    # stays bit-identical to advection.cpp; dividing by ones is exact.
    don = (lambda d, x: d * x) if area_weighted else (lambda d, x: d / x)
    area = dxy * dxy if area_weighted else jnp.ones_like(dxy)

    # The x range the fields are written on: REAM's interior, or the whole ring.
    xs = slice(None) if periodic_x else slice(1, -1)

    # --- x: TPSX over interior x, interior y, all layers (advection.cpp:474)
    if periodic_x:
        # Face i lies between cells i-1 and i; face 0 is the seam, with cell nx-1 on its left.
        u = ub[:nx]
        donor = don(dp, jnp.broadcast_to(dxy, dp.shape))
        g_in = u * jnp.where(u > 0, jnp.roll(donor, 1, axis=0), donor)
        tpsx_all = dp - dt * (jnp.roll(g_in, -1, axis=0) - g_in) / area
        tpsx = jnp.zeros_like(dp).at[:, 1:-1, :].set(tpsx_all[:, 1:-1, :])
    else:
        dpds_r = jnp.where(ub[2:nx, :, :] > 0, don(dp[1:-1], dxy[1:-1]), don(dp[2:nx], dxy[2:nx]))
        dpds_l = jnp.where(ub[1:-2, :, :] > 0, don(dp[0:-2], dxy[0:-2]), don(dp[1:-1], dxy[1:-1]))
        tpsx_in = dp[1:-1] - dt * (ub[2:nx] * dpds_r - ub[1:-2] * dpds_l) / area[1:-1]
        tpsx = jnp.zeros_like(dp).at[1:-1, 1:-1, :].set(tpsx_in[:, 1:-1, :])

    # --- y: base is TPSX, fluxes from DP (advection.cpp:502)
    dpds_r = jnp.where(
        vb[:, 2:ny, :] > 0, don(dp[:, 1:-1], dxy[:, 1:-1]), don(dp[:, 2:ny], dxy[:, 2:ny])
    )
    dpds_l = jnp.where(
        vb[:, 1:-2, :] > 0, don(dp[:, 0:-2], dxy[:, 0:-2]), don(dp[:, 1:-1], dxy[:, 1:-1])
    )
    tpsy_in = tpsx[:, 1:-1] - dt * (vb[:, 2:ny] * dpds_r - vb[:, 1:-2] * dpds_l) / area[:, 1:-1]
    tpsy = jnp.zeros_like(dp).at[xs, 1:-1, :].set(tpsy_in[xs, :, :])

    # --- z: W = -WB with a zero face below the bottom layer, and the flux is
    # just W*PSB, so the divergence is (W[k+1] - W[k])*PSB (advection.cpp:525).
    w = jnp.concatenate([-wb, jnp.zeros_like(wb[:, :, :1])], axis=2)  # (nx, ny, nz+1)
    tpsz_in = tpsy - dt * (w[:, :, 1 : nz + 1] - w[:, :, 0:nz]) * psb[:, :, None]
    tpsz = jnp.zeros_like(dp).at[xs, 1:-1, :].set(tpsz_in[xs, 1:-1, :])

    return tpsx, tpsy, tpsz
