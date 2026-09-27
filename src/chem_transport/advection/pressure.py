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
"""

from __future__ import annotations

import jax.numpy as jnp

__all__ = ["pressure_pre_update"]


def pressure_pre_update(met, grid, dt):
    """Return ``(tpsx, tpsy, tpsz)``, each ``(nx, ny, nz)``.

    Parameters
    ----------
    met : :class:`~chem_transport.grid.AdvectionMet`
    grid : :class:`~chem_transport.grid.Grid`
    dt : scalar
    """
    nx, ny, nz = grid.shape
    dp = jnp.asarray(met.dp)
    ub, vb, wb = jnp.asarray(met.ub), jnp.asarray(met.vb), jnp.asarray(met.wb)
    psb, xmsf = jnp.asarray(met.psb), jnp.asarray(met.xmsf)

    # DXX(I) = DX/XMSF(I,J) and DYY(J) = DX/XMSF(I,J) are the same field; only
    # the axis they vary along differs at the call site.
    dxy = (grid.dx / xmsf)[:, :, None]  # (nx, ny, 1)

    # --- x: TPSX over interior x, interior y, all layers (advection.cpp:474)
    dpds_r = jnp.where(ub[2:nx, :, :] > 0, dp[1:-1] / dxy[1:-1], dp[2:nx] / dxy[2:nx])
    dpds_l = jnp.where(ub[1:-2, :, :] > 0, dp[0:-2] / dxy[0:-2], dp[1:-1] / dxy[1:-1])
    tpsx_in = dp[1:-1] - dt * (ub[2:nx] * dpds_r - ub[1:-2] * dpds_l)
    tpsx = jnp.zeros_like(dp).at[1:-1, 1:-1, :].set(tpsx_in[:, 1:-1, :])

    # --- y: base is TPSX, fluxes from DP (advection.cpp:502)
    dpds_r = jnp.where(
        vb[:, 2:ny, :] > 0, dp[:, 1:-1] / dxy[:, 1:-1], dp[:, 2:ny] / dxy[:, 2:ny]
    )
    dpds_l = jnp.where(
        vb[:, 1:-2, :] > 0, dp[:, 0:-2] / dxy[:, 0:-2], dp[:, 1:-1] / dxy[:, 1:-1]
    )
    tpsy_in = tpsx[:, 1:-1] - dt * (vb[:, 2:ny] * dpds_r - vb[:, 1:-2] * dpds_l)
    tpsy = jnp.zeros_like(dp).at[1:-1, 1:-1, :].set(tpsy_in[1:-1, :, :])

    # --- z: W = -WB with a zero face below the bottom layer, and the flux is
    # just W*PSB, so the divergence is (W[k+1] - W[k])*PSB (advection.cpp:525).
    w = jnp.concatenate([-wb, jnp.zeros_like(wb[:, :, :1])], axis=2)  # (nx, ny, nz+1)
    tpsz_in = tpsy - dt * (w[:, :, 1 : nz + 1] - w[:, :, 0:nz]) * psb[:, :, None]
    tpsz = jnp.zeros_like(dp).at[1:-1, 1:-1, :].set(tpsz_in[1:-1, 1:-1, :])

    return tpsx, tpsy, tpsz
