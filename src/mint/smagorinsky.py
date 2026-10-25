"""Horizontal eddy diffusivity of WRF's 2-D Smagorinsky closure (``km_opt = 4``).

REAM, and therefore MINT, has no horizontal diffusion: horizontal mixing below the grid scale is
left to the numerical diffusion of the advection. WRF does compute a horizontal diffusivity, but
keeps it out of its history output (``XKHH`` is a restart-only field in the Registry). This
module recomputes it from the fields that are in the output, so that it can be inspected or used
by a horizontal diffusion operator. Nothing in :func:`mint.mint` calls it.

It is a port of WRF's ``smag2d_km`` and of the horizontal part of ``cal_deform_and_div``
(``dyn_em/module_diffusion_em.F``; identical in WRF 4.0 and the current ``master`` for the
scalar coefficient). For each cell:

    D11 = 2 m^2 (d(u/m)/dx - dz/dx * d(u/m)/dz),   D22 likewise in y,
    D12 = m^2 (d(u/m)/dy - dz/dy * ... + d(v/m)/dx - dz/dx * ...)   at the cell corners,
    def = sqrt( (D11 - D22)^2 / 4 + D12^2 ),       D12 averaged from the four corners,
    l   = dx / m,
    Km  = min(c_s^2 l^2 def, 10 l),                 Kh = Km / Pr,

with ``c_s = 0.25`` and ``Pr = 1/3`` (WRF's defaults), so ``Kh = 3 Km``. The ``dz/dx`` terms
evaluate the derivatives on surfaces of constant height rather than along the terrain-following
layers. With ``diff_opt = 2`` (both of our WRF runs) WRF then divides ``Km`` by a slope factor
``alpha = max(|grad z| dx / dz, 1)``, by ``alpha^2`` where the deformation exceeds
``max(10 / l, 1e-3)``, which damps the diffusion over steep terrain.

It applies only to WRF runs with ``KM_OPT = 4`` (the global attribute of the wrfout file) on a
conformal projection (``MAP_PROJ`` 1, 2 or 3, one map factor for x and y) with ``DX = DY``. With
``KM_OPT`` 2 (TKE) or 3 (3-D Smagorinsky) WRF's coefficient is a different formula, and with
``DAMP_OPT = 1`` WRF adds a diffusivity near the model top that is not included here.

Differences from WRF, all at the level of the input fields:

* MINT carries one map factor per cell (``MAPFAC_M``); the map factors on the ``u`` and ``v``
  faces are taken as the mean of the two cells (one cell at the domain edge). For WRF's Lambert
  grids the map factor is isotropic and smooth, so this changes the result by the change of the
  map factor over half a cell.
* The terrain slopes on the outermost faces of the array are set to zero, which is WRF's rule
  at the edge of its own domain. On a grid cropped from a WRF domain these faces are interior
  in WRF, so the outermost ring of cells differs from WRF; in MINT those cells are boundary
  cells and are never transported.
* The arithmetic is float64 where WRF's is float32.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

__all__ = ["C_S", "PRANDTL", "EtaWeights", "horizontal_diffusivity"]

C_S = 0.25  #: WRF's default Smagorinsky coefficient (namelist ``c_s``)
PRANDTL = 1.0 / 3.0  #: WRF's ``prandtl`` (module_model_constants), so Kh = 3 Km


class EtaWeights(NamedTuple):
    """WRF's weights from mass levels to the layer interfaces, as in the wrfout file.

    All are 1-D of length ``nz``, **surface first** as the file stores them (``FNM``, ``FNP``,
    ``DN``, ``DNW``; their first entries are unused), and ``cf1``, ``cf2``, ``cf3`` are scalars
    (``CF1``, ``CF2``, ``CF3``). They are needed only with ``z_w``.
    """

    fnm: object
    fnp: object
    cf1: float
    cf2: float
    cf3: float
    dn: object
    dnw: object


def _to_interfaces(p, eta):
    """Values at the ``nz + 1`` interfaces, surface first, from values at the ``nz`` mass levels
    (last axis, surface first), as WRF's ``hatavg``: interior interfaces weighted with ``fnm`` and
    ``fnp``, the surface extrapolated with ``cf1..cf3``, the top with ``cft1, cft2``.
    """
    nz = p.shape[-1]
    fnm = jnp.asarray(eta.fnm, p.dtype)
    fnp = jnp.asarray(eta.fnp, p.dtype)
    bottom = eta.cf1 * p[..., 0] + eta.cf2 * p[..., 1] + eta.cf3 * p[..., 2]
    inner = fnm[1:] * p[..., 1:] + fnp[1:] * p[..., :-1]
    cft2 = -0.5 * eta.dnw[nz - 1] / eta.dn[nz - 1]
    top = (1.0 - cft2) * p[..., nz - 1] + cft2 * p[..., nz - 2]
    return jnp.concatenate([bottom[..., None], inner, top[..., None]], axis=-1)


def _faces(m, axis):
    """Cell values ``(nx, ny)`` to the faces along ``axis``: the mean of the two cells, the edge
    cell at the domain edge.
    """
    m = jnp.moveaxis(m, axis, 0)
    out = jnp.concatenate([m[:1], 0.5 * (m[1:] + m[:-1]), m[-1:]], axis=0)
    return jnp.moveaxis(out, 0, axis)


def horizontal_diffusivity(
    ub,
    vb,
    xmsf,
    dx,
    *,
    z_w=None,
    eta=None,
    c_s=C_S,
    prandtl=PRANDTL,
    slope_reduction=True,
):
    """WRF's horizontal eddy diffusivity for scalars, ``XKHH``, from the winds of one record.

    Parameters
    ----------
    ub : ``(nx+1, ny, nz)``
        Wind normal to the ``x`` faces, m s-1, MINT's layout (``ub[i]`` is the face between cells
        ``i-1`` and ``i``; layer 0 is the model top), as in :class:`mint.AdvectionMet`. Use WRF's
        own ``U``, not the winds after :func:`mint.adjust_winds`.
    vb : ``(nx, ny+1, nz)``
        Wind normal to the ``y`` faces, m s-1.
    xmsf : ``(nx, ny)``
        Map factor of the cells (WRF ``MAPFAC_M``).
    dx : float
        Grid spacing, m (WRF ``DX``; ``DY`` is taken equal).
    z_w : ``(nx, ny, nz+1)``, optional
        Height of the layer interfaces above sea level, m, model top first (WRF
        ``(PH + PHB) / g`` with the vertical axis reversed; ``z_w[..., nz]`` is the terrain).
        With it, the derivatives are taken on surfaces of constant height and, with
        ``slope_reduction``, the result is reduced over steep terrain: WRF's ``diff_opt = 2``.
        Without it, the derivatives are taken along the model layers, which is the same over flat
        ground.
    eta : :class:`EtaWeights`
        Required with ``z_w``.
    c_s, prandtl : float
        WRF's ``c_s`` and Prandtl number.
    slope_reduction : bool
        With ``z_w``: apply WRF's ``diff_opt = 2`` slope factor. Default True.

    Returns
    -------
    ``(nx, ny, nz)``
        ``Kh`` in m2 s-1, MINT's layout. The momentum viscosity WRF uses is ``prandtl * Kh``.
    """
    u = jnp.asarray(ub, jnp.float64)[..., ::-1]  # surface first, as WRF
    v = jnp.asarray(vb, jnp.float64)[..., ::-1]
    m = jnp.asarray(xmsf, jnp.float64)
    nx, ny, nz = u.shape[0] - 1, u.shape[1], u.shape[2]
    if v.shape != (nx, ny + 1, nz) or m.shape != (nx, ny):
        raise ValueError(
            f"ub {u.shape}, vb {v.shape} and xmsf {m.shape} do not describe one grid of "
            f"({nx}, {ny}, {nz}) cells"
        )
    if nz < 3:
        raise ValueError(f"need at least 3 layers, got {nz}")
    terrain = z_w is not None
    if terrain:
        if eta is None:
            raise ValueError("z_w needs eta, WRF's interpolation weights to the interfaces")
        zw = jnp.asarray(z_w, jnp.float64)[..., ::-1]
        if zw.shape != (nx, ny, nz + 1):
            raise ValueError(f"z_w must have shape {(nx, ny, nz + 1)}, got {jnp.shape(z_w)}")
        rdzw = 1.0 / (zw[..., 1:] - zw[..., :-1])  # (nx, ny, nz)
        # slopes of the interfaces on the u and v faces, zero on the edge faces (WRF's rule)
        zx = jnp.pad((zw[1:] - zw[:-1]) / dx, ((1, 1), (0, 0), (0, 0)))  # (nx+1, ny, nz+1)
        zy = jnp.pad((zw[:, 1:] - zw[:, :-1]) / dx, ((0, 0), (1, 1), (0, 0)))  # (nx, ny+1, nz+1)

    m_u = _faces(m, 0)[..., None]  # (nx+1, ny, 1)
    m_v = _faces(m, 1)[..., None]  # (nx, ny+1, 1)
    mm = (m * m)[..., None]

    def corr(pair_mean, slope4, rdz):
        """``dz/dx * d(hat)/dz`` on the mass levels from the interface values of ``pair_mean``."""
        avg = _to_interfaces(pair_mean, eta)
        return (avg[..., 1:] - avg[..., :-1]) * slope4 * rdz

    # D11 and D22 at the cells
    hu = u / m_u
    hv = v / m_v
    dudx = (hu[1:] - hu[:-1]) / dx
    dvdy = (hv[:, 1:] - hv[:, :-1]) / dx
    if terrain:
        szx = 0.25 * (zx[:-1, :, :-1] + zx[1:, :, :-1] + zx[:-1, :, 1:] + zx[1:, :, 1:])
        szy = 0.25 * (zy[:, :-1, :-1] + zy[:, 1:, :-1] + zy[:, :-1, 1:] + zy[:, 1:, 1:])
        dudx = dudx - corr(0.5 * (hu[1:] + hu[:-1]), szx, rdzw)
        dvdy = dvdy - corr(0.5 * (hv[:, 1:] + hv[:, :-1]), szy, rdzw)
    d11 = 2.0 * mm * dudx
    d22 = 2.0 * mm * dvdy

    # D12 at the interior corners (i, j) = 1..nx-1, 1..ny-1, between cells i-1, i and j-1, j
    mm_c = 0.25 * (m_u[1:nx, :-1] + m_u[1:nx, 1:]) * (m_v[:-1, 1:ny] + m_v[1:, 1:ny])
    dudy = (hu[1:nx, 1:] - hu[1:nx, :-1]) / dx
    dvdx = (hv[1:, 1:ny] - hv[:-1, 1:ny]) / dx
    if terrain:
        rdz4 = 0.25 * (rdzw[1:, 1:] + rdzw[:-1, 1:] + rdzw[:-1, :-1] + rdzw[1:, :-1])
        czy = 0.25 * (zy[:-1, 1:ny, :-1] + zy[1:, 1:ny, :-1] + zy[:-1, 1:ny, 1:] + zy[1:, 1:ny, 1:])
        czx = 0.25 * (zx[1:nx, :-1, :-1] + zx[1:nx, 1:, :-1] + zx[1:nx, :-1, 1:] + zx[1:nx, 1:, 1:])
        dudy = dudy - corr(0.5 * (hu[1:nx, 1:] + hu[1:nx, :-1]), czy, rdz4)
        dvdx = dvdx - corr(0.5 * (hv[1:, 1:ny] + hv[:-1, 1:ny]), czx, rdz4)
    d12 = jnp.zeros((nx + 1, ny + 1, nz)).at[1:nx, 1:ny].set(mm_c * dudy + mm_c * dvdx)
    # the edge corners copy their neighbours, in WRF's order
    d12 = d12.at[0].set(d12[1])
    d12 = d12.at[:, 0].set(d12[:, 1])
    d12 = d12.at[nx].set(d12[nx - 1])
    d12 = d12.at[:, ny].set(d12[:, ny - 1])

    d12c = 0.25 * (d12[:-1, :-1] + d12[:-1, 1:] + d12[1:, :-1] + d12[1:, 1:])
    deform = jnp.sqrt(0.25 * (d11 - d22) ** 2 + d12c**2)
    mlen = (dx / m)[..., None]
    km = jnp.minimum(c_s * c_s * mlen * mlen * deform, 10.0 * mlen)
    if terrain and slope_reduction:
        tzx = (
            0.25
            * (
                jnp.abs(zx[:-1, :, :-1])
                + jnp.abs(zx[1:, :, :-1])
                + jnp.abs(zx[:-1, :, 1:])
                + jnp.abs(zx[1:, :, 1:])
            )
            * rdzw
            * mlen
        )
        tzy = (
            0.25
            * (
                jnp.abs(zy[:, :-1, :-1])
                + jnp.abs(zy[:, 1:, :-1])
                + jnp.abs(zy[:, :-1, 1:])
                + jnp.abs(zy[:, 1:, 1:])
            )
            * rdzw
            * mlen
        )
        alpha = jnp.maximum(jnp.sqrt(tzx * tzx + tzy * tzy), 1.0)
        limit = jnp.maximum(10.0 / mlen, 1.0e-3)
        km = jnp.where(deform > limit, km / (alpha * alpha), km / alpha)
    return (km / prandtl)[..., ::-1]
