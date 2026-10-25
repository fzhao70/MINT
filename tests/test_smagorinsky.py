"""``mint.horizontal_diffusivity`` against WRF's ``smag2d_km`` / ``cal_deform_and_div``.

There is no WRF output to compare with (``XKHH`` is a restart-only field), so the reference is a
loop-by-loop transcription of the Fortran (``dyn_em/module_diffusion_em.F``) in WRF's own index
order, 1-based, surface first, on a random grid with terrain and a varying map factor; plus
analytic cases.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import mint
from mint.smagorinsky import C_S, PRANDTL, EtaWeights

DX = 36000.0


def eta_levels(nz):
    """WRF's vertical weights for ``nz`` layers, as ``module_initialize_*`` sets them; arrays
    1-based in index 1..nz (index 0 unused), like the Fortran.
    """
    znw = np.linspace(1.0, 0.0, nz + 1) ** 1.4  # surface 1, top 0, thin layers at the bottom
    dnw = np.zeros(nz + 2)
    dn = np.zeros(nz + 2)
    fnp = np.zeros(nz + 2)
    fnm = np.zeros(nz + 2)
    for k in range(1, nz + 1):
        dnw[k] = znw[k] - znw[k - 1]  # znw is 0-based here: znw(k+1) - znw(k)
    for k in range(2, nz + 1):
        dn[k] = 0.5 * (dnw[k] + dnw[k - 1])
        fnp[k] = 0.5 * dnw[k] / dn[k]
        fnm[k] = 0.5 * dnw[k - 1] / dn[k]
    cof1 = (2.0 * dn[2] + dn[3]) / (dn[2] + dn[3]) * dnw[1] / dn[2]
    cof2 = dn[2] / (dn[2] + dn[3]) * dnw[1] / dn[3]
    cf1, cf2, cf3 = fnp[2] + cof1, fnm[2] - cof1 - cof2, cof2
    return dict(fnm=fnm, fnp=fnp, dn=dn, dnw=dnw, cf1=cf1, cf2=cf2, cf3=cf3)


def wrf_xkhh(u, v, msft, msfu, msfv, z_at_w, w, dx, c_s=C_S, pr=PRANDTL, diff_opt=2):
    """The Fortran, transcribed. Arrays are 1-based in every index (index 0 unused):
    u (nx+1, nz, ny), v (nx, nz, ny+1), z_at_w (nx, nz+1, ny), map factors on their points.
    Returns xkhh (nx, nz, ny) on the cells WRF computes with specified boundaries.
    """
    nx, ny, nz = msft.shape[0] - 2, msft.shape[1] - 2, u.shape[1] - 2  # arrays padded by 1
    ide, jde, kte = nx + 1, ny + 1, nz + 1
    ktf = nz
    rdx = rdy = 1.0 / dx
    fnm, fnp, dn, dnw = w["fnm"], w["fnp"], w["dn"], w["dnw"]
    cf1, cf2, cf3 = w["cf1"], w["cf2"], w["cf3"]
    ktes1, ktes2 = kte - 1, kte - 2
    cft2 = -0.5 * dnw[ktes1] / dn[ktes1]
    cft1 = 1.0 - cft2

    def arr(*shape):
        return np.zeros(tuple(s + 2 for s in shape))

    rdzw = arr(nx, nz, ny)
    for j in range(1, ny + 1):
        for k in range(1, ktf + 1):
            for i in range(1, nx + 1):
                rdzw[i, k, j] = 1.0 / (z_at_w[i, k + 1, j] - z_at_w[i, k, j])
    zx = arr(nx + 1, nz + 1, ny)
    zy = arr(nx, nz + 1, ny + 1)
    for j in range(1, ny + 1):
        for k in range(1, kte + 1):
            for i in range(2, nx + 1):
                zx[i, k, j] = rdx * (z_at_w[i, k, j] - z_at_w[i - 1, k, j])
    for j in range(2, ny + 1):
        for k in range(1, kte + 1):
            for i in range(1, nx + 1):
                zy[i, k, j] = rdy * (z_at_w[i, k, j] - z_at_w[i, k, j - 1])
    # b.c.: zx(ids) = zx(ide) = 0, zy likewise (already zero)

    d11, d22 = arr(nx, nz, ny), arr(nx, nz, ny)
    d12 = arr(nx + 1, nz, ny + 1)
    hat = arr(nx + 1, nz, ny + 1)
    hatavg = arr(nx + 1, nz + 1, ny + 1)
    tmp1 = arr(nx + 1, nz, ny + 1)

    def extrap(i, j, a, b):
        """Set WRF's hatavg at the surface and the top from hat at (a) and (b), (i, j) pairs."""
        (ia, ja), (ib, jb) = a, b
        hatavg[i, 1, j] = 0.5 * (
            cf1 * hat[ia, 1, ja]
            + cf2 * hat[ia, 2, ja]
            + cf3 * hat[ia, 3, ja]
            + cf1 * hat[ib, 1, jb]
            + cf2 * hat[ib, 2, jb]
            + cf3 * hat[ib, 3, jb]
        )
        hatavg[i, kte, j] = 0.5 * (
            cft1 * (hat[ia, ktes1, ja] + hat[ib, ktes1, jb])
            + cft2 * (hat[ia, ktes2, ja] + hat[ib, ktes2, jb])
        )

    # du/dx
    for j in range(1, ny + 1):
        for k in range(1, ktf + 1):
            for i in range(1, nx + 2):
                hat[i, k, j] = u[i, k, j] / msfu[i, j]
    for j in range(1, ny + 1):
        for k in range(2, ktf + 1):
            for i in range(1, nx + 1):
                hatavg[i, k, j] = 0.5 * (
                    fnm[k] * (hat[i, k, j] + hat[i + 1, k, j])
                    + fnp[k] * (hat[i, k - 1, j] + hat[i + 1, k - 1, j])
                )
        for i in range(1, nx + 1):
            extrap(i, j, (i, j), (i + 1, j))
    for j in range(1, ny + 1):
        for k in range(1, ktf + 1):
            for i in range(1, nx + 1):
                tmpzx = 0.25 * (
                    zx[i, k, j] + zx[i + 1, k, j] + zx[i, k + 1, j] + zx[i + 1, k + 1, j]
                )
                t = (hatavg[i, k + 1, j] - hatavg[i, k, j]) * tmpzx * rdzw[i, k, j]
                mm = msft[i, j] * msft[i, j]
                d11[i, k, j] = 2.0 * mm * (rdx * (hat[i + 1, k, j] - hat[i, k, j]) - t)
    # dv/dy
    hat[:] = 0.0
    hatavg[:] = 0.0
    for j in range(1, ny + 2):
        for k in range(1, ktf + 1):
            for i in range(1, nx + 1):
                hat[i, k, j] = v[i, k, j] / msfv[i, j]
    for j in range(1, ny + 1):
        for k in range(2, ktf + 1):
            for i in range(1, nx + 1):
                hatavg[i, k, j] = 0.5 * (
                    fnm[k] * (hat[i, k, j] + hat[i, k, j + 1])
                    + fnp[k] * (hat[i, k - 1, j] + hat[i, k - 1, j + 1])
                )
        for i in range(1, nx + 1):
            extrap(i, j, (i, j), (i, j + 1))
    for j in range(1, ny + 1):
        for k in range(1, ktf + 1):
            for i in range(1, nx + 1):
                tmpzy = 0.25 * (
                    zy[i, k, j] + zy[i, k, j + 1] + zy[i, k + 1, j] + zy[i, k + 1, j + 1]
                )
                t = (hatavg[i, k + 1, j] - hatavg[i, k, j]) * tmpzy * rdzw[i, k, j]
                mm = msft[i, j] * msft[i, j]
                d22[i, k, j] = 2.0 * mm * (rdy * (hat[i, k, j + 1] - hat[i, k, j]) - t)

    # defor12 at vorticity points, specified boundaries: i = 2..nx, j = 2..ny
    i_start, i_end, j_start, j_end = 2, ide - 1, 2, jde - 1
    mmc = arr(nx + 1, 0, ny + 1)[:, 0, :]
    for j in range(j_start, j_end + 1):
        for i in range(i_start, i_end + 1):
            mmc[i, j] = 0.25 * (msfu[i, j - 1] + msfu[i, j]) * (msfv[i - 1, j] + msfv[i, j])
    hat[:] = 0.0
    hatavg[:] = 0.0
    for j in range(j_start - 1, j_end + 1):
        for k in range(1, ktf + 1):
            for i in range(i_start, i_end + 1):
                hat[i, k, j] = u[i, k, j] / msfu[i, j]
    for j in range(j_start, j_end + 1):
        for k in range(2, ktf + 1):
            for i in range(i_start, i_end + 1):
                hatavg[i, k, j] = 0.5 * (
                    fnm[k] * (hat[i, k, j - 1] + hat[i, k, j])
                    + fnp[k] * (hat[i, k - 1, j - 1] + hat[i, k - 1, j])
                )
        for i in range(i_start, i_end + 1):
            extrap(i, j, (i, j - 1), (i, j))
    for j in range(j_start, j_end + 1):
        for k in range(1, ktf + 1):
            for i in range(i_start, i_end + 1):
                tmpzy = 0.25 * (
                    zy[i - 1, k, j] + zy[i, k, j] + zy[i - 1, k + 1, j] + zy[i, k + 1, j]
                )
                tmp1[i, k, j] = (
                    (hatavg[i, k + 1, j] - hatavg[i, k, j])
                    * 0.25
                    * tmpzy
                    * (
                        rdzw[i, k, j]
                        + rdzw[i - 1, k, j]
                        + rdzw[i - 1, k, j - 1]
                        + rdzw[i, k, j - 1]
                    )
                )
                d12[i, k, j] = mmc[i, j] * (rdy * (hat[i, k, j] - hat[i, k, j - 1]) - tmp1[i, k, j])
    hat[:] = 0.0
    hatavg[:] = 0.0
    for j in range(j_start, j_end + 1):
        for k in range(1, ktf + 1):
            for i in range(i_start - 1, i_end + 1):
                hat[i, k, j] = v[i, k, j] / msfv[i, j]
    for j in range(j_start, j_end + 1):
        for k in range(2, ktf + 1):
            for i in range(i_start, i_end + 1):
                hatavg[i, k, j] = 0.5 * (
                    fnm[k] * (hat[i - 1, k, j] + hat[i, k, j])
                    + fnp[k] * (hat[i - 1, k - 1, j] + hat[i, k - 1, j])
                )
        for i in range(i_start, i_end + 1):
            extrap(i, j, (i, j), (i - 1, j))
    for j in range(j_start, j_end + 1):
        for k in range(1, ktf + 1):
            for i in range(i_start, i_end + 1):
                tmpzx = 0.25 * (
                    zx[i, k, j - 1] + zx[i, k, j] + zx[i, k + 1, j - 1] + zx[i, k + 1, j]
                )
                tmp1[i, k, j] = (
                    (hatavg[i, k + 1, j] - hatavg[i, k, j])
                    * 0.25
                    * tmpzx
                    * (
                        rdzw[i, k, j]
                        + rdzw[i, k, j - 1]
                        + rdzw[i - 1, k, j - 1]
                        + rdzw[i - 1, k, j]
                    )
                )
                d12[i, k, j] += mmc[i, j] * (
                    rdx * (hat[i, k, j] - hat[i - 1, k, j]) - tmp1[i, k, j]
                )
    for k in range(1, kte):
        for j in range(1, jde + 1):
            d12[1, k, j] = d12[2, k, j]
        for i in range(1, ide + 1):
            d12[i, k, 1] = d12[i, k, 2]
        for j in range(1, jde + 1):
            d12[ide, k, j] = d12[ide - 1, k, j]
        for i in range(1, ide + 1):
            d12[i, k, jde] = d12[i, k, jde - 1]

    # smag2d_km, specified boundaries: i = 2..nx-1, j = 2..ny-1
    xkhh = arr(nx, nz, ny)
    for j in range(2, ny):
        for k in range(1, ktf + 1):
            for i in range(2, nx):
                def2 = 0.25 * (d11[i, k, j] - d22[i, k, j]) ** 2
                tmp = 0.25 * (
                    d12[i, k, j] + d12[i, k, j + 1] + d12[i + 1, k, j] + d12[i + 1, k, j + 1]
                )
                def2 += tmp * tmp
                mlen_h = np.sqrt(dx / msft[i, j] * dx / msft[i, j])
                tmp = np.sqrt(def2)
                xkmh = min(c_s * c_s * mlen_h * mlen_h * tmp, 10.0 * mlen_h)
                if diff_opt == 2:
                    dxm = dym = dx / msft[i, j]
                    tzx = (
                        0.25
                        * (
                            abs(zx[i, k, j])
                            + abs(zx[i + 1, k, j])
                            + abs(zx[i, k + 1, j])
                            + abs(zx[i + 1, k + 1, j])
                        )
                        * rdzw[i, k, j]
                        * dxm
                    )
                    tzy = (
                        0.25
                        * (
                            abs(zy[i, k, j])
                            + abs(zy[i, k, j + 1])
                            + abs(zy[i, k + 1, j])
                            + abs(zy[i, k + 1, j + 1])
                        )
                        * rdzw[i, k, j]
                        * dym
                    )
                    alpha = max(np.sqrt(tzx * tzx + tzy * tzy), 1.0)
                    def_limit = max(10.0 / mlen_h, 1.0e-3)
                    xkmh = xkmh / (alpha * alpha) if tmp > def_limit else xkmh / alpha
                xkhh[i, k, j] = xkmh / pr
    return xkhh


def make_case(nx=7, ny=6, nz=5, seed=1, slope=1.0):
    rng = np.random.default_rng(seed)
    ub = rng.normal(0.0, 8.0, (nx + 1, ny, nz))
    vb = rng.normal(0.0, 8.0, (nx, ny + 1, nz))
    m = 1.0 + 0.05 * rng.random((nx, ny))
    terrain = slope * 2500.0 * rng.random((nx, ny))
    thick = np.linspace(60.0, 2500.0, nz)[None, None, :] * (1 + 0.2 * rng.random((nx, ny, nz)))
    z_sfc_first = terrain[..., None] + np.concatenate(
        [np.zeros((nx, ny, 1)), np.cumsum(thick, axis=-1)], axis=-1
    )
    z_w = z_sfc_first[..., ::-1]  # MINT order: top first
    return ub, vb, m, z_w


def eta_weights(w, nz):
    """The file's arrays (0-based, surface first) from the 1-based Fortran ones."""
    return EtaWeights(
        fnm=w["fnm"][1 : nz + 1],
        fnp=w["fnp"][1 : nz + 1],
        cf1=w["cf1"],
        cf2=w["cf2"],
        cf3=w["cf3"],
        dn=w["dn"][1 : nz + 1],
        dnw=w["dnw"][1 : nz + 1],
    )


def to_wrf(ub, vb, m, z_w):
    """MINT-order inputs to the 1-based (i, k, j), surface-first arrays of the transcription."""

    def one(a):
        a = np.moveaxis(np.asarray(a)[..., ::-1], 2, 1)  # (x, k, y), surface first
        return np.pad(a, ((1, 1), (1, 1), (1, 1)))

    def two(a):
        return np.pad(np.asarray(a), ((1, 1), (1, 1)))

    m_u = np.concatenate([m[:1], 0.5 * (m[1:] + m[:-1]), m[-1:]], axis=0)
    m_v = np.concatenate([m[:, :1], 0.5 * (m[:, 1:] + m[:, :-1]), m[:, -1:]], axis=1)
    return one(ub), one(vb), two(m), two(m_u), two(m_v), one(z_w)


@pytest.mark.parametrize("slope_reduction", [True, False])
def test_matches_the_fortran_with_terrain(slope_reduction):
    nz = 5
    ub, vb, m, z_w = make_case(nz=nz)
    w = eta_levels(nz)
    ref = wrf_xkhh(*to_wrf(ub, vb, m, z_w), w, DX, diff_opt=2 if slope_reduction else 1)
    got = np.asarray(
        mint.horizontal_diffusivity(
            ub, vb, m, DX, z_w=z_w, eta=eta_weights(w, nz), slope_reduction=slope_reduction
        )
    )
    ref_mint = np.moveaxis(ref[1:-1, 1:-1, 1:-1], 1, 2)[..., ::-1]  # (x, y, k), top first
    inner = (slice(1, -1), slice(1, -1))  # the cells WRF computes with specified boundaries
    assert np.all(ref_mint[inner] > 0)
    np.testing.assert_allclose(got[inner], ref_mint[inner], rtol=1e-12)
    if slope_reduction:  # the terrain is steep: the slope factor acts somewhere
        flat = np.asarray(
            mint.horizontal_diffusivity(
                ub, vb, m, DX, z_w=z_w, eta=eta_weights(w, nz), slope_reduction=False
            )
        )
        assert np.any(got[inner] < 0.5 * flat[inner])


def test_flat_interfaces_equal_no_terrain():
    nz = 5
    ub, vb, m, z_w = make_case(nz=nz, slope=0.0)
    z_w = np.broadcast_to(z_w[:1, :1], z_w.shape)  # level interfaces: no slope anywhere
    with_z = mint.horizontal_diffusivity(
        ub, vb, m, DX, z_w=z_w, eta=eta_weights(eta_levels(nz), nz)
    )
    without = mint.horizontal_diffusivity(ub, vb, m, DX)
    np.testing.assert_allclose(with_z, without, rtol=1e-13)


def grid_winds(nx, ny, nz, fu, fv):
    """Face winds from functions of the face positions x, y in metres."""
    xf, yc = np.meshgrid(np.arange(nx + 1) * DX, (np.arange(ny) + 0.5) * DX, indexing="ij")
    xc, yf = np.meshgrid((np.arange(nx) + 0.5) * DX, np.arange(ny + 1) * DX, indexing="ij")
    ub = np.repeat(fu(xf, yc)[..., None], nz, axis=-1)
    vb = np.repeat(fv(xc, yf)[..., None], nz, axis=-1)
    return ub, vb


@pytest.mark.parametrize(
    "fu, fv, deform",
    [
        (lambda x, y: 1e-5 * x, lambda x, y: 0 * x, 1e-5),  # stretching: D11 = 2a, def = a
        (lambda x, y: 1e-5 * x, lambda x, y: -1e-5 * y, 2e-5),  # pure strain: def = 2a
        (lambda x, y: 2e-5 * y, lambda x, y: 0 * x, 2e-5),  # shear: D12 = b, def = b
        (lambda x, y: 5.0 + 0 * x, lambda x, y: -3.0 + 0 * y, 0.0),  # uniform wind
    ],
)
def test_analytic_deformation(fu, fv, deform):
    nx, ny, nz = 8, 7, 4
    ub, vb = grid_winds(nx, ny, nz, fu, fv)
    kh = np.asarray(mint.horizontal_diffusivity(ub, vb, np.ones((nx, ny)), DX))
    expect = C_S**2 * DX**2 * deform / PRANDTL  # 2430 m2/s for def = 1e-5
    np.testing.assert_allclose(kh[1:-1, 1:-1], expect, rtol=1e-10, atol=1e-9)


def test_map_factor_shortens_the_length_and_steepens_the_gradient():
    nx, ny, nz = 8, 7, 3
    ub, vb = grid_winds(nx, ny, nz, lambda x, y: 2e-5 * y, lambda x, y: 0 * x)
    m = 1.2
    kh1 = np.asarray(mint.horizontal_diffusivity(ub, vb, np.ones((nx, ny)), DX))
    km = np.asarray(mint.horizontal_diffusivity(ub, vb, np.full((nx, ny), m), DX))
    # the derivative grows by m (m^2 on u/m), the length shrinks by m: Kh scales with 1/m
    np.testing.assert_allclose(km[1:-1, 1:-1], kh1[1:-1, 1:-1] / m, rtol=1e-12)


def test_the_cap_of_ten_lengths():
    nx, ny, nz = 6, 6, 3
    ub, vb = grid_winds(nx, ny, nz, lambda x, y: 1.0 * y, lambda x, y: 0 * x)  # huge shear
    kh = np.asarray(mint.horizontal_diffusivity(ub, vb, np.ones((nx, ny)), DX))
    np.testing.assert_allclose(kh[1:-1, 1:-1], 10.0 * DX / PRANDTL, rtol=1e-12)


def test_jit_and_errors():
    nz = 4
    ub, vb, m, z_w = make_case(nz=nz)
    eta = eta_weights(eta_levels(nz), nz)
    f = jax.jit(lambda u, v, mm, z: mint.horizontal_diffusivity(u, v, mm, DX, z_w=z, eta=eta))
    np.testing.assert_allclose(
        f(ub, vb, m, z_w), mint.horizontal_diffusivity(ub, vb, m, DX, z_w=z_w, eta=eta), rtol=1e-13
    )
    with pytest.raises(ValueError, match="needs eta"):
        mint.horizontal_diffusivity(ub, vb, m, DX, z_w=z_w)
    with pytest.raises(ValueError, match="one grid"):
        mint.horizontal_diffusivity(ub, vb[:, :-1], m, DX)
    with pytest.raises(ValueError, match="z_w must have shape"):
        mint.horizontal_diffusivity(ub, vb, m, DX, z_w=z_w[..., 1:], eta=eta)
