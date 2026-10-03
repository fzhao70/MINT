"""Literal sequential transcription of REAM's ``_REAM::ADVECT`` (the 3-D
Walcek driver), in numpy float32.

This is a **debugging oracle**, not part of the package. It exists to give the
JAX 3-D advection driver something to check itself against at the same
granularity the two 1-D kernels already enjoy via ``seq_reference.py``:
``ADVECT`` calls ``ADVECT1D``/``VADVCT`` once per grid line and stitches the
results together with pressure bookkeeping and a mass-conserving ``ALPHA``
rescale, and *that* bookkeeping is exactly the part a batched JAX
implementation is most likely to get subtly wrong (which axis owns which
sub-range, which pressure snapshot a given sweep reads, which array is zeroed
vs. left stale). ``advect_seq`` below reproduces that bookkeeping with plain
Python loops, calling the already-validated ``advect1d_seq``/``vadvct_seq``
for the 1-D physics itself, and rounds every intermediate through
``np.float32`` at the same points the C++ assigns to a ``float``.

Source: ``REAM/advection.cpp``, function ``_REAM::ADVECT`` (line 312 to EOF).
Line numbers below refer to that file.

Quirks preserved on purpose (do not "fix" these -- they are in the C++):

1. (advection.cpp:459, :296) There are TWO different ``DX2``. The member
   ``DX2`` used here for ``P2M = DX2*100/9.8`` is a scalar equal to ``DX**2``;
   the ``DX2(I)`` local array inside ``ADVECT1D`` (advection.cpp:58) is
   ``DX0(I)**2`` and is unrelated. We compute ``p2m = dx*dx*100.0/9.8``
   directly from the ``dx`` argument (see "Ambiguity" below).
2. (advection.cpp:392 vs. advect1d's internal 9.81) ``P2M`` uses ``g = 9.8``,
   while the flux unit conversion inside ``ADVECT1D`` uses ``9.81``
   (``advect1d_seq`` already reproduces that). Real inconsistency, kept.
3. Loop ranges are not uniform: the X sweep is ``K=KBx..KE``
   (advection.cpp:558), the Y sweep is ``K=KBx..KX`` (advection.cpp:612,
   numerically identical to KE since ``KE=KX`` is set at advection.cpp:457,
   but written with the distinct bound to match the source), and the Z-sweep
   mass/ALPHA sums run ``K=KB1..KE`` (advection.cpp:718) while the final Q
   write runs the *different* range ``K=2..KX`` unconditionally
   (advection.cpp:728), independent of ``KB1``.
4. TPSX/TPSY (advection.cpp:499, :527) use the *original* ``DP`` for the
   per-face upwind pressure-flux terms, while the running base
   (``PSX0``/``PSY0``) for TPSY is the *already-updated* ``TPSX``. TPSZ uses
   ``TPSY`` as its base (advection.cpp:541/546) -- each sweep's pressure
   pre-update reads the previous sweep's updated pressure but rebuilds its own
   face fluxes from the arrays given to it (UB/VB from ``DP``, W from
   ``PSB``), never from a partially-updated pressure field.
5. TPSX/TPSY/TPSZ are only written on the interior sub-ranges
   (I/J = 2..IM/JM); elsewhere they keep C's zero-initialization
   (``fvec3`` default-constructs to 0). We use ``np.zeros`` and only write the
   sub-ranges -- never backfill.
6. Sweep order X, then Y, then Z (advection.cpp:558, :612, :676), each reading
   the ``Q`` array already mutated in place by the previous sweep.
7. ``ALPHA``/``CMS0``/``CMS1`` are accumulated with explicit float32 rounding
   at each ``+`` and ``*``/``/``, matching the C's ``float`` accumulator.
   Critically, the X/Y sweeps apply ``P2M`` and ``/pow2(XMSF)`` *inside* each
   term of the CMS0/CMS1 sum (advection.cpp:593-594, :647-648), while the Z
   sweep accumulates the raw ``PSZ*Q*FMWL`` sum first and only multiplies by
   ``P2M/pow2(XMSF)`` *once*, after the loop (advection.cpp:718-723). This is
   a second real asymmetry between the horizontal and vertical sweeps, kept
   exactly. Also: the horizontal/vertical flux diagnostics are scaled to
   different units -- XFLUX/YFLUX are only multiplied by ``FMWL``
   (advection.cpp:576, :630), while ZFLUX is multiplied by
   ``P2M*FMWL/pow2(XMSF)`` (advection.cpp:698) -- so ``xflux``/``yflux`` and
   ``zflux`` in the returned diagnostics are NOT in the same units.
8. The vertical ``ALPHA`` rescale (advection.cpp:728-730) applies to ``Q``
   unconditionally, with no ``IFHADV`` guard, while the X and Y rescales
   (advection.cpp:599-601, :653-655) are both guarded by
   ``if (IFHADV == true)``.
9. ``advection.cpp`` hardcodes an ``FFMWL`` table for 56 tracers
   (advection.cpp:397-454) and derives ``FMWL(N) = FFMWL(N)/28.9``. We ignore
   that table entirely and take the caller's ``mw_ratio`` as ``FMWL(N)``
   directly, since this function only ever advects one tracer at a time.

Keep this in step with ``advection.cpp``'s ``ADVECT``. There is no automated
test tying the two together (this file is explicitly an oracle, not covered
by the test suite), so drift has to be caught by re-reading the source.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from seq_reference import _ones, run_case, vadvct_seq

f = np.float32

__all__ = ["advect_seq"]


def advect_seq(q, ub, vb, wb, dp, psb, dx, xmsf, dt, topk, mw_ratio, ifhadv=True):
    """``_REAM::ADVECT`` (``advection.cpp:312``), zero-based, float32.

    All array arguments are numpy, ZERO-based. Converted internally to the
    1-based convention the 1-D kernels (``advect1d_seq``/``vadvct_seq``) use.

      q    : (nx, ny, nz)      mixing ratio for ONE tracer; modified copy returned
      ub   : (nx+1, ny, nz)    C UB; ub[i] is the x-face between cells i-1 and i
      vb   : (nx, ny+1, nz)    C VB
      wb   : (nx, ny, nz)      C WB (NOT yet negated)
      dp   : (nx, ny, nz)      C DP, layer pressure thickness
      psb  : (nx, ny)          C PSB
      dx   : python float      C DX (scalar)
      xmsf : (nx, ny)          C XMSF
      dt   : python float      C DTIN
      topk : int                C TOPK
      mw_ratio : float         C FMWL(N) for this tracer
      ifhadv : bool             C IFHADV

    Returns ``(q_new, diag)`` where ``diag`` has keys ``'xflux'`` (nx,ny,nz),
    ``'yflux'`` (nx,ny,nz), ``'zflux'`` (nx,ny,nz), ``'emx'``, ``'emy'``,
    ``'emz'``, ``'xtf'``, ``'ytf'``, ``'ztf'`` (floats), ``'scale'``
    (length-3 array, C ``SCALE``), and ``'tpsx'``, ``'tpsy'``, ``'tpsz'``
    (nx,ny,nz).

    Ambiguity notes (see module docstring for the full quirk list):

    * ``P2M`` is computed literally as ``dx*dx*100.0/9.8`` using ``dx`` as a
      python (double-precision) scalar before the final float32 cast, per the
      task spec -- this mirrors the C's ``float*int`` then ``/<double
      literal>`` implicit promotion back down to a ``float`` assignment
      (advection.cpp:459). Elsewhere (``DXX``/``DYY`` = ``DX/XMSF``), ``dx``
      is first rounded to float32 (matching ``DX`` being a float32 member
      used in an all-float32 expression with ``XMSF``) and then divided
      per-cell in float32. These two treatments of ``dx`` are deliberately
      different, matching what the C actually does at each call site.
    * The C's ``ADVECT`` never resets ``XFLUX``/``YFLUX``/``ZFLUX`` at the top
      (they are persistent member arrays only partially overwritten each
      call); since this function is a pure, single-tracer, single-call
      oracle, we zero-initialize them here, which is the only sensible
      reading for a standalone call.
    """
    q = np.array(q, dtype=np.float32, copy=True)
    ub = np.asarray(ub, dtype=np.float32)
    vb = np.asarray(vb, dtype=np.float32)
    wb = np.asarray(wb, dtype=np.float32)
    dp = np.asarray(dp, dtype=np.float32)
    psb = np.asarray(psb, dtype=np.float32)
    xmsf = np.asarray(xmsf, dtype=np.float32)

    nx, ny, nz = q.shape
    dt32 = f(dt)
    fmwl = f(mw_ratio)
    dx32 = f(dx)

    # advection.cpp:459 -- P2M = DX2*100/9.8, DX2 == DX**2 (scalar). Literal
    # per the task spec: double-precision dx*dx*100.0/9.8, cast down once.
    p2m = f(dx * dx * 100.0 / 9.8)

    kbx1 = topk + 1  # KBx, 1-based (advection.cpp:456)
    ke1 = nz  # KE = KX, 1-based (advection.cpp:457)
    kb1 = min(2, kbx1)  # KB1 (advection.cpp:691-692)

    xflux = np.zeros((nx, ny, nz), dtype=np.float32)
    yflux = np.zeros((nx, ny, nz), dtype=np.float32)
    zflux = np.zeros((nx, ny, nz), dtype=np.float32)
    tpsx = np.zeros((nx, ny, nz), dtype=np.float32)
    tpsy = np.zeros((nx, ny, nz), dtype=np.float32)
    tpsz = np.zeros((nx, ny, nz), dtype=np.float32)
    scale = np.zeros(3, dtype=np.float32)
    xtf = f(0.0)
    ytf = f(0.0)
    ztf = f(0.0)
    emx = f(0.0)
    emy = f(0.0)
    emz = f(0.0)

    # ==================================================================
    # Pre-pass: update pressure after transport in each direction
    # (advection.cpp:477-549)
    # ==================================================================

    for k in range(nz):
        for j in range(1, ny - 1):  # J = 2..JM
            dxx = np.array([f(dx32 / xmsf[i, j]) for i in range(nx)], dtype=np.float32)
            for i in range(1, nx - 1):  # I = 2..IM
                if ub[i + 1, j, k] > 0.0:
                    dpds = f(dp[i, j, k] / dxx[i])
                else:
                    dpds = f(dp[i + 1, j, k] / dxx[i + 1])
                flux1 = f(ub[i + 1, j, k] * dpds)

                if ub[i, j, k] > 0.0:
                    dpds = f(dp[i - 1, j, k] / dxx[i - 1])
                else:
                    dpds = f(dp[i, j, k] / dxx[i])
                flux2 = f(ub[i, j, k] * dpds)

                diff = f(flux1 - flux2)
                term = f(dt32 * diff)
                tpsx[i, j, k] = f(dp[i, j, k] - term)

    for k in range(nz):
        for i in range(1, nx - 1):  # I = 2..IM
            dyy = np.array([f(dx32 / xmsf[i, j]) for j in range(ny)], dtype=np.float32)
            for j in range(1, ny - 1):  # J = 2..JM
                psy0 = tpsx[i, j, k]
                if vb[i, j + 1, k] > 0.0:
                    dpds1 = f(dp[i, j, k] / dyy[j])
                else:
                    dpds1 = f(dp[i, j + 1, k] / dyy[j + 1])
                flux1 = f(vb[i, j + 1, k] * dpds1)

                if vb[i, j, k] > 0.0:
                    dpds2 = f(dp[i, j - 1, k] / dyy[j - 1])
                else:
                    dpds2 = f(dp[i, j, k] / dyy[j])
                flux2 = f(vb[i, j, k] * dpds2)

                diff = f(flux1 - flux2)
                term = f(dt32 * diff)
                tpsy[i, j, k] = f(psy0 - term)

    for i in range(1, nx - 1):  # I = 2..IM
        for j in range(1, ny - 1):  # J = 2..JM
            w_col = np.zeros(nz + 1, dtype=np.float32)
            for k in range(nz):
                w_col[k] = f(-wb[i, j, k])
            w_col[nz] = f(0.0)  # W(KP) = 0.0

            for k in range(nz):
                psz0 = tpsy[i, j, k]
                flux1 = f(w_col[k + 1] * psb[i, j])
                flux2 = f(w_col[k] * psb[i, j])
                diff = f(flux1 - flux2)
                term = f(dt32 * diff)
                tpsz[i, j, k] = f(psz0 - term)

    # ==================================================================
    # X-sweep (advection.cpp:558-604)
    # ==================================================================

    for k in range(kbx1 - 1, ke1):  # K = KBx..KE
        for j in range(1, ny - 1):  # J = 2..JM
            u_col = ub[:, j, k]
            q_col = q[:, j, k].copy()
            dxx_col = np.array([f(dx32 / xmsf[i, j]) for i in range(nx)], dtype=np.float32)
            ps0_col = dp[:, j, k]
            ps1_col = tpsx[:, j, k]
            xps_col = dp[:, j, k]

            q_new, xem, xflx = run_case(
                True, dt32, q_col, u_col, dxx_col, ps0_col, ps1_col, xps_col
            )

            xflx_scaled = np.array([f(v * fmwl) for v in xflx], dtype=np.float32)
            xflux[1:nx, j, k] = xflx_scaled

            xtf = f(xtf + xflx_scaled[0])
            xtf = f(xtf - xflx_scaled[-1])

            emx = f(emx + f(xem * fmwl))

            cms0 = f(0.0)
            cms1 = f(0.0)
            for i in range(1, nx - 1):  # I = 2..IM
                xm2 = f(xmsf[i, j] * xmsf[i, j])

                t = f(ps0_col[i] * q_col[i])
                t = f(t * p2m)
                t = f(t * fmwl)
                t = f(t / xm2)
                cms0 = f(cms0 + t)

                t = f(ps1_col[i] * q_new[i])
                t = f(t * p2m)
                t = f(t * fmwl)
                t = f(t / xm2)
                cms1 = f(cms1 + t)

            num = f(cms0 + xflx_scaled[0])
            num = f(num - xflx_scaled[-1])
            alpha = f(num / cms1)
            scale[0] = max(scale[0], alpha)

            if ifhadv:
                for i in range(1, nx - 1):
                    q[i, j, k] = f(q_new[i] * alpha)

    # ==================================================================
    # Y-sweep (advection.cpp:612-658)
    # ==================================================================

    for k in range(kbx1 - 1, nz):  # K = KBx..KX (== KE numerically)
        for i in range(1, nx - 1):  # I = 2..IM
            v_col = vb[i, :, k]
            q_col = q[i, :, k].copy()
            dyy_col = np.array([f(dx32 / xmsf[i, j]) for j in range(ny)], dtype=np.float32)
            ps0_col = tpsx[i, :, k]
            ps1_col = tpsy[i, :, k]
            yps_col = dp[i, :, k]

            q_new, yem, yflx = run_case(
                True, dt32, q_col, v_col, dyy_col, ps0_col, ps1_col, yps_col
            )

            yflx_scaled = np.array([f(v * fmwl) for v in yflx], dtype=np.float32)
            yflux[i, 1:ny, k] = yflx_scaled

            ytf = f(ytf + yflx_scaled[0])
            ytf = f(ytf - yflx_scaled[-1])

            emy = f(emy + f(yem * fmwl))

            cms0 = f(0.0)
            cms1 = f(0.0)
            for j in range(1, ny - 1):  # J = 2..JM
                xm2 = f(xmsf[i, j] * xmsf[i, j])

                t = f(ps0_col[j] * q_col[j])
                t = f(t * p2m)
                t = f(t * fmwl)
                t = f(t / xm2)
                cms0 = f(cms0 + t)

                t = f(ps1_col[j] * q_new[j])
                t = f(t * p2m)
                t = f(t * fmwl)
                t = f(t / xm2)
                cms1 = f(cms1 + t)

            num = f(cms0 + yflx_scaled[0])
            num = f(num - yflx_scaled[-1])
            alpha = f(num / cms1)
            scale[1] = max(scale[1], alpha)

            if ifhadv:
                for j in range(1, ny - 1):
                    q[i, j, k] = f(q_new[j] * alpha)

    # ==================================================================
    # Z-sweep (advection.cpp:676-732)
    # ==================================================================

    for i in range(1, nx - 1):  # I = 2..IM
        for j in range(1, ny - 1):  # J = 2..JM
            w_col = np.zeros(nz + 1, dtype=np.float32)
            for k in range(nz):
                w_col[k] = f(-wb[i, j, k])
            w_col[nz] = f(0.0)

            q_col = q[i, j, :].copy()
            dzz_col = np.array([f(dp[i, j, k] / psb[i, j]) for k in range(nz)], dtype=np.float32)
            zps_col = dp[i, j, :].copy()
            psz0_col = tpsy[i, j, :].copy()
            psz1_col = tpsz[i, j, :].copy()

            q_new_p, zem, zflx_p = vadvct_seq(
                dt32,
                _ones(q_col),
                _ones(w_col),
                _ones(dzz_col),
                _ones(psz0_col),
                _ones(psz1_col),
                _ones(zps_col),
                kbx=kb1,
            )
            q_new = q_new_p[1 : nz + 1]

            xm2 = f(xmsf[i, j] * xmsf[i, j])

            scaled = zflx_p.copy()
            for k1 in range(1, nz + 1):  # K = 1..KX
                t = f(p2m * zflx_p[k1])
                t = f(t * fmwl)
                t = f(t / xm2)
                scaled[k1] = t

            zflux[i, j, :] = scaled[1 : nz + 1]

            ztf = f(ztf + scaled[kb1 - 1])
            ztf = f(ztf - scaled[ke1])

            t = f(zem * p2m)
            t = f(t * fmwl)
            t = f(t / xm2)
            emz = f(emz + t)

            cms0 = f(0.0)
            cms1 = f(0.0)
            for k0 in range(kb1 - 1, ke1):  # K = KB1..KE (0-based)
                t0 = f(psz0_col[k0] * q_col[k0])
                t0 = f(t0 * fmwl)
                cms0 = f(cms0 + t0)

                t1 = f(psz1_col[k0] * q_new[k0])
                t1 = f(t1 * fmwl)
                cms1 = f(cms1 + t1)
            cms0 = f(f(cms0 * p2m) / xm2)
            cms1 = f(f(cms1 * p2m) / xm2)

            num = f(cms0 + scaled[kb1 - 1])
            num = f(num - scaled[ke1])
            alpha = f(num / cms1)
            scale[2] = max(scale[2], alpha)

            for k0 in range(1, nz):  # K = 2..KX, unconditional (no IFHADV guard)
                q[i, j, k0] = f(q_new[k0] * alpha)

    diag = {
        "xflux": xflux,
        "yflux": yflux,
        "zflux": zflux,
        "emx": float(emx),
        "emy": float(emy),
        "emz": float(emz),
        "xtf": float(xtf),
        "ytf": float(ytf),
        "ztf": float(ztf),
        "scale": scale,
        "tpsx": tpsx,
        "tpsy": tpsy,
        "tpsz": tpsz,
    }
    return q, diag


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    nx, ny, nz = 8, 7, 6
    topk = 1

    q = f(0.5) + f(0.1) * rng.standard_normal((nx, ny, nz)).astype(np.float32)
    q = np.abs(q).astype(np.float32)

    ub = (f(0.2) * rng.standard_normal((nx + 1, ny, nz))).astype(np.float32)
    vb = (f(0.2) * rng.standard_normal((nx, ny + 1, nz))).astype(np.float32)
    wb = (f(0.01) * rng.standard_normal((nx, ny, nz))).astype(np.float32)

    dp = (f(20.0) + f(2.0) * rng.standard_normal((nx, ny, nz))).astype(np.float32)
    dp = np.abs(dp).astype(np.float32)

    psb = (f(1000.0) + f(5.0) * rng.standard_normal((nx, ny))).astype(np.float32)
    xmsf = (f(1.0) + f(0.05) * rng.standard_normal((nx, ny))).astype(np.float32)

    dx = 4000.0
    dt = 60.0
    mw_ratio = 46.0 / 28.9

    def interior_mass(qarr):
        xm2 = xmsf[1:-1, 1:-1] ** 2
        dp_int = dp[1:-1, 1:-1, topk:]
        q_int = qarr[1:-1, 1:-1, topk:]
        return float(np.sum(dp_int * q_int / xm2[:, :, None]))

    mass_before = interior_mass(q)
    max_before = float(np.max(np.abs(q)))

    q_new, diag = advect_seq(q, ub, vb, wb, dp, psb, dx, xmsf, dt, topk, mw_ratio, ifhadv=True)

    mass_after = interior_mass(q_new)
    max_after = float(np.max(np.abs(q_new)))

    finite = bool(np.all(np.isfinite(q_new)))
    for key in ("xflux", "yflux", "zflux", "tpsx", "tpsy", "tpsz"):
        finite = finite and bool(np.all(np.isfinite(diag[key])))
    for key in ("emx", "emy", "emz", "xtf", "ytf", "ztf"):
        finite = finite and np.isfinite(diag[key])
    finite = finite and bool(np.all(np.isfinite(diag["scale"])))

    print(f"grid: nx={nx} ny={ny} nz={nz} topk={topk}")
    print(f"total interior mass before : {mass_before:.6f}")
    print(f"total interior mass after  : {mass_after:.6f}")
    print(f"max|q| before : {max_before:.6f}")
    print(f"max|q| after  : {max_after:.6f}")
    print(f"scale (x,y,z) : {diag['scale']}")
    print(f"emx={diag['emx']:.6e} emy={diag['emy']:.6e} emz={diag['emz']:.6e}")
    print(f"xtf={diag['xtf']:.6e} ytf={diag['ytf']:.6e} ztf={diag['ztf']:.6e}")
    print(f"all finite: {finite}")
