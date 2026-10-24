"""``advect3d``: REAM's 3-D advection driver (``advection.cpp:312``).

Structure, in REAM's order:

1. The tracer-independent pressure pre-update (:mod:`.pressure`).
2. X sweep, then Y, then Z -- each reading the ``q`` the previous sweep wrote.
   The order is fixed on every step; there is no Strang alternation, so the
   splitting is first order in time with a standing directional bias.
3. After each 1-D sweep, an ``ALPHA`` rescale of the whole line to force exact
   line mass balance, and flux diagnostics scaled by the tracer's molecular
   weight ratio.

Three index subtleties that are easy to flatten by accident, all reproduced:

* **The three sweeps cover different sub-blocks.** X runs over interior ``y``
  and layers ``topk..nz-1``; Y over interior ``x`` and the same layers; Z over
  interior ``x`` and ``y`` and layers ``1..nz-1``. So when ``topk > 1``, layers
  ``1..topk-1`` get vertical advection but no horizontal advection. That
  asymmetry is REAM's, not a porting artifact.
* **``ALPHA`` is applied only to the cells the sweep updates**, and the
  vertical rescale carries **no** ``IFHADV`` guard while the horizontal ones do
  (``advection.cpp:602,652,727``).
* **The mass sums put ``P2M/XMSF**2`` in different places.** The horizontal
  sweeps fold it into each term; the vertical applies it to the finished sum
  (``advection.cpp:717-721``). With exact arithmetic that is the same thing;
  in float32 it is not, so it is reproduced where it sits.

Precision: the sweeps run in ``q``'s dtype (float32 in the faithful
configuration, as REAM), but ``ALPHA`` and the mass sums accumulate in
``accum_dtype``, float64 by default. the README's Precision section has the measurement
that forces this -- a float32 sum of ``q*ps`` terms carries ~1e-7 relative
error, which would be injected straight into every cell by the rescale. Pass
``accum_dtype=jnp.float32`` to reproduce REAM's own arithmetic exactly, which
is what the oracle comparison test does.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ..grid import P2M_GRAVITY, check_grid
from ..grid import p2m as _p2m
from .pressure import pressure_pre_update
from .walcek_h import advect1d
from .walcek_v import vadvct

__all__ = ["AdvectionDiagnostics", "advect3d"]


class AdvectionDiagnostics(NamedTuple):
    """Per-step diagnostics, all with a trailing tracer axis.

    Attributes
    ----------
    xflux, yflux, zflux : ``(nx, ny, nz, nt)``
        C ``XFLUX``/``YFLUX``/``ZFLUX``. ``xflux[i]`` is the flux through the
        face between cells ``i-1`` and ``i``, so index 0 is unset (zero), as
        in REAM. ``zflux`` is set on every layer.
    em : ``(3, nt)``
        C ``EMX``/``EMY``/``EMZ``, the monotonic-constraint mass error summed
        over the domain. Cancellation-dominated and unused by REAM itself; see
        the README's Deviations section.
    tf : ``(3, nt)``
        C ``XTF``/``YTF``/``ZTF``, net mass flux through the domain bounds.
    alpha_max : ``(3, nt)``
        C ``SCALE``, the largest ``ALPHA`` seen in each direction. A value far
        from 1 means the limiter destroyed a lot of mass on some line.
    tpsx, tpsy, tpsz : ``(nx, ny, nz)``
        The pressure pre-update fields, exposed for testing.
    """

    xflux: object
    yflux: object
    zflux: object
    em: object
    tf: object
    alpha_max: object
    tpsx: object
    tpsy: object
    tpsz: object


def _check_met(met, grid):
    """Validate the met shapes up front so a staggering mistake gets a clear
    message instead of an opaque broadcasting failure from inside the pressure
    pre-update. ``ub`` is one longer in x and ``vb`` one longer in y; getting
    that wrong is the most common way to misuse this.
    """
    nx, ny, nz = grid.shape
    expect = {
        "ub": (nx + 1, ny, nz),
        "vb": (nx, ny + 1, nz),
        "wb": (nx, ny, nz),
        "dp": (nx, ny, nz),
        "psb": (nx, ny),
        "xmsf": (nx, ny),
    }
    for name, want in expect.items():
        got = jnp.asarray(getattr(met, name)).shape
        if got != want:
            hint = ""
            if name in ("ub", "vb"):
                hint = (
                    f" -- {name} is face-indexed and so is one longer than"
                    f" the grid in {'x' if name == 'ub' else 'y'}"
                )
            raise ValueError(
                f"met.{name} must have shape {want} for grid {grid.shape}, got {got}{hint}"
            )


def _alpha(cms0, cms1, tf, accum):
    """``ALPHA = (CMS0 + flux_in - flux_out)/CMS1`` (``advection.cpp:600``),
    guarded against an empty line.

    **Documented deviation from REAM.** The C divides unconditionally, so a
    line whose tracer mass is exactly zero yields ``0/0``. REAM never hits it
    because its tracers all carry nonzero background values, but a JAX model
    must not produce NaN for an initial condition that is zero somewhere -- it
    would poison the whole line and, worse, every gradient through it. A
    zero-mass line has nothing to rescale, so ``ALPHA = 1`` is the only
    sensible value and it changes no result that REAM would have computed.
    The inner ``where`` keeps the division itself finite so reverse mode stays
    clean.
    """
    ok = cms1 != 0
    one = jnp.ones_like(cms1)
    return jnp.where(ok, (cms0 + tf.astype(accum)) / jnp.where(ok, cms1, one), one)


def _met(a, axis):
    """Put ``axis`` in front and append a singleton tracer axis, so a met
    field broadcasts against ``q``'s ``(swept, other, other, ntracer)``.
    """
    return jnp.moveaxis(a, axis, 0)[..., None]


def _col(a, axis):
    """Same, for a per-column 2-D field that has no swept-axis extent."""
    return jnp.moveaxis(a, axis, 0)[:, :, None, None]


def _boundary_fluxes(flux, n, mw, vertical=False):
    """The two fluxes ``ALPHA`` consumes, whichever form the kernel returned."""
    if isinstance(flux, tuple):
        first, last = flux
    else:
        first, last = flux[0], flux[n - 1 if vertical else n - 2]
    return first * mw, last * mw


def _horizontal_sweep(
    q,
    u,
    dxx,
    ps0,
    ps1,
    xps,
    xmsf2,
    dt,
    p2m,
    mw,
    accum,
    want_flux=True,
    q_hi=None,
    ps0_hi=None,
    ps1_hi=None,
    g_flux=9.81,
    unroll=None,
    extremum_width=None,
    periodic=False,
):
    """One horizontal direction: kernel, flux scaling, then ``ALPHA``.

    Every array has the swept axis leading; the met arrays carry a singleton
    tracer axis so they broadcast against ``q``. Returns the new values for the
    swept interior only -- placing them is the caller's job, because each sweep
    writes back into a different sub-block.

    ``q``/``ps0``/``ps1`` are in the sweep's working precision; the ``_hi``
    copies are the same fields in the state precision and are what the mass
    sums use. Keeping them separate is essential: if ``ALPHA`` conserved the
    float32-rounded ``ps*q`` instead of the float64 one, it would conserve the
    wrong quantity and drift systematically (the README's Precision section).

    ``periodic``: the swept axis is a ring (:func:`~mint.advection.walcek_h.advect1d`). Every
    cell is then swept and returned, the line has no end fluxes, and ``ALPHA`` holds the ring's
    mass: ``tf`` is zero. The flux comes back with the seam first, ``flux[i]`` through the face
    between cells ``i-1`` and ``i``.
    """
    n = q.shape[0]
    q_hi = q if q_hi is None else q_hi
    ps0_hi = ps0 if ps0_hi is None else ps0_hi
    ps1_hi = ps1 if ps1_hi is None else ps1_hi
    qn, em, flux = advect1d(
        q,
        u,
        dxx,
        ps0,
        ps1,
        xps,
        dt,
        return_flux=want_flux,
        g=g_flux,
        unroll=unroll,
        extremum_width=extremum_width,
        periodic=periodic,
    )

    if periodic:
        # The kernel's flux[i] is face i+1 with the seam (face 0) last.
        flux = jnp.roll(flux, 1, axis=0) * mw if want_flux else None
        em = em * mw
        tf = jnp.zeros_like(em)  # a ring has no end faces
        inner = slice(None)
    else:
        # advection.cpp:576,585 -- air-mass flux to tracer-mass flux. Applied
        # BEFORE ALPHA consumes the two boundary fluxes.
        first, last = _boundary_fluxes(flux, n, mw)
        flux = flux * mw if want_flux else None
        em = em * mw
        tf = first - last  # C XTF += XFLX(1) - XFLX(IM)
        inner = slice(1, n - 1)
    state = q_hi.dtype
    term = (p2m * mw / xmsf2).astype(accum)
    qn_hi = qn[inner].astype(state)
    cms0 = jnp.sum(ps0_hi[inner].astype(accum) * q_hi[inner].astype(accum) * term[inner], axis=0)
    cms1 = jnp.sum(ps1_hi[inner].astype(accum) * qn_hi.astype(accum) * term[inner], axis=0)
    alpha = _alpha(cms0, cms1, tf, accum)

    # The rescale multiply lands in the STATE dtype, which is what makes it
    # exact when the state is float64.
    q_inner = qn_hi * alpha.astype(state)
    return q_inner, flux, em, tf, alpha


def _vertical_sweep(
    q,
    w,
    dz0,
    ps0,
    ps1,
    zps,
    xmsf2,
    dt,
    p2m,
    mw,
    accum,
    want_flux=True,
    q_hi=None,
    ps0_hi=None,
    ps1_hi=None,
    unroll=None,
    extremum_width=None,
):
    """The vertical direction. Differs from :func:`_horizontal_sweep` in the
    flux conversion (``P2M*FMWL/XMSF**2`` rather than just ``FMWL``), in where
    that factor enters the mass sums, and in the swept range.
    """
    n = q.shape[0]
    q_hi = q if q_hi is None else q_hi
    ps0_hi = ps0 if ps0_hi is None else ps0_hi
    ps1_hi = ps1 if ps1_hi is None else ps1_hi
    qn, em, flux = vadvct(
        q,
        w,
        dz0,
        ps0,
        ps1,
        zps,
        dt,
        return_flux=want_flux,
        unroll=unroll,
        extremum_width=extremum_width,
    )

    conv = p2m * mw / xmsf2  # advection.cpp:698
    first, last = _boundary_fluxes(flux, n, conv, vertical=True)
    flux = flux * conv if want_flux else None
    em = em * conv
    tf = first - last  # C ZTF += ZFLX(KB1-1) - ZFLX(KE), KB1 = 2

    inner = slice(1, n)
    state = q_hi.dtype
    # advection.cpp:717-721: FMWL inside the sum, P2M/XMSF**2 applied after.
    post = (p2m / xmsf2).astype(accum)
    mw_a = jnp.asarray(mw, accum)
    qn_hi = qn[inner].astype(state)
    if jnp.dtype(accum).itemsize > jnp.dtype(q.dtype).itemsize:
        # A cell with no flow through either face and an unchanged layer thickness is
        # unchanged. The float32 kernel still returns it a ULP off (q*ps0/ps1 rounds twice,
        # and q itself was rounded on the way in); ALPHA then spreads that error over the
        # column, i.e. moves mass between layers. Keep the float64 state instead. Skipped when
        # accumulating in the sweep precision (accum_dtype=float32), REAM's own arithmetic.
        idle = ((w[:-1] == 0) & (w[1:] == 0) & (ps0 == ps1))[inner]
        qn_hi = jnp.where(idle, q_hi[inner], qn_hi)
    cms0 = jnp.sum(ps0_hi[inner].astype(accum) * q_hi[inner].astype(accum) * mw_a, axis=0) * post
    cms1 = jnp.sum(ps1_hi[inner].astype(accum) * qn_hi.astype(accum) * mw_a, axis=0) * post
    alpha = _alpha(cms0, cms1, tf, accum)

    q_inner = qn_hi * alpha.astype(state)
    return q_inner, flux, em, tf, alpha


def advect3d(
    q,
    met,
    grid,
    dt,
    *,
    topk,
    mw_ratio=None,
    ifhadv=True,
    accum_dtype=None,
    fluxes=True,
    dtype=None,
    g_p2m=P2M_GRAVITY,
    area_weighted=True,
    g_flux=None,
    unroll=None,
    nsub_vertical=1,
    extremum_width=None,
    periodic_x=False,
):
    """One 3-D advection step for every tracer at once.

    Parameters
    ----------
    q : array ``(nx, ny, nz, nt)``
        Mixing ratio, volume/volume, ``q[..., 0, :]`` the model top. Always
        promoted to a **float64** state (the precision floor; a float32 state
        is not supported), and returned as float64.
    met : :class:`~mint.grid.AdvectionMet`
    grid : :class:`chem_grid.Grid`
    dt : scalar
        Step, REAM's ``DTIN``.
    topk : int
        Top layers held as boundary, REAM's ``TOPK``; required, see
        :func:`~mint.grid.check_grid`. The horizontal sweeps cover layers
        ``topk..nz-1``.
    mw_ratio : array ``(nt,)``, optional
        C ``FMWL = FFMWL/28.9``. It cancels exactly in ``ALPHA`` but does scale
        the flux and ``em`` diagnostics. Defaults to ones, which leaves the
        fluxes in air-mass rather than tracer-mass units -- pass the real
        ratios if the flux diagnostics matter.
    ifhadv : bool
        C ``IFHADV``. When false the horizontal sweeps still run (and still
        produce diagnostics, as in REAM) but do not update ``q``.
    accum_dtype : dtype, optional
        Accumulation dtype for the mass sums and ``ALPHA``. Defaults to float64
        regardless of ``q``'s dtype; see the module docstring.
    fluxes : bool
        When false, ``diag.xflux``/``yflux``/``zflux`` come back as ``None``
        and the face-flux arrays are never built. ``ALPHA`` needs only the two
        boundary fluxes, which come from the scans' final carries, so nothing
        else changes. Those three arrays are ``(nx, ny, nz, nt)`` each -- 12 of
        the ~46 bytes per cell-tracer -- so turning them off buys a larger
        tracer chunk, which is where the throughput is (the README's Performance section). Leave
        them on when the mass budget or the flux fields are wanted.
    dtype : dtype, optional
        Working precision of the **sweeps only**; the state keeps ``q``'s
        dtype. **Defaults to float32**, so handing this a float64 ``q`` gives
        REAM's own arrangement -- ``Q`` is ``dvec4`` (float64) while
        ``ADVECT1D`` copies into ``fvec1`` (float32) -- and that is what makes
        ``ALPHA`` conserve exactly: float32 sweeps on a float64 state run at
        float32 speed and drift 2e-12 per model year, against -2e-5 for a
        float32 state. Pass ``dtype=jnp.float64`` to run the sweeps in double
        too, which costs 2.3x and buys accuracy in the field but nothing in
        conservation. See the README's Precision section.
    g_p2m : float
        Gravity in ``P2M = dx**2*100/g``; REAM's 9.8 by default
        (:data:`~mint.grid.P2M_GRAVITY`).
    area_weighted : bool
        Map-factor weighting of the pressure pre-update. ``True`` (default)
        matches the Walcek kernel's area-weighted flux, so a uniform field stays
        uniform on a grid whose ``xmsf`` varies; ``False`` is REAM's own
        ``TPSX``/``TPSY``. See :func:`~mint.pressure_pre_update`. Identical for a
        constant ``xmsf``.
    g_flux : float, optional
        Gravity in the horizontal kernel's flux conversion. Defaults to
        ``g_p2m``, so ``ALPHA`` balances line mass and end fluxes in the same
        units and a uniform field stays uniform to round-off. REAM hardcodes
        9.81 against ``P2M``'s 9.8 (README, Deviations item 7); pass
        ``g_flux=9.81`` with ``area_weighted=False`` for REAM exactly.
    unroll : int
        ``lax.scan`` unroll factor of the 1-D sweeps; ``None`` (default) is 9 on a GPU
        (same bits, launch-bound sweeps run several times faster) and 1 on the CPU. See
        :func:`~mint.advection.walcek_h.advect1d`.
    nsub_vertical : int
        Run the vertical sweep as this many sweeps of ``dt/nsub_vertical`` (default 1, REAM's
        single sweep). The horizontal sweeps still run once with the full ``dt``. For when only
        the vertical Courant number ``|wb|*dt/(dp/psb)`` is too large for one sweep, which on a
        coarse grid is the usual case: the horizontal sweeps are most of the cost and need no
        help. The layer pressure moves from ``tpsy`` to ``tpsz`` in equal parts, one per
        sweep; the pre-update is linear in ``dt``, so each part is exactly the pre-update of
        its own ``dt/nsub_vertical`` and every sweep is as mass-consistent as the single one.
        ``diag.zflux``, ``em[2]`` and ``tf[2]`` are sums over the sweeps and ``alpha_max[2]``
        their maximum, so the mass budget reads as before.
    extremum_width : float, optional
        ``None`` (default): Walcek's yes/no near-extremum rule, REAM's, bit for bit. A number
        (:data:`~mint.GRADUAL_WIDTH`, 0.25, is the tested one): the gradual rule of
        :func:`~mint.advection.face_value.extremum_weights`, which removes the steady-state
        jitter of a standing maximum and the round-off flicker beside a uniform background. Used by all three sweeps.
    periodic_x : bool
        ``False`` (default): REAM's domain, columns ``0`` and ``nx-1`` are boundary cells.
        ``True``: ``x`` is a ring, column ``nx-1`` beside column ``0``, as on a grid that goes
        once around a latitude band. There are then no west and east boundary cells: every
        ``x`` is advected in all three sweeps, and the ``y`` rings and the top layers are as
        before. ``met.ub`` keeps its shape; ``ub[0]`` is the face between columns ``nx-1`` and
        ``0`` and ``ub[nx]``, the same face, is not read. ``diag.xflux[0]`` is the flux through
        that face and ``diag.tf[0]`` is zero. See :func:`~mint.mint`.

    Returns
    -------
    q_new : array ``(nx, ny, nz, nt)``
    diag : :class:`AdvectionDiagnostics`
    """
    check_grid(grid, topk)
    if int(nsub_vertical) != nsub_vertical or nsub_vertical < 1:
        raise ValueError(f"nsub_vertical must be a positive integer, got {nsub_vertical}")
    nsub_vertical = int(nsub_vertical)
    nx, ny, nz = grid.shape
    # The precision floor: the state is always float64 (README, "Precision").
    # A float32 q is promoted; only the sweeps drop to `dtype`.
    q = jnp.asarray(q, jnp.float64)
    if q.ndim != 4:
        raise ValueError(f"q must be (nx, ny, nz, ntracer), got shape {q.shape}")
    if q.shape[:3] != grid.shape:
        raise ValueError(f"q grid {q.shape[:3]} does not match grid {grid.shape}")
    nt = q.shape[3]
    _check_met(met, grid)

    # The sweeps run in `work` (float32 by default); the state and the ALPHA
    # rescale stay float64. That is REAM's arrangement and the precision floor.
    work = jnp.float32 if dtype is None else jnp.dtype(dtype)
    split = jnp.dtype(work) != jnp.dtype(q.dtype)
    accum = jnp.float64 if accum_dtype is None else accum_dtype
    mw = jnp.ones((nt,), q.dtype) if mw_ratio is None else jnp.asarray(mw_ratio, q.dtype)
    if mw.shape != (nt,):
        raise ValueError(f"mw_ratio must have shape ({nt},), got {mw.shape}")

    dp, psb, xmsf = jnp.asarray(met.dp), jnp.asarray(met.psb), jnp.asarray(met.xmsf)
    dxy = grid.dx / xmsf
    xmsf2 = xmsf * xmsf
    p2m = jnp.asarray(_p2m(grid.dx, g_p2m), q.dtype)

    # Pressure fields stay in the met dtype for the mass sums; `lo` makes the
    # working-precision copies the kernels see.
    tpsx, tpsy, tpsz = pressure_pre_update(
        met, grid, dt, area_weighted=area_weighted, periodic_x=periodic_x
    )
    g_flux = g_p2m if g_flux is None else g_flux
    lo = (lambda a: jnp.asarray(a, work)) if split else (lambda a: a)
    q_w = jnp.asarray(q, work) if split else q
    # dt must be in the working dtype too, or the flux carry (and through it
    # qn) comes back wider than the state the kernel was handed.
    dt_w = jnp.asarray(dt, work)

    # The columns transport updates: REAM's interior, or every x on a ring.
    xs = slice(0, nx) if periodic_x else slice(1, nx - 1)
    ys = slice(1, ny - 1)
    ks = slice(topk, nz)  # C K = KBx..KE with KBx = TOPK+1, KE = KX

    xflux = yflux = zflux = None
    if fluxes:
        xflux = jnp.zeros(q.shape, q.dtype)
        yflux = jnp.zeros(q.shape, q.dtype)
        zflux = jnp.zeros(q.shape, q.dtype)

    def reduce(em, tf, alpha):
        """C accumulates EM and TF over the sweep's whole loop nest and takes
        the running max of ALPHA into SCALE; here that is a reduction over the
        two non-swept spatial axes.
        """
        return em.sum((0, 1)), tf.sum((0, 1)), alpha.max((0, 1))

    # ------------------------------------------------------------------ x
    # Active block: all x, interior y, layers topk..nz-1 (advection.cpp:556).
    q_i, flux, em, tf, alpha = _horizontal_sweep(
        lo(q_w[:, ys, ks, :]),
        lo(_met(jnp.asarray(met.ub)[:, ys, ks], 0)),
        lo(_col(dxy[:, ys], 0)),
        lo(_met(dp[:, ys, ks], 0)),
        lo(_met(tpsx[:, ys, ks], 0)),
        lo(_met(dp[:, ys, ks], 0)),
        _col(xmsf2[:, ys], 0),
        dt_w,
        p2m,
        mw,
        accum,
        fluxes,
        q_hi=q[:, ys, ks, :],
        ps0_hi=_met(dp[:, ys, ks], 0),
        ps1_hi=_met(tpsx[:, ys, ks], 0),
        g_flux=g_flux,
        unroll=unroll,
        extremum_width=extremum_width,
        periodic=periodic_x,
    )
    if ifhadv:
        q = q.at[xs, ys, ks, :].set(q_i)
    if fluxes:
        xflux = xflux.at[(0 if periodic_x else 1) : nx, ys, ks, :].set(flux)
    em_x, tf_x, a_x = reduce(em, tf, alpha)

    # ------------------------------------------------------------------ y
    # Active block: interior x, all y, same layers (advection.cpp:610).
    q_i, flux, em, tf, alpha = _horizontal_sweep(
        lo(jnp.moveaxis(q[xs, :, ks, :], 1, 0)),
        lo(_met(jnp.asarray(met.vb)[xs, :, ks], 1)),
        lo(_col(dxy[xs, :], 1)),
        lo(_met(tpsx[xs, :, ks], 1)),
        lo(_met(tpsy[xs, :, ks], 1)),
        lo(_met(dp[xs, :, ks], 1)),
        _col(xmsf2[xs, :], 1),
        dt_w,
        p2m,
        mw,
        accum,
        fluxes,
        q_hi=jnp.moveaxis(q[xs, :, ks, :], 1, 0),
        ps0_hi=_met(tpsx[xs, :, ks], 1),
        ps1_hi=_met(tpsy[xs, :, ks], 1),
        g_flux=g_flux,
        unroll=unroll,
        extremum_width=extremum_width,
    )
    if ifhadv:
        q = q.at[xs, ys, ks, :].set(jnp.moveaxis(q_i, 0, 1))
    if fluxes:
        yflux = yflux.at[xs, 1:ny, ks, :].set(jnp.moveaxis(flux, 0, 1))
    em_y, tf_y, a_y = reduce(em, tf, alpha)

    # ------------------------------------------------------------------ z
    # Active block: interior x and y, every layer. W = -WB with a zero face
    # below the bottom layer (advection.cpp:432-441).
    w = jnp.concatenate([-jnp.asarray(met.wb)[xs, ys, :], jnp.zeros_like(dp[xs, ys, :1])], axis=2)
    # The pressure goes from tpsy to tpsz in nsub_vertical equal parts. The two ends are
    # taken as they are, so one sweep is exactly the code it always was.
    ps_lo, ps_hi = tpsy[xs, ys, :], tpsz[xs, ys, :]
    dt_z = dt_w if nsub_vertical == 1 else jnp.asarray(dt / nsub_vertical, work)

    def ps_at(m):
        if m == 0:
            return ps_lo
        if m == nsub_vertical:
            return ps_hi
        return ps_lo + (ps_hi - ps_lo) * (m / nsub_vertical)

    em_z = tf_z = a_z = None
    for m in range(nsub_vertical):
        ps0_z, ps1_z = ps_at(m), ps_at(m + 1)
        q_i, flux, em, tf, alpha = _vertical_sweep(
            lo(jnp.moveaxis(q[xs, ys, :, :], 2, 0)),
            lo(_met(w, 2)),
            lo(_met(dp[xs, ys, :] / psb[xs, ys, None], 2)),
            lo(_met(ps0_z, 2)),
            lo(_met(ps1_z, 2)),
            lo(_met(dp[xs, ys, :], 2)),
            xmsf2[xs, ys, None],
            dt_z,
            p2m,
            mw,
            accum,
            fluxes,
            q_hi=jnp.moveaxis(q[xs, ys, :, :], 2, 0),
            ps0_hi=_met(ps0_z, 2),
            ps1_hi=_met(ps1_z, 2),
            unroll=unroll,
            extremum_width=extremum_width,
        )
        q = q.at[xs, ys, 1:nz, :].set(jnp.moveaxis(q_i, 0, 2))
        if fluxes:
            z_m = jnp.moveaxis(flux, 0, 2)
            zflux = zflux.at[xs, ys, :, :].set(z_m) if m == 0 else zflux.at[xs, ys, :, :].add(z_m)
        em_m, tf_m, a_m = reduce(em, tf, alpha)
        if m == 0:
            em_z, tf_z, a_z = em_m, tf_m, a_m
        else:
            em_z, tf_z, a_z = em_z + em_m, tf_z + tf_m, jnp.maximum(a_z, a_m)

    diag = AdvectionDiagnostics(
        xflux=xflux,
        yflux=yflux,
        zflux=zflux,
        em=jnp.stack([em_x, em_y, em_z]),
        tf=jnp.stack([tf_x, tf_y, tf_z]),
        alpha_max=jnp.stack([a_x, a_y, a_z]),
        tpsx=tpsx,
        tpsy=tpsy,
        tpsz=tpsz,
    )
    return q, diag
