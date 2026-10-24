"""``advect1d``: REAM's horizontal Walcek sweep (``advection.cpp:3``), batched.

Index conventions, which are where a port of this scheme goes wrong (the README
section 2.1):

* Cells are zero-based ``0..n-1``. Cells ``0`` and ``n-1`` are boundary cells
  and are never updated (C ``Q0(1)``/``Q0(IDX)``); the swept interior is
  ``1..n-2`` (C ``I = 2..IDM``).
* Winds are indexed **by face**: ``u[i]`` is the face between cells ``i-1``
  and ``i``, so cell ``i`` has faces ``u[i]`` (left) and ``u[i+1]`` (right).
  ``u`` therefore has length ``n+1`` (C ``U(1..IDP)``).
* Fluxes are indexed **by face too**, but shifted: ``flux[i]`` is the flux
  through face ``u[i+1]``, i.e. the right face of cell ``i``. This is the C's
  own convention (``FLUX(I)`` sits between cells ``I`` and ``I+1``) and the
  off-by-one against ``u`` is deliberate, converted once here rather than
  scattered through the sweeps. ``flux`` has length ``n-1``.

The scheme is a recurrence along the swept axis and independent across every
other axis, so the sweeps are ``lax.scan``s over axis 0 with the batch axes
carried along. The scan bodies index the full arrays dynamically rather than
receiving pre-sliced stacks: pre-slicing the fourteen per-step operands would
cost fourteen copies of the state, which for a 300x200x50 grid with 52 tracers
is several GB. Each dynamic index is a contiguous read of one row, so the
trade is free. Revisit only if profiling says otherwise.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .face_value import (
    clamp,
    default_unroll,
    extremum_flags,
    face_value,
    mass_change,
    upwind_bounds,
)

__all__ = ["PERIODIC_HALO", "advect1d"]

#: Cells copied from the opposite end onto each end of a periodic line (``periodic=True``), the
#: default of ``halo``. The sweep is a chain that needs a first cell and a ring has none, so the
#: line is extended by this many cells of the ring on each side, swept as an ordinary line, and
#: only the ring's own cells are kept. Three is the least that gives the first kept cell its
#: whole stencil; the rest is room for the chain to forget its start, which it does at the first
#: copied cell the limiter does not clip. See :func:`advect1d`.
PERIODIC_HALO = 8


def advect1d(
    q,
    u,
    dx0,
    ps0,
    ps1,
    xps,
    dt,
    *,
    return_flux=True,
    g=9.81,
    unroll=None,
    extremum_width=None,
    periodic=False,
    halo=None,
):
    """One horizontal Walcek sweep.

    Parameters
    ----------
    q : array ``(n, ...)``
        Mixing ratio. Rows ``0`` and ``n-1`` hold the boundary conditions and
        come back unchanged.
    u : array ``(n+1, ...)``
        Face-normal wind. ``u[i]`` is the face between cells ``i-1`` and ``i``.
    dx0 : array ``(n, ...)``
        Grid distance, ``DX/XMSF`` in REAM.
    ps0, ps1 : array ``(n, ...)``
        Layer pressure thickness before and after this sweep, from the
        tracer-independent pressure pre-update.
    xps : array ``(n, ...)``
        Upwind-cell pressure (C ``XPSx``).
    dt : scalar
        Sweep timestep.
    g : float
        Gravity in the flux's ``*100/g`` mass conversion. REAM hardcodes
        **9.81** (``advection.cpp:140``) while ``P2M`` uses 9.8, so ``ALPHA``
        balances a line mass and its end fluxes in units 0.1% apart;
        :func:`~mint.advect3d` passes its ``g_p2m`` by default to remove that.
    unroll : int
        ``lax.scan`` unroll factor for the two sweeps. ``None`` (default) is
        :func:`~mint.advection.default_unroll`: 9 on a GPU, 1 on the CPU. The scans are
        launch-bound on a GPU, so unrolling cuts a sweep's time several-fold, with
        bit-identical results at 2, 3, 5, 6, 7, 9, 10, 12, 16 (measured, see
        :data:`~mint.advection.SCAN_UNROLL`); 4, 8 and 24+ are not bit-identical because XLA
        then fuses across iterations and changes float32 rounding.
    extremum_width : float, optional
        ``None`` (default): Walcek's yes/no near-extremum rule, REAM's, bit for bit. A number
        (:data:`~mint.GRADUAL_WIDTH`, 0.25, is the tested one): the gradual rule of
        :func:`~mint.advection.face_value.extremum_weights`, which removes the steady-state
        jitter of a standing maximum and the round-off flicker beside a uniform background.
    return_flux : bool
        When false, return only the two boundary fluxes instead of the whole
        face-flux array. ``ALPHA`` needs nothing else, and both are available
        from the scans' final carries, so the backward sweep's output stack and
        the assembled array are never materialised. On a memory-bound kernel
        with many tracers that is the difference between fitting a chunk and
        not; see the README's Performance section.

    periodic : bool
        ``False`` (default): a line with a boundary cell at each end, REAM's. ``True``: a ring.
        Cell ``n-1`` is the neighbour of cell ``0``, there are no boundary cells and **every**
        cell is updated. ``u`` keeps its length ``n+1``; ``u[0]`` is the face between cells
        ``n-1`` and ``0`` (the seam) and ``u[n]``, the same face, is not read. The ring is
        swept as a line with ``halo`` of its own cells copied onto each end, so the formulas
        are those of the line. What differs from a true ring: the flux through the seam is
        computed twice, leaving cell ``n-1`` and entering cell ``0``, and the two differ where
        the limiter clips every copied cell upstream of the seam. The caller's line mass
        correction (``ALPHA`` in :func:`~mint.advect3d`, with no end flux) removes that.
    halo : int, optional
        Cells copied onto each end of a ring; default :data:`PERIODIC_HALO`, at least 3. May
        exceed ``n`` (the ring is then copied more than once), which is how the tests measure
        what a given ``halo`` leaves out. Only read with ``periodic``.

    Returns
    -------
    q_new : array ``(n, ...)``
        Updated mixing ratio; boundary rows untouched. On a ring, every row is updated.
    em : array ``(...)``
        Mass error accumulated at convergence cells, in REAM's mass units
        (already carrying the ``*100/9.81`` factor).
    flux : array ``(n-1, ...)`` or tuple
        With ``return_flux`` (the default), face fluxes in REAM's mass units,
        ``flux[i]`` through face ``u[i+1]``. Otherwise the pair
        ``(flux_first, flux_last)`` -- faces ``u[1]`` and ``u[n-1]``, the only
        two ``ALPHA`` consumes. On a ring: ``(n, ...)``, ``flux[i]`` through face ``u[i+1]``
        with the seam last (``flux[n-1]``, taken from the sweep that crosses it out of the
        ring's own cells); and ``None`` without ``return_flux``, a ring having no end faces.
        ``em`` counts the ring's own cells only.

    Notes
    -----
    Cell classification (the README's scheme summary, verified against the reference):
    the forward sweep writes ``q_new`` where both faces have ``u >= 0``; the
    backward sweep writes every other interior cell. Face ``f``'s flux comes
    from the forward sweep exactly when ``u[f] >= 0``, which is known before
    either sweep runs -- that is what lets the two scans be written
    independently and combined with a ``where``.
    """
    kwargs = {"return_flux": return_flux, "g": g, "unroll": unroll}
    kwargs["extremum_width"] = extremum_width
    if periodic:
        return _advect1d_ring(q, u, dx0, ps0, ps1, xps, dt, halo=halo, **kwargs)
    return _advect1d_line(q, u, dx0, ps0, ps1, xps, dt, **kwargs)


def _advect1d_ring(q, u, dx0, ps0, ps1, xps, dt, *, halo, return_flux, **kwargs):
    """:func:`advect1d` on a ring: extend the line with ``halo`` of the ring's own cells on
    each side, sweep it as a line, keep the ring's cells. Extended cell ``p`` is ring cell
    ``(p - halo) mod n`` and extended face ``p`` is ring face ``(p - halo) mod n``.
    """
    n = q.shape[0]
    h = PERIODIC_HALO if halo is None else halo
    if isinstance(h, bool) or int(h) != h or h < 3:
        raise ValueError(f"halo must be an integer of at least 3, got {halo!r}")
    h = int(h)
    if n < 3:
        raise ValueError(f"need at least 3 cells, got {n}")
    if u.shape[0] != n + 1:
        raise ValueError(f"u must have length n+1 = {n + 1} (face-indexed), got {u.shape[0]}")

    cells = jnp.arange(-h, n + h) % n
    faces = jnp.arange(-h, n + h + 1) % n
    u = jnp.asarray(u)
    q_x, dx0_x, ps0_x, ps1_x, xps_x = (
        jnp.take(jnp.asarray(a), cells, axis=0) for a in (q, dx0, ps0, ps1, xps)
    )
    qn, em, flux = _advect1d_line(
        q_x,
        jnp.take(u, faces, axis=0),
        dx0_x,
        ps0_x,
        ps1_x,
        xps_x,
        dt,
        return_flux=return_flux,
        em_cells=(h, h + n),
        **kwargs,
    )
    q_new = qn[h : h + n]
    if not return_flux:
        return q_new, em, None
    # flux[j] of the extended line is its face j+1, ring face (j + 1 - h) mod n. Ring faces
    # 1..n-1 are rows h..h+n-2. The seam is both row h-1 (entering cell 0) and row h+n-1
    # (leaving cell n-1); take the one whose upstream cells are the ring's own.
    seam = jnp.where(u[0] >= 0, flux[h + n - 1], flux[h - 1])
    return q_new, em, jnp.concatenate([flux[h : h + n - 1], seam[None]], axis=0)


def _advect1d_line(
    q, u, dx0, ps0, ps1, xps, dt, *, return_flux, g, unroll, extremum_width, em_cells=None
):
    """The sweep itself, on a line with a boundary cell at each end; see :func:`advect1d`.

    ``em_cells = (lo, hi)`` restricts ``em`` to convergence cells ``lo <= i < hi``, for a ring
    swept as an extended line, whose copied cells must not be counted twice.
    """
    unroll = default_unroll() if unroll is None else unroll
    n = q.shape[0]
    if n < 3:
        raise ValueError(f"need at least 3 cells (2 boundary + 1 interior), got {n}")
    if u.shape[0] != n + 1:
        raise ValueError(f"u must have length n+1 = {n + 1} (face-indexed), got {u.shape[0]}")

    first, last = 1, n - 2  # swept interior, C I = 2..IDM

    # The scan bodies index these with a traced counter, so they must be JAX
    # arrays; accept numpy input for convenience at the call sites and tests.
    q, u, dx0, ps0, ps1, xps = map(jnp.asarray, (q, u, dx0, ps0, ps1, xps))

    dx2 = dx0 * dx0  # C DX2(I) = DX0(I)**2, advection.cpp:59
    imxmn = extremum_flags(q, first, last, extremum_width)
    vcmax, vcmin = upwind_bounds(q, u, first, last)

    # ---------------------------------------------------------------- forward
    # Pre-loop inflow from the left boundary cell (advection.cpp:80).
    seed_up = jnp.where(u[1] >= 0, q[0] * u[1] * dt * xps[0] * dx0[0], jnp.zeros_like(q[0]))

    def _forward(flux_left, i):
        u_i, u_ip = u[i], u[i + 1]
        q_c = q[i]

        # advection.cpp:82-84: the loop skips cells whose right face has
        # negative flow, which breaks the flux chain; a cell whose left face
        # is negative but right face positive is "outflow-only" and starts a
        # new chain without updating q.
        skip = u_ip < 0
        outflow_only = (u_i < 0) & ~skip
        normal = (u_i >= 0) & ~skip

        x1 = dt * u_ip / dx0[i]
        cf1 = face_value(q_c, q[i - 1], q[i + 1], x1, imxmn[i - 1], imxmn[i + 1])
        qn = clamp(
            vcmin[i],
            vcmax[i],
            (q_c * ps0[i] - x1 * cf1 * xps[i]) / ps1[i] + flux_left / (ps1[i] * dx2[i]),
        )
        flux_normal = -mass_change(qn, ps1[i], q_c, ps0[i]) * dx2[i] + flux_left

        # On a skip the C leaves FLUX(I) at its zero initialisation, and the
        # next iteration reads that zero. Dropping this would leak flux across
        # a wind reversal. (Neither the zero nor the outflow-only value is ever
        # read back, because every consumer selects on the face's own sign --
        # but reproduce it anyway.)
        flux_out = jnp.where(
            skip,
            jnp.zeros_like(flux_normal),
            jnp.where(outflow_only, q_c * u_ip * dt * xps[i] * dx0[i], flux_normal),
        )
        return flux_out, (qn, normal, flux_out)

    idx = jnp.arange(first, last + 1)
    _, (qn_fwd, mask_fwd, flux_fwd) = lax.scan(_forward, seed_up, idx, unroll=unroll)

    # flux_up[j] is the flux through face u[j+1] as computed by the forward
    # sweep, for j = 0..n-2; index 0 is the boundary seed.
    flux_up = jnp.concatenate([seed_up[None], flux_fwd], axis=0)

    # --------------------------------------------------------------- backward
    # Pre-loop inflow from the right boundary cell (advection.cpp:103). Note
    # the C uses U(IDX), the boundary cell's inner face, not U(IDP).
    seed_dn = jnp.where(
        u[n - 1] < 0,
        q[n - 1] * u[n - 1] * dt * xps[n - 1] * dx0[n - 1],
        jnp.zeros_like(q[n - 1]),
    )

    def _backward(carry, i):
        flux_dn_above, em = carry
        u_i, u_ip = u[i], u[i + 1]
        q_c = q[i]

        # The flux through this cell's right face was computed by whichever
        # sweep owns that face's sign.
        flux_right = jnp.where(u_ip >= 0, flux_up[i], flux_dn_above)
        # Its left face is positive in the convergence branch, so the forward
        # sweep necessarily computed it.
        flux_left_up = flux_up[i - 1]

        negative = u_i < 0
        converging = (~negative) & (u_ip < 0)

        # advection.cpp:108-117 -- inflow through both faces. The flux-limited
        # inflow need not match the clipped concentration change, and the
        # residual is REAM's EM.
        qn_conv = clamp(
            vcmin[i],
            vcmax[i],
            q_c * ps0[i] / ps1[i] + (-flux_right + flux_left_up) / (ps1[i] * dx2[i]),
        )
        ax = flux_left_up - flux_right
        bx = mass_change(qn_conv, ps1[i], q_c, ps0[i]) * dx2[i]
        counted = converging
        if em_cells is not None:
            counted = converging & (i >= em_cells[0]) & (i < em_cells[1])
        em_out = em + jnp.where(counted, (bx - ax) * 100.0 / g, jnp.zeros_like(bx))

        # advection.cpp:119-129 -- negative flow through the left face.
        x1 = dt * jnp.abs(u_i) / dx0[i]
        cf1 = face_value(q_c, q[i + 1], q[i - 1], x1, imxmn[i + 1], imxmn[i - 1])
        cf1 = jnp.where(u_ip >= 0, q_c, cf1)  # outflow-only cell, advection.cpp:127
        qn_neg = clamp(
            vcmin[i],
            vcmax[i],
            (q_c * ps0[i] - x1 * cf1 * xps[i]) / ps1[i] - flux_right / (ps1[i] * dx2[i]),
        )
        flux_left_new = mass_change(qn_neg, ps1[i], q_c, ps0[i]) * dx2[i] + flux_right

        qn = jnp.where(negative, qn_neg, qn_conv)
        carry_out = jnp.where(negative, flux_left_new, jnp.zeros_like(flux_left_new))
        emitted = (qn, negative | converging)
        if return_flux:
            emitted = emitted + (flux_left_new,)
        return (carry_out, em_out), emitted

    (carry_last, em), bwd_out = lax.scan(
        _backward, (seed_dn, jnp.zeros_like(seed_dn)), idx, reverse=True, unroll=unroll
    )
    qn_bwd, mask_bwd = bwd_out[0], bwd_out[1]

    # ---------------------------------------------------------------- combine
    _assert_partition(mask_fwd, mask_bwd)
    qn = jnp.where(mask_fwd, qn_fwd, qn_bwd)
    q_new = q.at[first : last + 1].set(qn)

    scale = 100.0 / g  # REAM hardcodes 9.81 here (advection.cpp:140) against 9.8 in P2M
    if not return_flux:
        # Face u[1]: the forward seed when that face is positive, else the
        # backward sweep's last carry (it finishes at i = 1, which writes
        # exactly this face). Face u[n-1]: the forward sweep's final flux,
        # else the backward seed.
        flux_first = jnp.where(u[1] >= 0, flux_up[0], carry_last) * scale
        flux_last = jnp.where(u[n - 1] >= 0, flux_up[n - 2], seed_dn) * scale
        flux_first, flux_last = _still_ends(u, n, flux_first, flux_last)
        return q_new, em, (flux_first, flux_last)

    # flux_dn[j] is face u[j+1]'s flux from the backward sweep. Step i writes
    # face j = i-1, so the stack covers j = 0..n-3 in order; j = n-2 is the
    # boundary seed.
    flux_dn = jnp.concatenate([bwd_out[2], seed_dn[None]], axis=0)
    face_sign = u[1:n]  # face of flux[j] is u[j+1], j = 0..n-2
    flux = jnp.where(face_sign >= 0, flux_up, flux_dn) * scale
    first_f, last_f = _still_ends(u, n, flux[0], flux[n - 2])
    flux = flux.at[0].set(first_f).at[n - 2].set(last_f)

    return q_new, em, flux


def _still_ends(u, n, flux_first, flux_last):
    """Zero the two end-face fluxes wherever that face's wind is zero (to round-off).

    **Deliberate deviation from REAM.** A face with ``u >= 0`` takes its flux
    from the forward recurrence, a running sum of every upstream cell's mass
    change -- exactly zero at a still face in exact arithmetic, but float32
    round-off of ~1e-7 of the line's mass flux in practice. ``ALPHA`` then
    adds that phantom boundary flux to the line. Only the two fluxes ``ALPHA``
    and the diagnostics read are touched; the cell update is not. See the
    vertical kernel, where the surface face makes this matter in every run.
    """
    zero = jnp.zeros_like(flux_first)
    # "Still" is judged against the line's own wind scale, not against exactly 0.0: a closed
    # boundary built from sin(pi) or a stream function leaves ~1e-32, which is not == 0 but
    # carries no flux. A wind below the working precision's eps times the line maximum moves
    # less than the float32 chain noise this function exists to remove.
    tol = jnp.finfo(u.dtype).eps * jnp.abs(u).max(axis=0)
    return (
        jnp.where(jnp.abs(u[1]) <= tol, zero, flux_first),
        jnp.where(jnp.abs(u[n - 1]) <= tol, zero, flux_last),
    )


def _assert_partition(mask_fwd, mask_bwd):
    """Under ``jit`` this is a no-op; eagerly it checks the two sweeps'
    ownership masks are disjoint and exhaustive, which is the invariant the
    whole two-scan decomposition rests on (the README's scheme summary).
    """
    if isinstance(mask_fwd, jax.core.Tracer):
        return
    import numpy as np

    f, b = np.asarray(mask_fwd), np.asarray(mask_bwd)
    if np.any(f & b):
        raise AssertionError("forward and backward sweeps claim the same cell")
    if not np.all(f | b):
        raise AssertionError("some interior cell is claimed by neither sweep")
