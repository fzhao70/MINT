"""``vadvct``: REAM's vertical Walcek sweep (``advection.cpp:145``), batched.

Same scheme as :mod:`.walcek_h` but different bookkeeping, which is why it is a
separate kernel rather than a flag on one (the README's scheme summary):

* Fluxes are per unit area. The horizontal kernel carries factors of ``DX0``
  and ``DX2 = DX0**2``; here the geometry enters only as a division by
  ``DZ0 = DP/PSB`` (a sigma thickness), and the flux term sits *inside* the
  division by ``PS1`` instead of beside it.
* The swept range runs to the bottom of the model. The production caller
  passes ``KE = KX = KDX`` (``advection.cpp:457,693``), so zero-based cells
  ``1..n-1`` are all updated and only cell ``0`` -- the model top -- is held
  fixed. Note ``K = 1`` is the top in REAM: fields are flipped on read.
* A fake layer of zero concentration is appended below the last cell
  (C ``Q0(KDP) = 0.0``, ``advection.cpp:196``) to serve as the lower boundary.
* The upward seed tests ``W(KBx) > 0`` strictly, where the horizontal kernel
  tests ``U(2) >= 0``. There is no downward seed at all.
* No ``*100/9.81`` on the fluxes and none on ``EM``; the caller applies
  ``P2M`` and the map-scale factor instead.
* ``W`` is ``-WB``: Walcek's positive direction runs top-to-surface, opposite
  to REAM's. The caller negates; this kernel takes ``w`` already negated.

``advection.cpp:230-231`` assigns ``FLUX(I)`` twice in the outflow-only branch;
the first assignment is dead and only the second (with ``/DZ0``) is
reproduced here.
"""

from __future__ import annotations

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
from .walcek_h import _assert_partition

__all__ = ["vadvct"]


def vadvct(q, w, dz0, ps0, ps1, zps, dt, *, return_flux=True, unroll=None, extremum_width=None):
    """One vertical Walcek sweep.

    Parameters
    ----------
    q : array ``(n, ...)``
        Mixing ratio, ``q[0]`` the model top. Row ``0`` is the boundary and
        comes back unchanged; rows ``1..n-1`` are all updated.
    w : array ``(n+1, ...)``
        Face-normal vertical velocity, **already negated** (``-WB``).
        ``w[i]`` is the face between cells ``i-1`` and ``i``. The production
        caller sets the last entry to zero.
    dz0 : array ``(n, ...)``
        Sigma thickness, ``DP/PSB`` in REAM.
    ps0, ps1 : array ``(n, ...)``
        Layer pressure thickness before and after this sweep.
    zps : array ``(n, ...)``
        Upwind-cell pressure (C ``ZPS``).
    dt : scalar
        Sweep timestep.
    return_flux : bool
        As in :func:`~mint.advection.walcek_h.advect1d`: when false,
        return only the pair ``(flux_first, flux_last)`` that ``ALPHA`` needs,
        so the backward stack and the assembled array are never materialised.
    unroll : int
        ``lax.scan`` unroll factor, as in :func:`~mint.advection.walcek_h.advect1d`.
    extremum_width : float, optional
        ``None`` (default): Walcek's yes/no near-extremum rule, REAM's, bit for bit. A number
        (:data:`~mint.GRADUAL_WIDTH`, 0.25, is the tested one): the gradual rule of
        :func:`~mint.advection.face_value.extremum_weights`, which removes the steady-state
        jitter of a standing maximum (here the fake zero layer below the
        surface is the surface cell's lower neighbour, as it is for the flag) and the round-off flicker beside a uniform background.

    Returns
    -------
    q_new : array ``(n, ...)``
        Updated mixing ratio; row ``0`` untouched.
    em : array ``(...)``
        Mass error at convergence cells, **unscaled** (unlike the horizontal
        kernel, which folds in ``*100/9.81``).
    flux : array ``(n, ...)`` or tuple
        Face fluxes, ``flux[i]`` through face ``w[i+1]``, unscaled; or the pair
        ``(flux_first, flux_last)`` when ``return_flux`` is false.
    """
    unroll = default_unroll() if unroll is None else unroll
    n = q.shape[0]
    if n < 3:
        raise ValueError(f"need at least 3 cells, got {n}")
    if w.shape[0] != n + 1:
        raise ValueError(f"w must have length n+1 = {n + 1} (face-indexed), got {w.shape[0]}")

    first, last = 1, n - 1  # C I = KBx..KE with KBx = 2, KE = KDX

    # The scan bodies index these with a traced counter, so they must be JAX
    # arrays; accept numpy input for convenience at the call sites and tests.
    q, w, dz0, ps0, ps1, zps = map(jnp.asarray, (q, w, dz0, ps0, ps1, zps))

    # The fake zero-concentration layer below the bottom cell, C Q0(KDP).
    q_ext = jnp.concatenate([q, jnp.zeros_like(q[:1])], axis=0)

    imxmn = extremum_flags(q_ext, first, last, extremum_width)
    vcmax, vcmin = upwind_bounds(q_ext, w, first, last)

    # ---------------------------------------------------------------- forward
    # advection.cpp:222 -- note the strict ``> 0`` and the division by DZ0.
    seed_up = jnp.where(w[1] > 0, q_ext[0] * w[1] * dt * zps[0] / dz0[0], jnp.zeros_like(q_ext[0]))

    def _forward(flux_above, i):
        w_i, w_ip = w[i], w[i + 1]
        q_c = q_ext[i]

        skip = w_ip < 0
        outflow_only = (w_i < 0) & ~skip
        normal = (w_i >= 0) & ~skip

        x1 = dt * w_ip / dz0[i]
        cf1 = face_value(q_c, q_ext[i - 1], q_ext[i + 1], x1, imxmn[i - 1], imxmn[i + 1])
        qn = clamp(
            vcmin[i],
            vcmax[i],
            (q_c * ps0[i] - x1 * cf1 * zps[i] + flux_above) / ps1[i],
        )
        flux_normal = -mass_change(qn, ps1[i], q_c, ps0[i]) + flux_above

        flux_out = jnp.where(
            skip,
            jnp.zeros_like(flux_normal),
            jnp.where(outflow_only, q_c * w_ip * dt * zps[i] / dz0[i], flux_normal),
        )
        return flux_out, (qn, normal, flux_out)

    idx = jnp.arange(first, last + 1)
    _, (qn_fwd, mask_fwd, flux_fwd) = lax.scan(_forward, seed_up, idx, unroll=unroll)

    # flux_up[j] is face w[j+1]'s flux from the forward sweep, j = 0..n-1.
    flux_up = jnp.concatenate([seed_up[None], flux_fwd], axis=0)

    # --------------------------------------------------------------- backward
    # No pre-loop seed here: if the bottom face has negative flow, the C
    # leaves FLUX(KE) at its zero initialisation and the sweep reads that zero.
    zero = jnp.zeros_like(seed_up)

    def _backward(carry, i):
        flux_dn_below, em = carry
        w_i, w_ip = w[i], w[i + 1]
        q_c = q_ext[i]

        flux_out_face = jnp.where(w_ip >= 0, flux_up[i], flux_dn_below)
        flux_in_face = flux_up[i - 1]

        negative = w_i < 0
        converging = (~negative) & (w_ip < 0)

        qn_conv = clamp(
            vcmin[i],
            vcmax[i],
            (q_c * ps0[i] - flux_out_face + flux_in_face) / ps1[i],
        )
        ax = flux_in_face - flux_out_face
        bx = mass_change(qn_conv, ps1[i], q_c, ps0[i])
        em_out = em + jnp.where(converging, bx - ax, jnp.zeros_like(bx))

        x1 = dt * jnp.abs(w_i) / dz0[i]
        cf1 = face_value(q_c, q_ext[i + 1], q_ext[i - 1], x1, imxmn[i + 1], imxmn[i - 1])
        cf1 = jnp.where(w_ip >= 0, q_c, cf1)
        qn_neg = clamp(
            vcmin[i],
            vcmax[i],
            (q_c * ps0[i] - flux_out_face - x1 * cf1 * zps[i]) / ps1[i],
        )
        flux_new = mass_change(qn_neg, ps1[i], q_c, ps0[i]) + flux_out_face

        qn = jnp.where(negative, qn_neg, qn_conv)
        carry_out = jnp.where(negative, flux_new, jnp.zeros_like(flux_new))
        emitted = (qn, negative | converging)
        if return_flux:
            emitted = emitted + (flux_new,)
        return (carry_out, em_out), emitted

    (carry_last, em), bwd_out = lax.scan(_backward, (zero, zero), idx, reverse=True, unroll=unroll)
    qn_bwd, mask_bwd = bwd_out[0], bwd_out[1]

    # ---------------------------------------------------------------- combine
    _assert_partition(mask_fwd, mask_bwd)
    qn = jnp.where(mask_fwd, qn_fwd, qn_bwd)
    q_new = q.at[first : last + 1].set(qn)

    if not return_flux:
        # Face w[1] is the forward seed when positive, else the backward
        # sweep's last carry (it finishes at i = 1, which writes that face).
        # Face w[n] is written only by the forward sweep; the C leaves it zero
        # when that wind is negative, which `zero` reproduces.
        flux_first = jnp.where(w[1] >= 0, flux_up[0], carry_last)
        flux_last = jnp.where(w[n] >= 0, flux_up[n - 1], zero)
        flux_first, flux_last = _still_ends(w, n, flux_first, flux_last)
        return q_new, em, (flux_first, flux_last)

    # Step i writes face j = i-1, covering j = 0..n-2. Face n-1 is written only
    # by the forward sweep; when its wind is negative the C leaves it zero.
    flux_dn = jnp.concatenate([bwd_out[2], zero[None]], axis=0)
    face_sign = w[1 : n + 1]  # face of flux[j] is w[j+1], j = 0..n-1
    flux = jnp.where(face_sign >= 0, flux_up, flux_dn)
    first_f, last_f = _still_ends(w, n, flux[0], flux[n - 1])
    flux = flux.at[0].set(first_f).at[n - 1].set(last_f)

    return q_new, em, flux


def _still_ends(w, n, flux_first, flux_last):
    """Zero the two end-face fluxes wherever that face's wind is zero (to round-off).

    **Deliberate deviation from REAM.** A face with ``w >= 0`` takes its flux
    from the forward recurrence, which reaches it as a running sum of every
    upstream cell's mass change. In exact arithmetic that sum is zero at a
    still face; in float32 it is round-off of ~1e-7 of the column's mass
    flux. The surface face ``w[n]`` is still by construction in every run,
    so REAM reports a phantom surface flux every step, and ``ALPHA`` then
    injects it into the column: measured 1.7e-9 of the domain mass per step,
    ~2e-4 per model year, against 1e-19 in float64. Only the two fluxes
    ``ALPHA`` and the diagnostics read are touched; the cell update is not.
    """
    zero = jnp.zeros_like(flux_first)
    tol = jnp.finfo(w.dtype).eps * jnp.abs(w).max(axis=0)  # see walcek_h._still_ends
    return (
        jnp.where(jnp.abs(w[1]) <= tol, zero, flux_first),
        jnp.where(jnp.abs(w[n]) <= tol, zero, flux_last),
    )
