"""Shared primitives of the Walcek (2000) monotone flux-form scheme.

Reference: Walcek, C. J., *Minor flux adjustment near mixing ratio extremes
for simplified yet highly accurate monotonic calculation of tracer advection*,
JGR **105**(D7), 9335-9348, 2000. The implementation follows REAM's
``advection.cpp`` line by line; every function below names the C lines it
mirrors.

The key simplification exploited here: **both sweep directions of both kernels
use the same face interpolation** once it is written in terms of the upwind and
downwind neighbours rather than fixed ``i-1``/``i+1``. That symmetry only holds
because of the hand-applied sign correction at ``advection.cpp:121`` and
``advection.cpp:259`` ("modified by Jianfeng Li"); the original lines, still
present commented out, copy-pasted the positive-wind gradient into the
negative-wind branch. See the README's Deviations section -- the symmetry of this
module is itself the argument that the correction is right, and
``tests/test_walcek_reference.py`` pins it so it cannot silently revert.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

#: ``lax.scan`` unroll factor MINT's sequential sweeps (the two Walcek advection kernels, and the
#: tridiagonal solve when it is longer than :data:`TRIDIAG_FULL_UNROLL_MAX`) use on an
#: accelerator. The sweeps run ``n`` dependent steps over a row of a few tens of thousands of
#: lanes, so on a GPU their cost is the kernel launches of the loop body, not arithmetic.
#: Unrolling cuts the launches. Measured on the full 169x113x35 domain, 249 species, chunk 32 (one
#: RTX 4070 Ti, WSL2), one dyn substep: unroll 1: 1.15 s, 2: 0.73 s, 3: 0.69 s, 5: 0.66 s,
#: 9: 0.63 s, **all bit-identical to 1** (after 1 and 6 substeps, every species; so are 6, 7, 10,
#: 12, 16). 4, 8 and >= 24 are NOT bit-identical (XLA then fuses multiply-adds across
#: iterations: ~1.7e-15 relative after one step, float64 rounding amplified to ~1e-7 in
#: near-zero cells after six), although a little faster. 9 is the fastest bit-identical
#: value measured; which factors stay bit-identical depends on XLA's fusion decisions, so
#: re-check after a JAX upgrade (``tests/test_unroll.py`` pins agreement to rounding, not
#: bit-identity).
#: On the CPU backend the default is 1: nothing is launch-bound there, and the unrolled
#: loop lets XLA's CPU backend contract the multiply-adds that
#: :func:`mass_change`'s barrier exists to keep apart.
SCAN_UNROLL = 9

#: Longest tridiagonal system :func:`default_tridiag_unroll` unrolls completely (on an
#: accelerator). REAM's columns have 35 levels: the whole forward elimination and back
#: substitution then compile to a handful of fused kernels instead of two ~35-iteration loops,
#: still bit-identical to ``unroll=1`` (measured: dyn substep 0.43 -> 0.39 s on top of
#: ``SCAN_UNROLL``). Longer systems fall back to :data:`SCAN_UNROLL` to bound compile time.
TRIDIAG_FULL_UNROLL_MAX = 64


def default_unroll() -> int:
    """The ``unroll=None`` default: :data:`SCAN_UNROLL` on a GPU/accelerator, 1 on the CPU."""
    return 1 if jax.default_backend() == "cpu" else SCAN_UNROLL


def default_tridiag_unroll(n: int) -> int:
    """The ``unroll=None`` default of :func:`~mint.diffusion.tri_solve` for an ``n``-row
    system: all ``n`` rows on an accelerator when ``n <= TRIDIAG_FULL_UNROLL_MAX``, else
    :data:`SCAN_UNROLL`; 1 on the CPU.
    """
    if jax.default_backend() == "cpu":
        return 1
    return int(n) if n <= TRIDIAG_FULL_UNROLL_MAX else SCAN_UNROLL


#: Width of the gradual near-extremum rule that has been tested (``extremum_width=GRADUAL_WIDTH``
#: on :func:`~mint.mint`, :func:`~mint.advect3d` and the two kernels). See :func:`extremum_weights`.
GRADUAL_WIDTH = 0.25

#: Slopes smaller than this fraction of the local value count as flat in the gradual rule, so
#: that round-off on a uniform background cannot decide a weight. Far above float32 round-off
#: (1e-7) and far below any gradient that matters.
GRADUAL_FLAT = 1e-5


__all__ = [
    "GRADUAL_FLAT",
    "GRADUAL_WIDTH",
    "SCAN_UNROLL",
    "TRIDIAG_FULL_UNROLL_MAX",
    "bracket",
    "clamp",
    "default_tridiag_unroll",
    "default_unroll",
    "extremum_flags",
    "extremum_weights",
    "face_value",
    "mass_change",
    "upwind_bounds",
]


def mass_change(qn, ps1, q0, ps0):
    """``qn*ps1 - q0*ps0``, with the two products forced to round first.

    This is the flux increment of both sweeps of both kernels, and it is a
    cancellation: the products are O(q*ps) while their difference is the small
    amount of mass the cell gained or lost. XLA contracts ``a*b - c*d`` into
    ``fma(a, b, -(c*d))``, which leaves the first product **unrounded** and so
    returns that product's rounding error instead of zero when the two
    products are in fact identical. The symptom is a constant field under zero
    wind producing a drifting nonzero flux (a running sum of ~1 ulp per cell)
    where the C reference, compiled ``-ffp-contract=off``, returns exactly
    zero. ``optimization_barrier`` stops the contraction without changing the
    algebra, so the subtraction is exact by Sterbenz whenever the operands are
    close -- which is the case that matters.

    Note the argument order matches the C's ``QN(I)*PS1(I) - Q0(I)*PS0(I)``
    (``advection.cpp:113``); the forward sweep's ``(Q0*PS0 - QN*PS1)`` is the
    negation of this, taken at the call site.
    """
    a = qn * ps1
    b = q0 * ps0
    a, b = lax.optimization_barrier((a, b))
    return a - b


def bracket(x, a, b):
    """Clip ``x`` into the interval spanned by ``a`` and ``b``.

    Mirrors ``min(max(CF, min(Q0(I), Q0(I+1))), max(Q0(I), Q0(I+1)))``
    (``advection.cpp:91``) in the same operation order.
    """
    return jnp.minimum(jnp.maximum(x, jnp.minimum(a, b)), jnp.maximum(a, b))


def clamp(lo, hi, x):
    """Mirrors ``max(VCMIN(I), min(VCMAX(I), x))`` (``advection.cpp:92``).

    Argument order follows the C so the call sites read the same way. ``lo``
    and ``hi`` come from :func:`upwind_bounds`, which guarantees ``lo <= hi``.
    """
    return jnp.maximum(lo, jnp.minimum(hi, x))


def face_value(q_c, q_up, q_dn, x1, imxmn_up, imxmn_dn):
    """Walcek's limited outflow-face mixing ratio (C ``CF1``).

    Parameters
    ----------
    q_c : array
        The cell's own mixing ratio, ``Q0(I)``.
    q_up, q_dn : array
        The **upwind** and **downwind** neighbours in the direction of flow
        through the outflow face. For the positive sweep that is
        ``Q0(I-1)``/``Q0(I+1)``; for the negative sweep ``Q0(I+1)``/``Q0(I-1)``.
    x1 : array
        Courant number of the outflow face, always non-negative (the negative
        sweep passes ``dt*|u|/dx``).
    imxmn_up, imxmn_dn : array of bool, or of float
        Local-extremum flags of those same two neighbours (Walcek's yes/no rule, from
        :func:`extremum_flags`), or their weights in ``[0, 1]`` (the gradual rule, from
        :func:`extremum_weights`). The dtype selects the rule.

    Notes
    -----
    The C applies two conditional overwrites in a fixed order
    (``advection.cpp:88-90``)::

        CF = Q0(I) + X1N
        if (IMXMN(upwind))   CF = Q0(I) + max(1.5, 1.2 + 0.6*X1) * X1N
        if (IMXMN(downwind)) CF = Q0(I) + (1.75 - 0.45*X1)       * X1N

    so when **both** neighbours are flagged the downwind coefficient wins. The
    nested ``where`` reproduces that precedence; flattening it into a single
    two-way select would silently change results at adjacent extrema.

    The C evaluates ``X1N`` and the widened ``CF`` in double (the literals
    ``1.``, ``1.5``, ``1.2``, ``1.75`` are doubles, which promotes the whole
    expression) before rounding back into a ``float`` variable. Here the
    arithmetic stays in the input dtype throughout, which is the intended
    behaviour for a float32 GPU path and costs about one ulp per operation
    against the C reference.

    With weights instead of flags the two overwrites become two blends in the same order,
    ``coef = 1 + w_up*(k_up - 1)`` and then ``coef += w_dn*(k_dn - coef)``, so weights of
    exactly 0 and 1 give the C's coefficients and its precedence, and everything in between
    is continuous.
    """
    x1n = (1.0 - x1) * (q_dn - q_up) / 4.0
    if jnp.asarray(imxmn_dn).dtype != jnp.bool_:
        coef = 1.0 + imxmn_up * (jnp.maximum(1.5, 1.2 + 0.6 * x1) - 1.0)
        coef = coef + imxmn_dn * ((1.75 - 0.45 * x1) - coef)
        return bracket(q_c + coef * x1n, q_c, q_dn)
    coef = jnp.where(
        imxmn_dn,
        1.75 - 0.45 * x1,
        jnp.where(imxmn_up, jnp.maximum(1.5, 1.2 + 0.6 * x1), 1.0),
    )
    return bracket(q_c + coef * x1n, q_c, q_dn)


def extremum_flags(q, first, last, width=None):
    """``IMXMN`` over cells ``first..last`` inclusive, zero-based.

    With ``width`` given this returns :func:`extremum_weights` instead, the gradual rule;
    ``None`` (default) is Walcek's and REAM's yes/no flag, bit for bit.

    Mirrors ``advection.cpp:66`` / ``advection.cpp:210``. Cells outside the
    swept range keep the array's ``false`` initialisation, which matters: the
    sweeps read ``IMXMN(I-1)`` and ``IMXMN(I+1)``, so the first and last
    entries are genuinely consulted and must be ``False`` rather than computed.

    Returns an array of the same leading length as ``q``.
    """
    if width is not None:
        return extremum_weights(q, first, last, width)
    q_c = q[first : last + 1]
    q_m = q[first - 1 : last]
    q_p = q[first + 1 : last + 2]
    inner = (q_c >= jnp.maximum(q_m, q_p)) | (q_c <= jnp.minimum(q_m, q_p))
    return _pad_to(inner, q.shape, first, last, fill=False)


def extremum_weights(q, first, last, width=GRADUAL_WIDTH, flat=GRADUAL_FLAT):
    """The gradual form of ``IMXMN``: how much of a local extremum each cell is, in ``[0, 1]``.

    **A deliberate deviation from Walcek and REAM, off by default.** Walcek's rule is a yes/no
    test, and the two cells beside a flagged cell change their face-value coefficient from 1.0
    to 1.5 or ``1.75 - 0.45*x1`` all at once. Where a maximum sits between two cells, a
    difference of 1e-4 between them therefore decides a change of a few percent, and under a
    steady wind and source the field never settles: it ends in a cycle of some tens of steps,
    1e-3 of the plume's peak per step (the README, "A steady-state jitter"). On a uniform
    background the flag of the cell next to a plume is decided by round-off, with the same
    effect. Sub-steps, precision and the form of the diffusion do not remove either.

    Here the flag is replaced by a weight that follows the two one-sided slopes of the cell,
    ``d1 = q[i] - q[i-1]`` and ``d2 = q[i+1] - q[i]``. With

        s = d1*d2 / max(|d1|, |d2|)**2      (-1 symmetric peak, 0 one side flat, +1 straight slope)

    the weight is ``clip(0.5 - s/(2*width), 0, 1)``: 1 for a clear extremum (the smaller
    slope at least ``width`` of the larger, opposite in sign), 0 for a clearly monotone cell
    (at least ``width`` of the larger, same sign), 0.5 where one side is flat, and linear in
    between. Slopes below ``flat`` times the local value count as zero, so a uniform stretch
    has weight 0.5 whatever its round-off. :func:`face_value` blends Walcek's coefficients
    with the weights, so the scheme is Walcek's wherever cells are clearly one or the other
    and continuous in the mixing ratio everywhere.

    ``width`` trades the two ends: measured on one line of cells with a standing hump,
    0.25 and 0.4 never ended in a cycle (1505 cases each), 0.15 did in 6 and 0.1 in 65;
    moving shapes are closest to Walcek's at 0.25, the tested value
    (:data:`GRADUAL_WIDTH`). A ramp on one side of the tie only does not cure the cycle.

    ``s`` does not change when ``q`` is scaled, so it is formed from slopes normalised by a
    scale that is held constant under differentiation: the value is the same, and the
    derivative stays finite for mixing ratios near the 1e-25 floor in float32, where
    ``1/max(|d1|, |d2|)**2`` itself would overflow.

    Returns an array of ``q``'s dtype and leading length; cells outside ``first..last`` get 0,
    as the flags get ``False``.
    """
    q_c = q[first : last + 1]
    q_m = q[first - 1 : last]
    q_p = q[first + 1 : last + 2]
    d1, d2 = q_c - q_m, q_p - q_c
    level = jnp.maximum(jnp.abs(q_c), jnp.maximum(jnp.abs(q_m), jnp.abs(q_p)))
    big = jnp.maximum(jnp.abs(d1), jnp.abs(d2)) + flat * level + jnp.finfo(q.dtype).tiny
    unit = lax.stop_gradient(1.0 / big)
    s = (d1 * unit) / (big * unit) * ((d2 * unit) / (big * unit))
    inner = jnp.clip(0.5 - s / (2.0 * width), 0.0, 1.0)
    return _pad_to(inner, q.shape, first, last, fill=0.0)


def upwind_bounds(q, u, first, last):
    """``VCMAX``/``VCMIN`` over cells ``first..last`` inclusive, zero-based.

    Mirrors ``advection.cpp:67-73`` / ``advection.cpp:211-217``::

        CK1 = CK2 = Q0(I)
        if (U(I+1) < 0)  CK1 = Q0(I+1)
        if (U(I)  >= 0)  CK2 = Q0(I-1)
        VCMAX(I) = max(Q0(I), max(CK1, CK2))
        VCMIN(I) = min(Q0(I), min(CK1, CK2))

    These bounds are built from **concentrations only** and know nothing about
    the pressure change across the step, which is why they can clip away the
    mass-conserving update ``q*PS0/PS1`` and why ``ALPHA`` is structurally
    necessary at the ``ADVECT`` level. See the README's scheme summary.

    ``u`` is indexed by face: ``u[i]`` is the face between cells ``i-1`` and
    ``i``, so cell ``i`` has faces ``u[i]`` and ``u[i+1]``.
    """
    q_c = q[first : last + 1]
    q_m = q[first - 1 : last]
    q_p = q[first + 1 : last + 2]
    u_i = u[first : last + 1]
    u_ip = u[first + 1 : last + 2]

    ck1 = jnp.where(u_ip < 0, q_p, q_c)
    ck2 = jnp.where(u_i >= 0, q_m, q_c)
    vcmax = jnp.maximum(q_c, jnp.maximum(ck1, ck2))
    vcmin = jnp.minimum(q_c, jnp.minimum(ck1, ck2))
    return (
        _pad_to(vcmax, q.shape, first, last, fill=0.0),
        _pad_to(vcmin, q.shape, first, last, fill=0.0),
    )


def _pad_to(inner, shape, first, last, fill):
    """Place ``inner`` at rows ``first..last`` of an array of shape ``shape``.

    Rows outside the swept range take ``fill``, reproducing the C arrays'
    initialisation. ``shape`` may carry trailing batch axes.
    """
    n = shape[0]
    pre = jnp.full((first,) + inner.shape[1:], fill, dtype=inner.dtype)
    post = jnp.full((n - last - 1,) + inner.shape[1:], fill, dtype=inner.dtype)
    return jnp.concatenate([pre, inner, post], axis=0)
