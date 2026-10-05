"""Implicit Kz vertical diffusion, ported from REAM's ``mint.cpp``.

Three layers, mirroring the C:

* :func:`tri_solve` -- Thomas algorithm without pivoting, REAM's
  ``TRI_SOLVER`` (``emissions.cpp:324``). Two sequential sweeps over the
  column, batched across every other axis.
* :func:`diffuse_column` -- ``TDIFFU_1D`` (``mint.cpp:55``): builds the
  backward-Euler system for ``dC/dt = d/dz(K dC/dz)`` and sub-cycles it
  ``nstep`` times.
* :func:`vertical_diffusion` -- ``TDIFFU_ZYZ`` (``mint.cpp:152``): converts
  mixing ratio to number density, runs every column, and returns a
  **tendency**, not an updated field.

**What is diffused, and a deliberate deviation from REAM.** REAM diffuses the
number density ``C = q * den``: ``dC/dt = d/dz(K dC/dz)``. Its steady state is
a uniform ``C``, so a uniform mixing ratio is *not* kept: over a mixed layer
1 km deep the surface mixing ratio ends about 5% below the layer mean, because
the air thins with height. :func:`vertical_diffusion` and :func:`~mint.mint`
therefore default to the usual form, with the turbulent flux proportional to
the gradient of the mixing ratio,

    d(C h)/dt = F(above) - F(below),   F = K * den_interface * (q_upper - q_lower) / delh,

which conserves ``sum(C*h)`` in the same way and has the uniform mixing ratio
as an exact fixed point. REAM's own form is one switch away:
``vertical_diffusion(..., absolute_molec=True)``, ``mint(...,
diffuse_absolute_molec=True)``. :func:`diffuse_column` is the port of
``TDIFFU_1D`` itself and stays REAM's form unless it is given ``den``; that is
the function the C++ reference corpus is checked against.

Layer ordering is REAM's: index 0 is the model top, index ``nz-1`` the
surface. ``kz[k]`` is the diffusivity at the interface between layers ``k``
and ``k+1``, so ``kz[nz-1]`` is never read.

**The scheme is exactly conservative**, which is worth knowing because REAM
only checks it at runtime and aborts on failure. Writing the implicit matrix
in the original layer order, row ``k`` of REAM's form is

    1 + a_up[k] + a_dn[k]   on the diagonal,
    -a_up[k]                coupling to layer k-1,
    -a_dn[k]                coupling to layer k+1,

with ``a_up[k] = dt*kz[k-1]/h[k]/delh[k]`` and
``a_dn[k] = dt*kz[k]/h[k]/delh[k+1]``. The thickness-weighted column sums
telescope: ``h[j]`` times the diagonal, plus ``h[j-1]`` times the coupling
from above, plus ``h[j+1]`` times the coupling from below, leaves exactly
``h[j]`` because each ``h`` cancels against the ``1/h`` in its own
coefficient. So ``sum(C*h)`` is invariant to round-off, and the row sums
being 1 means a constant profile is an exact fixed point. In the
mixing-ratio form the own terms carry ``rho/den[k]`` and the couplings
``rho/den[k-1]``, ``rho/den[k+1]`` (``rho`` the interface density); since
``h[k]*a_up[k] = h[k-1]*a_dn[k-1]`` still holds, the same column sums
telescope to ``h[j]`` and ``sum(C*h)`` is conserved in exactly the same way,
while the fixed point becomes ``C`` proportional to ``den``. All of this is
asserted in ``tests/test_diffusion.py`` and
``tests/test_float32_conservation.py`` rather than left to a runtime warning.

**Precision default differs from REAM deliberately.** REAM runs this in
float64 (``dvec1`` throughout, ``TDIFFU_1D``'s arguments included); the solve
here defaults to **float32**, which is 2.6x faster on a bandwidth-bound kernel.

Used naively that would cost a *systematic* 0.35% tracer-mass drift per model
year, because a float32 matrix is not conservative and the same broken operator
is reapplied every step. The cure is to keep the **state** in float64 while the
**solve** runs in float32, with the per-column mass rescale on (the default):
that restores exact conservation, measured at 4e-12 per model year.
:func:`diffuse_column`'s ``conserve_mass`` documents the decomposition that
establishes this. Pass ``dtype=jnp.float64`` for REAM's own arithmetic; the
reference tests do.

Two REAM behaviours that belong to the caller, not here, and are handled in
``driver.py`` alongside the rest of ``MINT``:

* ``MINT`` applies the tendency over ``K = TOPK..KX`` (``mint.cpp:400``) --
  note ``TOPK``, one layer *more* than the horizontal advection's
  ``TOPK+1..KX``, and over every column including the lateral boundaries,
  which the later ``Q_BOUND`` restore then overwrites.
* ``mint.cpp:404`` aborts the run if the update drives a tracer negative.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from .advection.face_value import default_tridiag_unroll

__all__ = ["DiffusionMet", "diffuse_column", "tri_solve", "vertical_diffusion"]

NSTEP_REAM = 3  # TDIFFU_ZYZ's hardcoded sub-cycle count (mint.cpp:185)


class DiffusionMet(NamedTuple):
    """Met fields the Kz diffusion needs, in REAM's units.

    Attributes
    ----------
    dzq : ``(nx, ny, nz)``
        C ``DZQ``, geometric layer thickness in metres
        (``intrdat.cpp:807``, hydrostatic from ``T`` and the pressures).
    xzb : ``(nx, ny, nz)``
        C ``XZB``, turbulent exchange coefficient in m2/s, read from WRF and
        time-interpolated. ``xzb[..., k]`` acts on the interface between
        layers ``k`` and ``k+1``.
    den : ``(nx, ny, nz)``
        C ``DEN``, air number density (molec/m3, ``intrdat.cpp:809``). Used
        only to convert mixing ratio to a concentration and back, so its
        units cancel; it must simply be the same field on both conversions.
    """

    dzq: object
    xzb: object
    den: object


def tri_solve(above, below, diag, rhs, *, unroll=None):
    """Solve a tridiagonal system by the Thomas algorithm, no pivoting.

    Mirrors ``TRI_SOLVER`` (``emissions.cpp:324``) operation for operation,
    including the absence of pivoting: REAM's matrix is diagonally dominant by
    construction (the diagonal is ``1`` plus the magnitudes of both
    off-diagonals), so pivoting is unnecessary and adding it would change
    results.

    Parameters
    ----------
    above : ``(n-1, ...)``
        Super-diagonal; ``above[i]`` is in row ``i``, multiplying ``x[i+1]``.
    below : ``(n-1, ...)``
        Sub-diagonal; ``below[i]`` is in row ``i+1``, multiplying ``x[i]``.
    diag : ``(n, ...)``
    rhs : ``(n, ...)``

    Returns
    -------
    ``(n, ...)`` solution.

    Notes
    -----
    The C mutates ``DIAGNOL`` and ``CONSTANT`` in place, which is why it
    rebuilds the matrix on every sub-cycle. This is pure, so the caller builds
    the matrix once and calls this repeatedly -- exactly equivalent, since the
    coefficients do not depend on the right-hand side.
    """
    # The scan body indexes these with a traced counter, so they must be JAX
    # arrays; accept numpy at the call sites and in tests.
    above, below, diag, rhs = (jnp.asarray(a) for a in (above, below, diag, rhs))
    n = diag.shape[0]
    unroll = default_tridiag_unroll(n) if unroll is None else unroll
    if above.shape[0] != n - 1 or below.shape[0] != n - 1:
        raise ValueError(
            f"above/below must have length n-1 = {n - 1}, got {above.shape[0]}/{below.shape[0]}"
        )

    def eliminate(carry, i):
        d, c = carry
        temp = below[i] / d
        d_next = diag[i + 1] - above[i] * temp
        c_next = rhs[i + 1] - c * temp
        return (d_next, c_next), (d_next, c_next)

    idx = jnp.arange(n - 1)
    _, (d_rest, c_rest) = lax.scan(eliminate, (diag[0], rhs[0]), idx, unroll=unroll)
    d = jnp.concatenate([diag[:1], d_rest], axis=0)
    c = jnp.concatenate([rhs[:1], c_rest], axis=0)

    x_last = c[n - 1] / d[n - 1]

    def substitute(x_next, i):
        x = (c[i] - above[i] * x_next) / d[i]
        return x, x

    _, x_rest = lax.scan(substitute, x_last, idx, reverse=True, unroll=unroll)
    return jnp.concatenate([x_rest, x_last[None]], axis=0)


def diffuse_column(
    cinit,
    layerh,
    kz,
    dt,
    nstep=NSTEP_REAM,
    *,
    dtype=None,
    conserve_mass=None,
    keep_from=0,
    unroll=None,
    den=None,
):
    """Backward-Euler Kz diffusion of a column, REAM's ``TDIFFU_1D``.

    Parameters
    ----------
    cinit : ``(n, ...)``
        Initial concentration. Any unit of quantity per volume; the solve is
        linear in it.
    layerh : ``(n, ...)``
        Layer thickness (C ``LAYERH``, metres).
    kz : ``(n, ...)``
        Diffusivity at the interface below each layer (C ``KZ1D``, m2/s).
        The last entry is unused.
    dt : scalar
        Total time to diffuse (C ``TIMETOTAL``).
    nstep : int
        Sub-cycles; REAM's ``TDIFFU_ZYZ`` passes 3.
    dtype : dtype, optional
        Working precision. **Defaults to float32**, which is 2.6x faster on a
        bandwidth-bound kernel; pass float64 for REAM's own arithmetic
        (``dvec1`` throughout). See the README's scheme summary for the measured accuracy.
    conserve_mass : bool, optional
        Rescale each column so ``sum(C*layerh)`` is preserved. Defaults to on
        whenever the solve dtype is not float64, off in float64 (where the
        operator already conserves and the rescale would be a needless
        deviation from REAM).

        **Why this is needed, measured.** The scheme is exactly conservative in
        exact arithmetic (module docstring), but that identity relies on exact
        cancellation: the diagonal is ``1 + a_up + a_dn`` while the
        off-diagonals are ``-a_up`` and ``-a_dn``. Rounding
        ``1 + a_up + a_dn`` to float32 destroys it -- the matrix's
        thickness-weighted column sums then deviate from the layer thickness by
        up to **6.8e-7** instead of 6.1e-16. And because ``kz``, ``layerh`` and
        ``dt`` do not change between steps, that same broken operator is
        applied every step, so the error repeats with the same sign and
        accumulates **linearly**: measured per-step drift -3.3e-8 with
        ``|sum| / sum|.| = 0.9998``, i.e. -0.35% of tracer mass per model year.

        It is **not** the state quantisation. A float64 solve with the state
        stored in float32 drifts only 1.7e-10 per step and is random-signed
        (ratio 0.09), 200x smaller and accumulating as sqrt(N) rather than N.

        **The fix, and why the dtypes must differ.** Hand this function a
        float64 ``cinit`` and let the solve run in float32: the mass sums and
        the ratio are computed in float64 and the rescale multiply lands in the
        state dtype, so conservation is restored exactly -- measured +4.4e-12
        per model year, matching a full float64 run. If the state itself is
        float32 the rescale multiply rounds and only reaches -0.30%/year, which
        is why an earlier float32-throughout attempt appeared to fail.
    keep_from : int
        First layer whose result the caller keeps; layers ``0..keep_from-1``
        are solved (they are part of the implicit system) but will be thrown
        away, as ``MINT``'s boundary restore throws away the held top layers.
        Default 0, the whole column.

        This matters only for the rescale. A whole-column rescale spreads the
        float32 correction over every layer, including the ones the caller
        then overwrites -- so whenever those hold tracer, the part of the
        correction that landed on them is lost and the kept layers carry an
        unbalanced remainder every step: measured +4e-9 per step (4e-4 per
        model year) with a well-mixed tracer and ``kz = 0`` into the held
        layer. With ``keep_from > 0`` the rescale is computed over and applied
        to the kept layers only, onto their initial mass **plus the exchange
        across the interface above them**. For backward Euler that exchange
        is exact and local: summing the kept rows telescopes every internal
        interface away and leaves ``dt_sub*kz*(C[kf-1] - C[kf])/delh`` per
        sub-cycle, evaluated from the sub-cycle's own solution. With ``kz``
        zero there it is exactly zero, so the kept layers conserve to float64;
        with ``kz`` nonzero REAM's genuine top-boundary sink is kept, to
        float32 accuracy in the flux.
    den : ``(n, ...)``, optional
        Air density of every layer (any unit; only ratios are used). Not given
        (default): REAM's ``TDIFFU_1D``, the flux follows the gradient of ``C``. Given
        (as :func:`vertical_diffusion` does by default):
        the flux across an interface is ``K * den_interface * (C/den above -
        C/den below) / delh`` with ``den_interface`` the mean of the two layers,
        so a column with ``C`` proportional to ``den`` (a uniform mixing ratio)
        is an exact fixed point. ``sum(C*layerh)`` is conserved either way: each
        interface's flux leaves one layer and enters the other.

    Returns
    -------
    cfinal : ``(n, ...)``
    mass_rel_change : ``(...)``
        Relative error in ``sum(C*layerh)`` **as the solve produced it**,
        before ``conserve_mass`` rescales it away -- over the whole column, or
        with ``keep_from > 0`` over the kept layers against their initial mass
        plus the exchange from above. So this is the diagnostic
        of how much the rescale had to correct: float64 round-off in a float64
        solve, and ~1e-7 in a float32 one. Reading it after the rescale would
        just return zero and tell you nothing. REAM compares the same quantity
        against a 2% tolerance and calls ``exit(0)`` (``mint.cpp:143``).
    """
    n = layerh.shape[0]
    if n < 2:
        raise ValueError(f"need at least 2 layers, got {n}")
    kf = int(keep_from)
    if not 0 <= kf < n:
        raise ValueError(f"keep_from must be in [0, {n - 1}], got {keep_from}")
    work = jnp.float32 if dtype is None else dtype
    # On by default whenever the solve is not float64; in float64 the operator
    # already conserves to 6e-16 and the rescale would be a gratuitous
    # deviation from REAM, so it stays off there.
    fix_mass = (
        (jnp.dtype(work) != jnp.dtype(jnp.float64))
        if conserve_mass is None
        else bool(conserve_mass)
    )
    # The STATE dtype is whatever the caller handed in; only the solve runs in
    # `work`. Keeping them separate is what makes the mass rescale effective --
    # see the note on `conserve_mass`.
    cinit = jnp.asarray(cinit)
    layerh = jnp.asarray(layerh)
    state = cinit.dtype
    # Keep the original `layerh` for the mass bookkeeping and use a separate
    # cast copy for the solve. Rebinding it to `work` would round the layer
    # thicknesses, and then the rescale would conserve the wrong quantity --
    # that mistake cost five orders of magnitude of drift.
    kz_hi = jnp.asarray(kz)
    cinit_w, layerh_w, kz = (jnp.asarray(a, work) for a in (cinit, layerh, kz))
    delt = jnp.asarray(dt, work) / nstep

    # DELH(K) = (LAYERH(K) + LAYERH(K-1))/2, the centre-to-centre distance;
    # DELH(1) = 0 in the C and is never divided by (mint.cpp:105-108).
    delh = (layerh_w[1:] + layerh_w[:-1]) / 2.0

    # Couplings in the original layer order. a_up[k] links layer k to k-1 and
    # is defined for k = 1..n-1; a_dn[k] links k to k+1, for k = 0..n-2.
    a_up = delt * kz[:-1] / layerh_w[1:] / delh
    a_dn = delt * kz[:-1] / layerh_w[:-1] / delh

    zero = jnp.zeros_like(a_up[:1])
    if den is None:
        # REAM: every coupling acts on C itself.
        up_own = up_other = a_up
        dn_own = dn_other = a_dn
    else:
        # Mixing-ratio form. Interface i lies between layers i and i+1 and has
        # density rho_i = (den[i] + den[i+1])/2. The flux K*rho_i*(C[i]/den[i] -
        # C[i+1]/den[i+1])/delh puts rho_i/den[own] on a layer's diagonal and
        # rho_i/den[other] on its coupling to the neighbour; h[k]*a_up[k] =
        # h[k-1]*a_dn[k-1] as before, so the thickness-weighted column sums
        # still telescope to h (conservation), and C = den solves every row
        # exactly (a uniform mixing ratio does not move).
        den_w = jnp.asarray(den, work)
        rho = (den_w[1:] + den_w[:-1]) / 2.0
        up_own, up_other = a_up * rho / den_w[1:], a_up * rho / den_w[:-1]
        dn_own, dn_other = a_dn * rho / den_w[:-1], a_dn * rho / den_w[1:]
    diag_fwd = 1.0 + jnp.concatenate([zero, up_own]) + jnp.concatenate([dn_own, zero])

    # The C flips the column before solving ("flip the layer to make it
    # straight-forward", mint.cpp:113), so the elimination runs from the
    # surface upwards. Reproduced, because Thomas is exact only up to round-off
    # and the direction sets which round-off you get.
    above = -up_other[::-1]
    below = -dn_other[::-1]
    diag = diag_fwd[::-1]

    # Mass sums always accumulate in float64, even when the solve is float32:
    # they are the one place precision decides whether a long run conserves.
    # Same rule as advection's ALPHA (the README's Precision section).
    hi = jnp.float64
    hj = jnp.asarray(layerh, hi)
    if kf > 0:
        # Exchange into the kept layers across the interface above layer kf,
        # per sub-cycle: h[kf]*a_up[kf]*(C[kf-1] - C[kf]) of the new solution,
        # with h*a_up = dt_sub*kz[kf-1]/delh[kf-1]. See `keep_from`.
        coef = (
            (jnp.asarray(dt, hi) / nstep)
            * jnp.asarray(kz_hi[kf - 1], hi)
            / ((hj[kf] + hj[kf - 1]) / 2.0)
        )
        if den is not None:
            # The same interface flux in the mixing-ratio form:
            # coef*rho*(C[kf-1]/den[kf-1] - C[kf]/den[kf]).
            den_hi = jnp.asarray(den, hi)
            coef = coef * (den_hi[kf] + den_hi[kf - 1]) / 2.0
            den_above, den_kept = den_hi[kf - 1], den_hi[kf]
        exchange = jnp.zeros(cinit.shape[1:], hi)

    # When the solve is narrower than the state, its result is used as an
    # *increment* on the state, C + (x_work - C_work): a layer the solve leaves
    # alone then comes back bit-identical instead of re-rounded to float32, and
    # the float32 error scales with the change rather than the value. In a
    # float64 solve this is skipped and the result is REAM's own.
    split = jnp.dtype(work) != jnp.dtype(state)
    cinit_hi = jnp.asarray(cinit, hi)

    def widen(x_work, k):
        """Layer ``k`` of a work-precision solution, in float64."""
        if split:
            return cinit_hi[k] + jnp.asarray(x_work - cinit_w[k], hi)
        return jnp.asarray(x_work, hi)

    rhs = cinit_w[::-1]
    for _ in range(nstep):
        # RTHD of the next sub-cycle is CONC1 flipped, and CONC1 is the
        # solution flipped, so the two flips cancel: the solution is the next
        # right-hand side directly.
        rhs = tri_solve(above, below, diag, rhs, unroll=unroll)
        if kf > 0:
            # layer k sits at n-1-k in the flipped solution
            c_above, c_kept = widen(rhs[n - kf], kf - 1), widen(rhs[n - 1 - kf], kf)
            if den is None:
                exchange = exchange + coef * (c_above - c_kept)
            else:
                exchange = exchange + coef * (c_above / den_above - c_kept / den_kept)
    sol = rhs[::-1]
    if split:
        cfinal = jnp.asarray(cinit, state) + jnp.asarray(sol - cinit_w, state)
    else:
        cfinal = jnp.asarray(sol, state)

    # The mass the operator should leave in the kept layers: all of it for the
    # whole column, or the kept part plus what crossed into it from above.
    m0 = jnp.sum(jnp.asarray(cinit[kf:], hi) * hj[kf:], axis=0)
    target = m0 + exchange if kf > 0 else m0
    m1 = jnp.sum(jnp.asarray(cfinal[kf:], hi) * hj[kf:], axis=0)
    ok = target != 0
    one = jnp.ones_like(target)
    rel = jnp.where(ok, (m1 - target) / jnp.where(ok, target, one), 0.0)
    if fix_mass:
        # Scale back onto the mass the operator should have preserved. Guarded
        # for an empty column, where there is nothing to rescale. The multiply
        # lands in the STATE dtype, so this is exact only if the state is
        # float64 -- which is the whole design (see `conserve_mass`). Only the
        # kept layers are rescaled; see `keep_from`.
        good = ok & (m1 != 0)
        ratio = jnp.where(good, target / jnp.where(good, m1, one), one).astype(state)
        cfinal = cfinal.at[kf:].multiply(ratio) if kf > 0 else cfinal * ratio
    return cfinal, rel


def vertical_diffusion(
    q,
    met,
    dt,
    *,
    nstep=NSTEP_REAM,
    tendency_dtype=None,
    dtype=None,
    conserve_mass=None,
    keep_from=0,
    unroll=None,
    # Keep False (None means the same): the flux then follows the gradient of the mixing ratio.
    # True is REAM's diffusion of the absolute number of molecules per volume, for tests
    # against REAM only.
    absolute_molec=False,
):
    """The Kz diffusion tendency for every column, after REAM's ``TDIFFU_ZYZ``.

    By default the flux follows the gradient of the mixing ratio, which is a
    deliberate deviation from REAM (module docstring); ``absolute_molec=True``
    is ``TDIFFU_ZYZ`` itself.

    Parameters
    ----------
    q : array ``(nx, ny, nz, nt)``
        Mixing ratio, volume/volume.
    met : :class:`DiffusionMet`
    dt : scalar
        C ``DTIN``. Note this appears twice and not symmetrically: it is the
        time diffused *and* the divisor that turns the increment into a rate,
        so the returned tendency is exact only if the caller applies it over
        the same ``dt``.
    nstep : int
        Sub-cycles per call. REAM hardcodes 3.
    tendency_dtype : dtype, optional
        Defaults to float32, because REAM's ``QMTEN`` is declared ``fvec3``
        and so the tendency is rounded to single precision before ``MINT``
        applies it (``mint.cpp:400``). Pass float64 to keep the full result.
    dtype : dtype, optional
        Working precision of the **solve only**; the mixing-ratio state stays
        in float64. Defaults to float32; pass float64 for REAM's arithmetic.
        See :func:`diffuse_column`.
    conserve_mass : bool, optional
        Forwarded to :func:`diffuse_column`. Default true, and required for
        the float32 solve to conserve mass -- see that function's note.
    keep_from : int
        First layer whose tendency the caller keeps; forwarded to
        :func:`diffuse_column`, which then rescales only layers
        ``keep_from..``. :func:`~mint.mint` passes ``topk``,
        the first layer its boundary restore does not overwrite.
    absolute_molec : bool, optional
        **Keep it False unless you are testing against REAM.** False (default; ``None`` is
        the same): the flux follows the gradient of the mixing ratio (module docstring), so a
        uniform mixing ratio stays uniform. True: REAM's scheme, the absolute number of
        molecules per volume is diffused and a uniform mixing ratio drifts toward a uniform
        number density. ``sum(q*den*dzq)`` of a column is conserved either way.

    Returns
    -------
    tendency : array ``(nx, ny, nz, nt)``
        ``(mr_after - mr_before)/dt``, per second. Every column is computed,
        including the lateral boundaries, as in REAM.
    mass_rel_change : array ``(nx, ny, nt)``
        Per-column relative mass error of the solve, before the rescale, from
        :func:`diffuse_column` (over layers ``keep_from..``).
    """
    q = jnp.asarray(q)
    if q.ndim != 4:
        raise ValueError(f"q must be (nx, ny, nz, ntracer), got shape {q.shape}")
    work = jnp.float32 if dtype is None else dtype
    # The mixing-ratio bookkeeping stays in float64: the tendency is a
    # difference of two nearly equal mixing ratios, and the mass rescale is
    # only exact in the state dtype. Only the tridiagonal solve drops to
    # `work`, and that is where the traffic is (~6 column stacks against 1).
    hi = jnp.float64
    dzq, xzb, den = (jnp.asarray(a, hi) for a in (met.dzq, met.xzb, met.den))
    if dzq.shape != q.shape[:3] or xzb.shape != q.shape[:3] or den.shape != q.shape[:3]:
        raise ValueError(
            f"met fields must be {q.shape[:3]}; got dzq {dzq.shape}, "
            f"xzb {xzb.shape}, den {den.shape}"
        )

    out_dtype = jnp.float32 if tendency_dtype is None else tendency_dtype

    # Layer axis to the front; the met fields take a singleton tracer axis so
    # they broadcast against q.
    mr0 = jnp.moveaxis(jnp.asarray(q, hi), 2, 0)
    den_k = jnp.moveaxis(den, 2, 0)[..., None]
    layerh = jnp.moveaxis(dzq, 2, 0)[..., None]
    kz = jnp.moveaxis(xzb, 2, 0)[..., None]

    cfinal, rel = diffuse_column(
        mr0 * den_k,
        layerh,
        kz,
        dt,
        nstep,
        dtype=work,
        conserve_mass=conserve_mass,
        keep_from=keep_from,
        unroll=unroll,
        den=None if absolute_molec else den_k,
    )
    mr1 = cfinal / den_k

    tendency = (mr1 - mr0) / jnp.asarray(dt, hi)
    return jnp.moveaxis(tendency, 0, 2).astype(out_dtype), rel
