"""``mint``: the transport driver, matching REAM's ``MINT`` (``mint.cpp:221``).

REAM calls ``MINT(tracer, t)`` once per transported tracer; this does every
tracer in one call, which is the whole point of the port, but the stage order,
the index ranges and the clipping thresholds are REAM's.

What one call does, in order:

1. Save the boundary values -- the outer rings in ``x`` and ``y`` and the top
   ``topk`` layers (C ``Q_BOUND``, ``mint.cpp:269-290``). These are not ghost
   cells; REAM simply restores them at the end, so transport may scribble on
   them in between.
2. Floor the whole field at ``1e-25`` (``mint.cpp:306-313``).
3. Per sub-step: :func:`~mint.advection.advect3d`, then floor
   negatives at ``1e-20`` over ``k = topk-1 ..`` (C ``K = TOPK..KX``,
   ``mint.cpp:369-380``), then the Kz diffusion tendency applied over the same
   range for **every** column including the lateral boundaries
   (``mint.cpp:400-410``). By default the diffusion acts on the mixing ratio,
   a deliberate deviation from REAM, which diffuses the number density;
   ``diffuse_absolute_molec=True`` is REAM's form (see :mod:`mint.diffusion`).
4. Restore the saved boundary values (``mint.cpp:656-681``).

Note the three different vertical ranges, all reproduced: the horizontal
sweeps cover ``k = topk ..``, the vertical sweep ``k = 1 ..``, and the
diffusion application and the negative floor ``k = topk-1 ..``.

Deliberately **not** reproduced: REAM's sub-step retry
--------------------------------------------------------
``MINT`` computes the domain minimum ``ANEG`` and, if any cell is negative,
restores the saved state and retries with ``DTIN = DTMMX``
(``mint.cpp:593-613``). That path is broken in the current source:
``DTMMX = DTIN/2.0`` is commented out (``mint.cpp:537``, by this repo's own
author), so ``DTMMX`` keeps its initial ``1e20`` and the retry re-runs the
step with a 1e20-second timestep. Worse, the retry jumps to ``a65`` without
incrementing ``LTIMC``, so nothing bounds it -- a negative would spin forever.

In practice the path is rarely reached, because advection's own negatives are
floored at ``1e-20`` rather than reported and a negative after diffusion calls
``exit(0)`` (``mint.cpp:404``). ``ANEG < 0`` therefore requires a negative in
the top ``topk-1`` layers, which get overwritten by the boundary restore
anyway.

Transcribing that would mean shipping an infinite loop, so instead this driver
takes a fixed ``nsub`` and reports the negatives it saw. A fixed sub-step count
is also the differentiable choice: ``lax.while_loop`` has no transpose rule, so
a data-dependent retry would have to go through record-and-replay machinery like
``smvgear``'s adjoint, and there is no point building that around a code
path whose reference implementation cannot run.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from .advection import advect3d
from .diffusion import DiffusionMet, vertical_diffusion
from .grid import P2M_GRAVITY, AdvectionMet, check_grid

__all__ = [
    "BoundaryValues",
    "TransportDiagnostics",
    "TransportMet",
    "apply_boundary",
    "boundary_from_field",
    "constant_boundary",
    "mint",
]

FLOOR_ENTRY = 1e-25  # mint.cpp:312
FLOOR_ADVECTED = 1e-20  # mint.cpp:374


class TransportMet(NamedTuple):
    """Everything one transport step needs, grouped by the operator that uses it."""

    advection: AdvectionMet
    diffusion: DiffusionMet


class BoundaryValues(NamedTuple):
    """The cells REAM holds fixed: the four lateral rings and the top layers.

    This is the shape of ``Q_BOUND`` (``mint.cpp:269-290``), as five arrays
    rather than one flattened buffer. Any field may be ``None``, meaning "leave
    whatever is already in ``q`` on that face alone", so a caller that only
    wants to prescribe, say, the top can pass just that.

    Attributes
    ----------
    south, north : ``(nx, nz, nt)``
        The ``j = 0`` and ``j = ny-1`` rings.
    west, east : ``(ny, nz, nt)``
        The ``i = 0`` and ``i = nx-1`` rings.
    top : ``(nx, ny, topk, nt)``
        The top ``topk`` layers; its depth must equal the ``topk`` passed to
        :func:`mint`.

    These are Dirichlet values and they are *not* inert: the advection sweeps
    read them as the inflow source, so what you put here flows into the domain.
    In REAM they come from monthly GEOS-Chem files, refreshed hourly by
    ``UPDBD`` (``tracers.cpp:4``); that reader is out of scope here, so
    supplying them is the driver's job.

    With ``mint(..., periodic_x=True)`` there is no west and no east ring: both
    must be ``None``, and ``south``, ``north`` and ``top`` are as above.
    """

    south: object = None
    north: object = None
    west: object = None
    east: object = None
    top: object = None


def boundary_from_field(q, grid, *, topk, periodic_x=False):
    """Extract a :class:`BoundaryValues` from a full ``(nx, ny, nz, nt)`` field.

    Useful when the boundary data arrives as a whole-domain array, which is how
    REAM's boundary files are read. With ``periodic_x`` the west and east rings
    are left ``None``, as :func:`mint` then requires.
    """
    q = jnp.asarray(q)
    nx, ny, _ = grid.shape
    return BoundaryValues(
        south=q[:, 0],
        north=q[:, ny - 1],
        west=None if periodic_x else q[0, :],
        east=None if periodic_x else q[nx - 1, :],
        top=q[:, :, :topk],
    )


def constant_boundary(grid, ntracer, value=0.0, dtype=None, *, topk, periodic_x=False):
    """A :class:`BoundaryValues` with one value everywhere.

    ``value`` may be a scalar or anything broadcastable to ``(ntracer,)``, so
    per-tracer background concentrations work. ``value = 0`` is the common
    "nothing flows in" case. With ``periodic_x`` the west and east rings are
    left ``None``, as :func:`mint` then requires.
    """
    nx, ny, nz = grid.shape
    v = jnp.asarray(value, jnp.float64 if dtype is None else dtype)
    if v.ndim == 0:
        v = jnp.broadcast_to(v, (ntracer,))
    if v.shape != (ntracer,):
        raise ValueError(f"value must be scalar or ({ntracer},), got {v.shape}")
    return BoundaryValues(
        south=jnp.broadcast_to(v, (nx, nz, ntracer)),
        north=jnp.broadcast_to(v, (nx, nz, ntracer)),
        west=None if periodic_x else jnp.broadcast_to(v, (ny, nz, ntracer)),
        east=None if periodic_x else jnp.broadcast_to(v, (ny, nz, ntracer)),
        top=jnp.broadcast_to(v, (nx, ny, topk, ntracer)),
    )


def apply_boundary(q, boundary, grid):
    """Write ``boundary`` into ``q``'s boundary cells.

    Rings first, then the top layers, which is REAM's restore order
    (``mint.cpp:656-681``) -- so a cell belonging to both a ring and the top
    ends up with the top value. ``None`` fields are skipped. The number of top
    layers written is ``boundary.top``'s own depth.
    """
    q = jnp.asarray(q)
    nx, ny, nz = grid.shape
    if q.shape[:3] != grid.shape:
        raise ValueError(f"q grid {q.shape[:3]} does not match grid {grid.shape}")
    nt = q.shape[3]
    ntop = None if boundary.top is None else jnp.shape(boundary.top)[2]

    want = {
        "south": (nx, nz, nt),
        "north": (nx, nz, nt),
        "west": (ny, nz, nt),
        "east": (ny, nz, nt),
        "top": (nx, ny, ntop, nt),
    }
    for name, shape in want.items():
        v = getattr(boundary, name)
        if v is not None and jnp.asarray(v).shape != shape:
            raise ValueError(f"boundary.{name} must have shape {shape}, got {jnp.asarray(v).shape}")

    if boundary.south is not None:
        q = q.at[:, 0].set(jnp.asarray(boundary.south, q.dtype))
    if boundary.north is not None:
        q = q.at[:, ny - 1].set(jnp.asarray(boundary.north, q.dtype))
    if boundary.west is not None:
        q = q.at[0, :].set(jnp.asarray(boundary.west, q.dtype))
    if boundary.east is not None:
        q = q.at[nx - 1, :].set(jnp.asarray(boundary.east, q.dtype))
    if boundary.top is not None:
        q = q.at[:, :, :ntop].set(jnp.asarray(boundary.top, q.dtype))
    return q


class TransportDiagnostics(NamedTuple):
    """Per-step diagnostics.

    Attributes
    ----------
    advection : list of :class:`~mint.advection.AdvectionDiagnostics`
        One entry per sub-step.
    diffusion_mass_rel : array
        Per-column relative mass change from the Kz solve **before** its
        internal rescale, one entry per sub-step -- i.e. how much the rescale
        had to correct, ~1e-7 for the default float32 solve. The mass after
        the rescale is exact to float64. REAM aborts above 2%.
    n_negative_advection : array ``(nt,)``
        Cells that advection drove negative and the floor caught, summed over
        sub-steps. REAM prints these and floors them
        (``mint.cpp:373-375``); a nonzero count means the Courant number or
        the pressure consistency wants checking.
    n_negative_diffusion : array ``(nt,)``
        Cells the diffusion tendency drove negative. **REAM calls ``exit(0)``
        here** (``mint.cpp:404``), so any nonzero value is a configuration
        REAM would have refused to run.
    min_after : array ``(nt,)``
        Domain minimum after transport, REAM's ``ANEG``.
    """

    advection: object
    diffusion_mass_rel: object
    n_negative_advection: object
    n_negative_diffusion: object
    min_after: object


def mint(
    q,
    met,
    grid,
    dt,
    *,
    topk,
    nsub=1,
    mw_ratio=None,
    ifhadv=True,
    idifu=True,
    dtype=None,
    fluxes=False,
    accum_dtype=None,
    nstep_diffusion=None,
    restore_boundaries=True,
    boundary=None,
    state_dtype=jnp.float64,
    g_p2m=P2M_GRAVITY,
    area_weighted=True,
    g_flux=None,
    unroll=None,
    nsub_vertical=1,
    # Keep False (None means the same): the Kz diffusion then acts on the mixing ratio. True is
    # REAM's diffusion of the absolute number of molecules per volume; use it only to test
    # against REAM, it does not keep a uniform mixing ratio uniform.
    diffuse_absolute_molec=False,
    extremum_width=None,
    # Keep False for a REAM domain. True: x is a ring (a grid once around a latitude band), with
    # no west and east boundary cells.
    periodic_x=False,
):
    """One transport step for every tracer, REAM's ``MINT``.

    Parameters
    ----------
    q : array ``(nx, ny, nz, nt)``
        Mixing ratio, volume/volume. Promoted to ``state_dtype`` (float64) on
        entry: the sweeps drop to float32 internally and that split is what
        keeps the mass exact (see :data:`mint.WORK_DTYPE`).
    met : :class:`TransportMet`
    grid : :class:`chem_grid.Grid`
    dt : scalar
        The full step, REAM's ``DT``. Split into ``nsub`` equal sub-steps.
    topk : int
        Top layers held as boundary, REAM's ``TOPK``. Required -- it is a
        transport setting, not grid geometry, and must match the depth of
        ``boundary.top`` when a boundary is given (see
        :func:`~mint.grid.check_grid`).
    nsub : int
        Sub-steps per call. REAM starts at 1 and subdivides adaptively on a
        negative; see the module docstring for why that is fixed here.
    nsub_vertical : int
        Vertical sweeps per sub-step (default 1). Each of the ``nsub`` sub-steps then runs the
        horizontal sweeps once and the vertical sweep ``nsub_vertical`` times, so the vertical
        sweep takes ``nsub * nsub_vertical`` steps of ``dt/(nsub*nsub_vertical)`` in all while
        the horizontal sweeps and the diffusion take ``nsub``. Use it when the vertical Courant
        number alone asks for sub-steps: ``nsub = ceil(C_horizontal/limit)`` and
        ``nsub_vertical = ceil(C_vertical/limit/nsub)`` do the least work that keeps every
        sweep inside the limit. See :func:`~mint.advection.advect3d`.
    mw_ratio, ifhadv, dtype, fluxes, accum_dtype, g_p2m, area_weighted, g_flux
        Passed to :func:`~mint.advection.advect3d`. The defaults keep a uniform
        field uniform; ``area_weighted=False, g_flux=9.81`` reproduces REAM's
        two inconsistencies (README, Deviations items 6-7). Build the winds with
        :func:`adjust_winds` using the same ``area_weighted``.
    idifu : bool
        C ``IDIFU``: run the Kz diffusion. REAM ships with it on
        (``ream.cpp:970``).
    nstep_diffusion : int, optional
        Diffusion sub-cycles; defaults to REAM's 3.
    diffuse_absolute_molec : bool, optional
        What the Kz diffusion flattens. **Keep it False unless you are testing against REAM.**
        False (default; ``None`` is the same), a deliberate deviation from REAM: the mixing
        ratio. The flux across an interface is ``kz * den_interface * (q_upper - q_lower) /
        delh``, so a uniform mixing ratio is kept (exactly in a float64 solve, to round-off in
        the default float32 one). True is REAM's scheme, bit for bit: the absolute number of
        molecules per volume ``q*den`` is diffused, so where the air thins with height a
        uniform mixing ratio is not kept and the surface ends below the column above it. Each
        column's ``sum(q*den*dzq)`` is conserved either way. See :mod:`mint.diffusion` and the
        README, Deviations item 8.
    extremum_width : float, optional
        The advection's near-extremum rule. ``None`` (default): Walcek's yes/no flag, REAM's,
        bit for bit. A number (:data:`mint.GRADUAL_WIDTH`, 0.25, is the tested one): the
        gradual rule, a deliberate deviation in all three sweeps that lets a steady wind and
        source reach a steady field (Walcek's flag can leave a few cells beside a maximum
        cycling by 1e-3 of the peak per step, whatever ``nsub``) and makes the step continuous
        in ``q``. See :func:`~mint.advection.face_value.extremum_weights` and the README,
        "A steady-state jitter".
    periodic_x : bool
        ``False`` (default): REAM's domain, with boundary cells on all four sides. ``True``:
        ``x`` is a ring, column ``nx-1`` is the neighbour of column ``0``, for a grid that goes
        once around a latitude band (a Mercator grid has the one map factor this package
        assumes; a Lambert grid cannot close on itself). Then:

        * there are no west and east boundary cells. Every column is transported, tracer
          leaving through the east side enters on the west, and ``boundary.west`` and
          ``boundary.east`` must be ``None`` (:func:`constant_boundary` and
          :func:`boundary_from_field` take the same switch);
        * the south and north rings and the top ``topk`` layers are boundary cells as before;
        * ``met.advection.ub`` keeps its shape ``(nx+1, ny, nz)``: ``ub[0]`` is the face
          between columns ``nx-1`` and ``0``, and ``ub[nx]``, the same face, is not read.
          ``xmsf``, ``dp`` and the other fields have to be continuous across that face;
        * build the winds with ``adjust_winds(..., periodic_x=True)``.

        The x sweep treats the ring as a line with a few of its own cells copied onto each
        end (:data:`mint.advection.PERIODIC_HALO`); each ring's tracer mass is then held
        exactly by the same line correction that holds a line's. See
        :func:`~mint.advection.walcek_h.advect1d`.
    unroll : int
        ``lax.scan`` unroll factor of every sequential sweep (advection and the tridiagonal
        solve); ``None`` (default) is 9 on a GPU for the advection sweeps and the whole column
        for the tridiagonal solve (35 levels), bit-identical to 1 and ~3x faster, and 1 on
        the CPU. See :func:`~mint.advection.walcek_h.advect1d`.
    restore_boundaries : bool
        Restore the outer rings and the top ``topk`` layers at the end, as
        ``MINT`` does. Off is useful for testing the interior alone.
    boundary : :class:`BoundaryValues`, optional
        Values to impose on the rings and the top layers. Applied **before**
        transport, so the advection sweeps use them as the inflow source, and
        restored afterwards -- which is what REAM gets by having ``UPDBD``
        overwrite those cells before ``MINT`` runs. Without it the values
        already in ``q`` are held, which is the same thing if the caller wrote
        them itself. Ignored when ``restore_boundaries`` is false.

        Use :func:`constant_boundary` for a uniform background,
        :func:`boundary_from_field` to lift them out of a whole-domain array,
        or build a :class:`BoundaryValues` directly and leave any face ``None``
        to keep what is in ``q`` there.
    state_dtype : dtype
        Precision of the tracer state, and so of the returned ``q``. **Must be
        float64**; anything else raises. A float32 ``q`` is accepted and
        promoted. The sweeps and the solve still run in float32 by default
        (``dtype``), so this is the mixed-precision floor, not all-float64: a
        float32 *state* breaks the mass corrections (``ALPHA``, the diffusion
        rescale) for ~12% speed (the README's Precision section).

    Returns
    -------
    q_new : array ``(nx, ny, nz, nt)``
    diag : :class:`TransportDiagnostics`
    """
    check_grid(grid, topk)
    if boundary is not None and boundary.top is not None and jnp.shape(boundary.top)[2] != topk:
        raise ValueError(f"boundary.top holds {jnp.shape(boundary.top)[2]} layers but topk={topk}")
    if periodic_x and boundary is not None:
        given = [name for name in ("west", "east") if getattr(boundary, name) is not None]
        if given:
            raise ValueError(
                f"periodic_x=True has no west and east boundary, but boundary.{given[0]} is "
                "set; leave both None (constant_boundary(..., periodic_x=True) does)"
            )
    _require_float64_state(state_dtype)
    q = jnp.asarray(q, jnp.float64)
    if q.ndim != 4:
        raise ValueError(f"q must be (nx, ny, nz, ntracer), got shape {q.shape}")
    if q.shape[:3] != grid.shape:
        raise ValueError(f"q grid {q.shape[:3]} does not match grid {grid.shape}")
    if nsub < 1:
        raise ValueError(f"nsub must be at least 1, got {nsub}")
    nz = grid.nz

    if boundary is not None and restore_boundaries:
        # Impose before transport as well as after: the inflow seeds read these
        # cells, so applying them only at the end would advect last step's
        # boundary into the domain.
        q = apply_boundary(q, boundary, grid)
    saved = _boundary_values(q, grid, topk, periodic_x) if restore_boundaries else None

    # mint.cpp:306-313 -- floor before doing anything.
    q = jnp.maximum(q, jnp.asarray(FLOOR_ENTRY, q.dtype))

    # C K = TOPK..KX, one layer above where the horizontal sweeps start.
    ka = slice(topk - 1, nz)
    # The float32 solve's mass rescale is confined to the transported interior,
    # k = topk.., so none of its correction lands on a held layer that the
    # restore is about to overwrite. Layer topk-1 still receives REAM's
    # tendency, unrescaled. The same with or without the restore, so the
    # interior does not depend on that switch.
    keep_from = topk
    dt_sub = jnp.asarray(dt, q.dtype) / nsub

    adv_diags = []
    mass_rels = []
    n_neg_adv = jnp.zeros((q.shape[3],), jnp.int32)
    n_neg_dif = jnp.zeros((q.shape[3],), jnp.int32)

    for _ in range(nsub):
        q, adv = advect3d(
            q,
            met.advection,
            grid,
            dt_sub,
            topk=topk,
            mw_ratio=mw_ratio,
            ifhadv=ifhadv,
            accum_dtype=accum_dtype,
            fluxes=fluxes,
            dtype=dtype,
            g_p2m=g_p2m,
            area_weighted=area_weighted,
            g_flux=g_flux,
            unroll=unroll,
            nsub_vertical=nsub_vertical,
            extremum_width=extremum_width,
            periodic_x=periodic_x,
        )
        adv_diags.append(adv)

        # mint.cpp:369-380: count, then floor. REAM prints each offender; a
        # count is the vectorised equivalent.
        neg = q[:, :, ka, :] < 0
        n_neg_adv = n_neg_adv + jnp.sum(neg, axis=(0, 1, 2)).astype(jnp.int32)
        q = q.at[:, :, ka, :].set(
            jnp.where(neg, jnp.asarray(FLOOR_ADVECTED, q.dtype), q[:, :, ka, :])
        )

        if idifu:
            tendency, mass_rel = vertical_diffusion(
                q,
                met.diffusion,
                dt_sub,
                nstep=3 if nstep_diffusion is None else nstep_diffusion,
                tendency_dtype=q.dtype,
                dtype=dtype,
                keep_from=keep_from,
                unroll=unroll,
                absolute_molec=bool(diffuse_absolute_molec),
            )
            mass_rels.append(mass_rel)
            updated = q[:, :, ka, :] + tendency[:, :, ka, :] * dt_sub
            n_neg_dif = n_neg_dif + jnp.sum(updated < 0, axis=(0, 1, 2)).astype(jnp.int32)
            q = q.at[:, :, ka, :].set(updated)

    min_after = jnp.min(q, axis=(0, 1, 2))  # REAM's ANEG

    if saved is not None:
        q = _restore_boundaries(q, saved, grid, topk)

    return q, TransportDiagnostics(
        advection=adv_diags,
        diffusion_mass_rel=mass_rels,
        n_negative_advection=n_neg_adv,
        n_negative_diffusion=n_neg_dif,
        min_after=min_after,
    )


def _require_float64_state(state_dtype):
    """The precision floor: the tracer state is float64, always (README,
    "Precision"). Only the sweeps and the solve may drop to float32.
    """
    if state_dtype is None or jnp.dtype(state_dtype) != jnp.dtype(jnp.float64):
        raise ValueError(
            f"state_dtype={state_dtype!r}: the tracer state must be float64. A float32 "
            "state breaks the exact mass corrections (ALPHA, the diffusion rescale) and "
            "drifts systematically, for ~12% speed. The sweeps and the solve already run in "
            "float32 by default (dtype=None); see the README's Precision section."
        )


def _boundary_values(q, grid, topk, periodic_x=False):
    """The cells ``MINT`` saves and restores: the outer rings in ``x`` and
    ``y`` and the top ``topk`` layers (``mint.cpp:269-290``). A periodic ``x``
    has no west and east ring; those two come back ``None``.
    """
    nx, ny, _ = grid.shape
    return (
        q[:, 0],
        q[:, ny - 1],  # south and north rings
        None if periodic_x else q[0, :],
        None if periodic_x else q[nx - 1, :],  # west and east rings
        q[:, :, :topk],  # top layers
    )


def _restore_boundaries(q, saved, grid, topk):
    """Put them back, in REAM's order: rings first, then the top layers, so a
    cell in both wins as a top-layer value.
    """
    nx, ny, _ = grid.shape
    south, north, west, east, top = saved
    q = q.at[:, 0].set(south).at[:, ny - 1].set(north)
    if west is not None:
        q = q.at[0, :].set(west).at[nx - 1, :].set(east)
    return q.at[:, :, :topk].set(top)
