"""Grid geometry and the met fields advection needs.

Split by what ``jit`` needs to see: :class:`Grid` is the shared
:class:`chem_grid.Grid` (re-exported here), hashable, so it can be a static
argument and its derived shapes and slice bounds are compile-time constants.
Transport's own settings -- ``topk`` and the ``P2M`` gravity -- are keyword
arguments of :func:`~mint.mint` / :func:`~mint.advect3d`, not grid fields.
Everything array-valued -- including ``xmsf``, which REAM treats as static
grid data loaded once from an HDF5 file
(``tracers.cpp:388-426``) -- travels in :class:`AdvectionMet`, which is a
``NamedTuple`` and therefore already a pytree.
"""

from __future__ import annotations

from typing import NamedTuple

from chem_grid import Grid

__all__ = ["P2M_GRAVITY", "AdvectionMet", "Grid", "check_grid", "p2m"]


#: Gravity in REAM's pressure-to-mass factor ``P2M = DX**2*100/g``. REAM uses
#: **9.8** here (``advection.cpp:459``) while ``ADVECT1D``'s own flux conversion
#: uses **9.81** (``advection.cpp:140``). ``advect3d`` now uses this value for
#: both by default (``g_flux``), since the mismatch mis-scales ``ALPHA``; pass
#: ``g_flux=9.81`` for REAM's pair. README, Deviations item 7.
P2M_GRAVITY = 9.8


def p2m(dx, g=P2M_GRAVITY):
    """``P2M = DX2*100/9.8`` (``advection.cpp:459``), with ``DX2 = DX*DX``
    the **scalar** member set at ``ream.cpp:158`` -- not ``ADVECT1D``'s
    local ``DX2(I) = DX0(I)**2``.
    """
    return dx * dx * 100.0 / g


def check_grid(grid, topk):
    """Validate a :class:`chem_grid.Grid` and ``topk`` for transport.

    ``topk`` is the number of top layers held as boundary, REAM's ``TOPK``.
    The horizontal sweeps cover layers ``topk..nz-1``; the vertical sweep
    covers ``1..nz-1``. It must be at least 1: REAM's vertical call passes
    ``KB1 = min(2, TOPK+1)``, and ``vadvct`` implements the ``KB1 = 2`` case,
    which is what ``TOPK >= 1`` gives. The outermost rings in ``x`` and ``y``
    (``0`` and ``n-1``) are boundary cells too, updated from boundary-condition
    files rather than by transport (REAM's ``Q_BOUND`` save/restore,
    ``mint.cpp:256-293``), so every axis needs at least 3 cells.

    ``topk`` is a transport setting, not grid geometry, so it is passed to
    :func:`~mint.mint` / :func:`~mint.advect3d` explicitly and has no default:
    a silent default of 1 once mismatched a caller's 6-layer boundary arrays.
    """
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a chem_grid.Grid, got {type(grid).__name__}")
    if min(grid.shape) < 3:
        raise ValueError(f"need at least 3 cells per axis, got {grid.shape}")
    if isinstance(topk, bool) or int(topk) != topk:
        raise TypeError(f"topk must be an int, got {topk!r}")
    if topk < 1:
        raise ValueError(
            f"topk must be >= 1; got {topk}. REAM's vertical sweep would then "
            "start at KB1 = 1, which vadvct does not implement."
        )
    if topk > grid.nz - 2:
        raise ValueError(f"topk={topk} leaves no interior layers in nz={grid.nz}")


class AdvectionMet(NamedTuple):
    """Met fields consumed by one advection step, in REAM's own units.

    Face-indexed winds follow the same convention as the 1-D kernels:
    ``ub[i]`` is the x-face between cells ``i-1`` and ``i``.

    Attributes
    ----------
    ub : ``(nx+1, ny, nz)``
        C ``UB``, x-face wind.
    vb : ``(nx, ny+1, nz)``
        C ``VB``, y-face wind.
    wb : ``(nx, ny, nz)``
        C ``WB``, vertical velocity in sigma/s, **not** negated.
        ``wb[..., k]`` is the face on top of layer ``k``. The driver applies
        ``W = -WB`` and appends a zero face below the surface layer, because
        Walcek's positive direction runs top-to-surface while REAM's runs
        surface-to-top (``advection.cpp:432-441``). It must be consistent with
        ``ub``, ``vb`` and ``dp`` or air -- and tracer -- is created or lost
        every step; build it with :func:`~mint.adjust_winds`.
    dp : ``(nx, ny, nz)``
        C ``DP``, layer pressure thickness in mb.
    psb : ``(nx, ny)``
        C ``PSB``, surface pressure. Only the vertical sweep uses it, as
        ``DZZ = DP/PSB`` (a sigma thickness) and in the pressure pre-update.
    xmsf : ``(nx, ny)``
        C ``XMSF``, map-scale factor. Enters as ``dx/xmsf`` in the sweep
        distances and as ``xmsf**2`` in the mass sums.
    """

    ub: object
    vb: object
    wb: object
    dp: object
    psb: object
    xmsf: object
