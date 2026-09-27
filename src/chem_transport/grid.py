"""Grid geometry and the met fields advection needs.

Split by what ``jit`` needs to see: :class:`Grid` holds only hashable scalars,
so it can be a static argument and its derived shapes and slice bounds are
compile-time constants. Everything array-valued -- including ``xmsf``, which
REAM treats as static grid data loaded once from an HDF5 file
(``tracers.cpp:388-426``) -- travels in :class:`AdvectionMet`, which is a
``NamedTuple`` and therefore already a pytree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

__all__ = ["AdvectionMet", "Grid"]


@dataclass(frozen=True)
class Grid:
    """Static grid geometry.

    Attributes
    ----------
    nx, ny, nz :
        Domain dimensions. The outermost rings in ``x`` and ``y``
        (``0`` and ``n-1``) are boundary cells, updated from boundary-condition
        files rather than by transport (REAM's ``Q_BOUND`` save/restore,
        ``mint.cpp:256-293``).
    dx :
        Scalar grid spacing in metres. REAM's ``DX`` is a single constant, not
        an array; horizontal distance is ``dx/xmsf`` per column.
    topk :
        Number of top layers held as boundary, REAM's ``TOPK``. The horizontal
        sweeps cover layers ``topk..nz-1``; the vertical sweep covers
        ``1..nz-1``. Must be at least 1: REAM's vertical call passes
        ``KB1 = min(2, TOPK+1)``, and ``vadvct`` implements the ``KB1 = 2``
        case, which is what ``TOPK >= 1`` gives.
    g_p2m :
        Gravity used in the pressure-to-mass factor ``P2M = DX**2*100/g``.
        REAM uses **9.8** here (``advection.cpp:459``) while ``ADVECT1D``'s own
        flux conversion uses **9.81** (``advection.cpp:140``). The
        inconsistency is real and both values are reproduced; see the README
        section 1.5 item 5.
    """

    nx: int
    ny: int
    nz: int
    dx: float
    topk: int = 1
    g_p2m: float = 9.8

    def __post_init__(self):
        if min(self.nx, self.ny, self.nz) < 3:
            raise ValueError(f"need at least 3 cells per axis, got {self.shape}")
        if self.topk < 1:
            raise ValueError(
                f"topk must be >= 1 (see Grid.topk); got {self.topk}. REAM's "
                "vertical sweep would then start at KB1 = 1, which vadvct does "
                "not implement."
            )
        if self.topk > self.nz - 2:
            raise ValueError(f"topk={self.topk} leaves no interior layers in nz={self.nz}")

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)

    @property
    def p2m(self) -> float:
        """``P2M = DX2*100/9.8`` (``advection.cpp:459``), with ``DX2 = DX*DX``
        the **scalar** member set at ``ream.cpp:158`` -- not ``ADVECT1D``'s
        local ``DX2(I) = DX0(I)**2``."""
        return self.dx * self.dx * 100.0 / self.g_p2m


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
        every step; build it with :func:`~chem_transport.adjust_winds`.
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
