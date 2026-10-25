"""mint: a differentiable, GPU-capable JAX port of REAM's tracer transport.

See the README for the full design. This package enables float64
in JAX at import time, matching ``smvgear``, because the mass-conservation
diagnostics are always accumulated in float64 even when the advection kernels
themselves run in float32 the way REAM does (the README's Precision section).

**Precision contract**: hand the operators a **float64** tracer state; their
sweeps and solves run in **float32** by default (:data:`WORK_DTYPE`). See
the README section 2.1c -- a float32 state drifts systematically because a
float32 operator breaks the exact cancellation the schemes conserve by.

The API is the batched Walcek (2000) kernels
``advect1d`` (REAM ``ADVECT1D``) and ``vadvct`` (``VADVCT``), the
tracer-independent ``pressure_pre_update``, the 3-D driver ``advect3d``
(``ADVECT``), the implicit Kz vertical diffusion ``vertical_diffusion``
(``TDIFFU_ZYZ``) with its ``diffuse_column``/``tri_solve`` internals, the
transport driver ``mint`` (``MINT``) that composes them in REAM's order, and
``adjust_winds`` (``ADJUV``/``ADJW``), which makes the winds mass-consistent
and derives ``wb`` from continuity -- use it on any met that did not come out
of REAM's own ``INTRDAT``. ``horizontal_diffusivity`` recomputes WRF's
horizontal eddy diffusivity (2-D Smagorinsky, ``km_opt = 4``) from the winds;
REAM and MINT have no horizontal diffusion, and nothing in ``mint`` uses it.

Chemistry, convection, lightning and wet deposition are outside this package
(see ``smvgear`` and ``depconv``).
"""

import jax

jax.config.update("jax_enable_x64", True)

#: Working precision of the advection sweeps and the diffusion solve. The
#: tracer state should be float64 while these run in float32: that is REAM's
#: own arrangement (``Q`` is ``dvec4``, ``ADVECT1D`` works in ``fvec1``) and it
#: is the only configuration that is both fast and exactly conservative.
#: Running the state in float32 drifts systematically; running the sweeps in
#: float64 costs 2.3x for accuracy in the field but nothing in conservation.
#: the README's Precision section has the measurements.
WORK_DTYPE = "float32"

__version__ = "0.1.0"

__all__ = [
    "GRADUAL_WIDTH",
    "P2M_GRAVITY",
    "WORK_DTYPE",
    "AdvectionDiagnostics",
    "AdvectionMet",
    "BoundaryValues",
    "DiffusionMet",
    "EtaWeights",
    "Grid",
    "TransportDiagnostics",
    "TransportMet",
    "__version__",
    "adjust_winds",
    "advect1d",
    "advect3d",
    "apply_boundary",
    "boundary_from_field",
    "check_grid",
    "constant_boundary",
    "diffuse_column",
    "horizontal_diffusivity",
    "mint",
    "pressure_pre_update",
    "tri_solve",
    "vadvct",
    "vertical_diffusion",
]

from .advection import (
    GRADUAL_WIDTH,
    AdvectionDiagnostics,
    adjust_winds,
    advect1d,
    advect3d,
    pressure_pre_update,
    vadvct,
)
from .diffusion import (
    DiffusionMet,
    diffuse_column,
    tri_solve,
    vertical_diffusion,
)
from .driver import (
    BoundaryValues,
    TransportDiagnostics,
    TransportMet,
    apply_boundary,
    boundary_from_field,
    constant_boundary,
    mint,
)
from .grid import P2M_GRAVITY, AdvectionMet, Grid, check_grid
from .smagorinsky import EtaWeights, horizontal_diffusivity
