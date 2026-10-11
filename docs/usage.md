# Using MINT

[Back to the README](../README.md)

## Inputs: shapes, dtypes and units

`nt` is the number of tracers, and `topk` is the argument passed to `mint.mint` / `advect3d`. Every array is
C-ordered with the tracer axis last.

### The state

| argument | shape | dtype | units |
|---|---|---|---|
| `q` | `(nx, ny, nz, nt)` | **float64** | volume mixing ratio, v/v |

`mint` and `advect3d` promote `q` to float64 on entry, and
`vertical_diffusion` does its bookkeeping in float64. This is enforced, not a
default: `state_dtype` other than float64 raises. A float32 state drifts, and
the mass rescale cannot repair it. The operators drop to float32 internally on
their own (see [Precision](method.md#precision-hand-it-a-float64-state)).

### `Grid` and the transport settings

`mint.Grid` is the shared `chem_grid.Grid`: static, hashable, usable as a
`jit` static argument. The two transport-only settings are keyword arguments
of `mint.mint` and `advect3d`, not grid fields.

| name | where | type | units | meaning |
|---|---|---|---|---|
| `nx`, `ny`, `nz` | `Grid` | int | -- | domain dimensions; transport needs each >= 3 |
| `dx` | `Grid` | float | m | grid spacing, a single scalar as in REAM |
| `topk` | `mint(..., topk=)` | int | -- | top layers held as boundary; `1 <= topk <= nz-2`; **required**, and must equal `boundary.top`'s depth |
| `g_p2m` | `mint(..., g_p2m=)` | float | m/s^2 | gravity in `P2M`; REAM's **9.8** by default (`mint.P2M_GRAVITY`) |

`mint.check_grid(grid, topk)` runs these checks; `mint.mint` and `advect3d`
call it themselves.

### `AdvectionMet`

| field | shape | units | notes |
|---|---|---|---|
| `ub` | **`(nx+1, ny, nz)`** | m/s | x-face wind; `ub[i]` is the face between cells `i-1` and `i` |
| `vb` | **`(nx, ny+1, nz)`** | m/s | y-face wind, same convention |
| `wb` | `(nx, ny, nz)` | **s^-1** | vertical velocity in the sigma coordinate, *not* m/s. REAM's own check is `COURANT = |WB|*dt/DSIG`, with `DSIG` dimensionless (`intrdat.cpp:95`). Pass it **un-negated**: the driver applies `W = -WB`, so positive `wb` is upward. `wb[..., k]` is the face on *top* of layer `k`; the face below the surface is always zero. **Must satisfy continuity with `ub`, `vb`, `dp`: build it with `adjust_winds`** |
| `dp` | `(nx, ny, nz)` | mb | layer pressure thickness |
| `psb` | `(nx, ny)` | mb | surface pressure |
| `xmsf` | `(nx, ny)` | -- | map-scale factor; horizontal distance is `dx/xmsf` |

Note the staggering: **`ub` is one longer in x and `vb` one longer in y.**
`wb` is not, because the face below the bottom layer is zero by construction
and the driver appends it.

### `DiffusionMet`

| field | shape | units | notes |
|---|---|---|---|
| `dzq` | `(nx, ny, nz)` | m | geometric layer thickness |
| `xzb` | `(nx, ny, nz)` | m^2/s | Kz **at the interface below layer `k`**, so `xzb[..., nz-1]` is never read |
| `den` | `(nx, ny, nz)` | molec/m^3 | air number density. It only converts v/v to a concentration and back, so its unit cancels; it just has to be the same field both ways. In the default mixing-ratio form of the diffusion it also weights the flux, through ratios of neighbouring layers, so the unit still cancels |

Pass the met fields in **float64** as well. They carry no tracer axis, so they
cost `1/nt` of the state's memory and are effectively free. The mass
bookkeeping also reads the pressure fields directly, and rounding the geometry
is the first of the two traps under
[Precision](method.md#precision-hand-it-a-float64-state).

### `BoundaryValues` (optional)

| field | shape | covers |
|---|---|---|
| `south`, `north` | `(nx, nz, nt)` | `j = 0` and `j = ny-1` |
| `west`, `east` | `(ny, nz, nt)` | `i = 0` and `i = nx-1` |
| `top` | `(nx, ny, topk, nt)` | layers `0 .. topk-1` |

Any field may be `None`, which leaves that face as it is in `q`. See
[Boundary conditions](#boundary-conditions).

### Other arguments

| argument | shape | meaning |
|---|---|---|
| `dt` | scalar | the step, REAM's `DT`; 300 s in REAM's configuration |
| `mw_ratio` | `(nt,)` | REAM's `FMWL = MW/28.9`; it scales the flux diagnostics only and cancels out of `ALPHA` |
| `diffuse_absolute_molec` | bool | `False` (default; `None` is the same): the Kz flux follows the mixing-ratio gradient, so a well-mixed column stays well mixed; a deliberate deviation from REAM ([Deviations](deviations.md#deviations-from-ream) item 8). `True`: REAM's diffusion of the absolute number of molecules per volume, bit for bit. **Keep it `False` unless you are testing against REAM.** |
| `periodic_x` | bool | `False` (default): REAM's domain, boundary cells on all four sides. `True`: `x` is a ring, column `nx-1` beside column `0`, with no west and east boundary cells. For a grid that goes once around a latitude band; see [A grid around a latitude band](#a-grid-around-a-latitude-band-periodic_x). |

### Which cells transport actually updates

One ring on each lateral side and `topk` layers at the top are held. The cells
that move are `i = 1..nx-2` and `j = 1..ny-2`. The vertical range depends on
the stage: horizontal sweeps cover `k = topk..nz-1`, the vertical sweep covers
`k = 1..nz-1`, and the diffusion is applied over `k = topk-1..nz-1`. A useful
domain therefore wants `nx, ny >= 5` or so, and `nz` comfortably above `topk`.
The `Grid` constructor rejects the degenerate cases. With `periodic_x=True`
no ring is held in `x` and every `i = 0..nx-1` moves.

---

## Boundary conditions

REAM does not use ghost cells. Instead, `MINT` saves the boundary values, lets
transport overwrite them, and restores them at the end of the step
(`mint.cpp:269-290, 656-681`). `mint` reproduces that:

| boundary | condition | mechanism |
|---|---|---|
| lateral, x and y outer rings | **Dirichlet, persistent** | saved and restored each step |
| model top, `topk` layers | **Dirichlet, persistent** | same, and the diffusion tendency above `topk-1` is discarded |
| surface | **zero flux** | the bottom face velocity is zero by construction; the diffusion matrix omits the flux term at both ends |

**You set the lateral and top values.** They are not inert: the advection
sweeps *read* them as the inflow source. `advect1d`'s seed terms are
`q[0]*u[1]*dt*...` and the mirror at the far end, so whatever sits in those
cells really does advect inward. Verified: a west ring held at 1.0 under a +5
m/s wind puts 0.37 into the first interior column after one step, and a ring
held at 0.25 puts in exactly a quarter of that. Leave them at zero and nothing
enters.

### Setting them

Pass a `BoundaryValues` to `mint`. It is applied **before** transport, so the
inflow uses it, and restored afterwards:

```python
# uniform background, optionally per tracer
bc = mint.constant_boundary(grid, ntracer, value=[1.0, 0.25], topk=topk)
q, diag = mint.mint(q, met, grid, dt, topk=topk, boundary=bc)

# or lift them out of a whole-domain array, as a boundary file gives you
bc = mint.boundary_from_field(gcbc_field, grid, topk=topk)

# or prescribe some faces and leave the rest as they are in q
bc = mint.BoundaryValues(top=my_top, west=my_west)   # south/north/east stay put
```

`BoundaryValues` has five fields, mirroring REAM's `Q_BOUND`: `south` and
`north` (`(nx, nz, nt)`), `west` and `east` (`(ny, nz, nt)`), and `top`
(`(nx, ny, topk, nt)`). Any of them may be `None`, which means "keep whatever
is in `q` on that face". Where a ring and the top overlap, the top wins; that
is REAM's restore order. `apply_boundary(q, bc, grid)` does the write on its
own if you want it separately.

Applying the values before transport as well as after matters. Doing it only
at the end would advect the *previous* step's boundary inward. REAM gets the
same effect by having `UPDBD` overwrite those cells before `MINT` runs.

The inflow values are **differentiable**, so a boundary-condition inversion
works the same way as an emission inversion. That is useful, because the
lateral boundary of a regional domain is often as uncertain as the emissions.

In REAM, `UPDBD` refreshes these cells hourly from monthly GEOS-Chem files
(`tracers.cpp:4`, reading `GCBC_MM.h5`). **That reader is not implemented
here**, so supplying the values is the driver's job. There is no
zero-gradient or radiation option; Dirichlet is the only mode.

**Outflow is a sink, and that asymmetry is deliberate.** Mass advected into a
boundary cell is discarded when the restore overwrites it. That is why the
plume study reaches a steady state rather than filling up. The amount is
reported in `diag.advection[k].tf`, so the budget closes: the mass change
equals the reported boundary flux (checked by
`test_outflow_is_reported_so_the_budget_closes`).

**The held top layers are also a sink for diffusion.** `mint` applies the Kz
tendency over `k = topk-1 ..` only, so whatever the implicit solve moved into
the layers above is thrown away. The implicit solve couples the whole column at
once, so this is not zero even within one step. Measured: with `topk = 2`, a
surface-loaded column loses 1.290836e-03 of its mass in a step, which matches
the discarded tendency at `k = 0` to every digit.

**The surface really is a closed wall.** With a downward wind and nothing else,
a column's `sum(q*ps)` is conserved exactly while the surface layer's pressure
thickness rises from 50 to 52.4 mb: convergence piles up against the closed
bottom with no leakage. Note that `sum(q)` is *not* the conserved quantity
whenever the pressure changes; `sum(q*ps)` is.

**No deposition and no emission.** Dry deposition (`deposition.cpp`) and
emissions (`emissions.cpp`) are out of scope, so the surface is a perfect
reflector unless the caller adds a sink or source.
`examples/02_plume_stability.py` does that by adding to one cell after each
step.

**No horizontal diffusion, in REAM or here.** The only explicit mixing is
vertical Kz. Horizontal spread comes solely from the advection scheme's own
numerical diffusion. With `v` exactly zero, the y sweep does nothing, so a
plume stays one cell wide across the wind. That is why the plan-view and
cross-wind panels of `plume_dashboard.gif` show a single ribbon. It is the
model's behaviour, not a bug in the setup.

### A grid around a latitude band: `periodic_x`

A regional domain has a boundary on all four sides. A grid that goes once
around a latitude band has none in `x`: its last column lies beside its first.
`periodic_x=True` is that case. It is **off by default**, and with it off
nothing in this package changes.

```python
adv = mint.adjust_winds(adv, grid, dpdt, periodic_x=True)
bc  = mint.constant_boundary(grid, nt, background, topk=topk, periodic_x=True)
q, diag = mint.mint(q, met, grid, dt, topk=topk, periodic_x=True, boundary=bc)
```

**The grid has to be Mercator.** This package takes one map factor for both
horizontal directions, which holds on a conformal projection. A Lambert grid is
a cone and cannot close on itself; Mercator is a cylinder and does, with
`xmsf = cos(true latitude)/cos(latitude)`. The cells shrink towards the poles
(to half at 60 degrees, to a third at 70), and the step is set by the poleward
edge, so 60 to 65 degrees is the practical limit. A regular latitude-longitude
grid needs two map factors and is not supported.

What changes with the switch on:

| | `periodic_x=False` (default) | `periodic_x=True` |
|---|---|---|
| columns `0` and `nx-1` | boundary cells, held | transported like any other |
| `boundary.west`, `boundary.east` | Dirichlet values | must be `None` |
| south, north, top | held | held, the same |
| `ub`, shape `(nx+1, ny, nz)` | `ub[0]`, `ub[nx]` are the outer faces | `ub[0]` is the face between columns `nx-1` and `0`; `ub[nx]`, the same face, is not read |
| `adjust_winds` | `u` and `v` each take half of a column's residual and push it out of the domain | `u` takes its half less the mean around the ring, `v` takes the rest |
| `diag.tf[0]`, `diag.xflux[0]` | net flux through the ends; unset | zero; the flux through the seam |

`xmsf`, `dp` and the other fields have to be continuous across the seam, as
they are on a grid that really goes around.

**How the x sweep closes the ring.** Walcek's sweep hands each cell's outflow
to the next cell, so it needs a first cell, and a ring has none. The ring is
swept as a line with 8 of its own cells copied onto each end
(`mint.advection.PERIODIC_HALO`), and only the ring's cells are kept. The
formulas are the line's. Each ring's tracer mass is then held exactly by the
same line correction (`ALPHA`) that holds a line's, with no end flux. Measured
on rough, blocky and smooth fields in eastward, westward and reversing winds
(`tests/test_periodic.py`):

| property | result |
|---|---|
| the copied cells are enough: 8, and even 3, against seven whole copies of the ring | equal to round-off (1e-13 in float64 sweeps) at Courant numbers below 1 |
| the seam is nowhere: all inputs moved along the ring | the result moves with them, to round-off |
| ring mass before the line correction | unchanged to 1e-13: what leaves the last cell is what enters the first |
| a uniform field under consistent winds, map factor varying | within 4e-7 of uniform after 20 steps (float32 sweeps) |
| one sweep, more than a few cells from the seam | the line's result, to round-off |

Above a Courant number of 1, which the scheme does not support on any domain,
3 copied cells are no longer enough and 8 still were in every case tried.

`examples/03_periodic_band.py` releases five tracers on a Mercator band from
60S to 60N in a meandering jet and follows them for 20 days. The ones in the
jets go 1.6 to 1.9 times around, one of them released exactly on the seam; each
keeps its mass to 1e-14 and a uniform sixth tracer stays uniform to 1e-15.

![tracers going around a Mercator band](../examples/output/band_montage.png)

## Index conventions

Getting these wrong is the main way a port of this scheme fails.

- **`k = 0` is the model top**, and `k = nz-1` is the surface. REAM flips WRF
  fields on read (`read_wrf.cpp`, `KLIP`).
- **Winds are face-indexed**: `ub[i]` is the face between cells `i-1` and `i`,
  so cell `i` has faces `ub[i]` and `ub[i+1]`, and `ub` has length `nx+1`.
- **Fluxes are face-indexed but shifted**: `flux[i]` is through face
  `ub[i+1]`. This is REAM's own convention (`FLUX(I)` sits between cells `I`
  and `I+1`).
- **`wb` is not negated.** The driver applies `W = -WB`, because Walcek's
  positive direction runs from the top to the surface while REAM's runs the
  other way. Positive `WB` therefore moves tracer *upward*.
- **The lateral rings and the top `topk` layers are not ghost cells.** REAM
  saves them, lets transport overwrite them, and restores them afterwards.
- **Three different vertical ranges are in play**: the horizontal sweeps cover
  `k = topk..`, the vertical sweep `k = 1..`, and the diffusion application
  and the post-advection floor `k = topk-1..`. With `topk > 1`, layers
  `1..topk-1` get vertical advection but no horizontal advection. That
  asymmetry is REAM's, not a porting artifact.

## Examples

```bash
python examples/01_solid_body_rotation.py          # ~8 s
python examples/02_plume_stability.py --steps 2000 # ~7 min, 9 configurations
python examples/03_periodic_band.py                # ~1 min on a CPU
```

They write to `examples/output/`:

| file | what it shows |
|---|---|
| `rotation_surface.gif`, `rotation_montage.png` | a cone and a slotted cylinder through one full revolution |
| `plume_wind_kz.png` | steady-state x-z sections, wind x diffusivity |
| `plume_heights.png` | steady-state x-z sections by source height |
| `plume_stability.png` | convergence and mass history, all nine cases |
| `plume_evolution.gif` | one plume developing from empty to steady state |
| `plume_dashboard.gif` | **one large animation of everything**: the nine wind/diffusivity conditions, the three source heights, three slice directions (x-z, plan, cross-wind) and a live cursor on the convergence trace |
| `band_circuit.gif`, `band_montage.png` | five tracers going around a Mercator latitude band with `periodic_x=True`, one released on the seam |
| `plume_cases/plume_u<u>_kz<kz>.png` | a sheet per case: x-z and plan sections for all three source heights, plus that case's own convergence and mass history |

The scripts print quantitative metrics as well as plotting, so they double as
integration checks.

## Repository layout

```
MINT/
  src/mint/      the library
  tests/                   1468 tests; pytest tests -q
  reference/               C++ harnesses, case corpora, numpy oracles
  benchmarks/              bench_scaling.py, mass_conservation.py,
                           bench_advect3d.py, precision_drift_decomposition.py
    output/                benchmark CSVs and figures
  examples/                01_solid_body_rotation.py, 02_plume_stability.py,
                           03_periodic_band.py
    output/                figures and animations the examples write
```

The module docstrings carry the line-by-line REAM references. This file is the
map and the record of the decisions everything else depends on.
