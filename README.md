<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="MINT" src="assets/banner-light.svg" width="860">
</picture>

<p>
  <a href="LICENSE"><img alt="license: MPL 2.0" src="https://img.shields.io/badge/license-MPL%202.0-6366F1?style=flat-square"></a>
  <img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="built with: JAX" src="https://img.shields.io/badge/built%20with-JAX-0EA5E9?style=flat-square">
  <img alt="runs on: GPU | CPU" src="https://img.shields.io/badge/runs%20on-GPU%20%7C%20CPU-10B981?style=flat-square">
  <img alt="differentiable: jit + grad" src="https://img.shields.io/badge/differentiable-jit%20%2B%20grad-A855F7?style=flat-square">
</p>

<p>
  <a href="#-install"><b>Install</b></a> ·
  <a href="#-inputs-shapes-dtypes-and-units"><b>Inputs</b></a> ·
  <a href="#-evaluation"><b>Evaluation</b></a> ·
  <a href="#-multiple-gpus"><b>Multiple GPUs</b></a> ·
  <a href="#-deviations-from-ream"><b>Deviations</b></a> ·
  <a href="#-examples"><b>Examples</b></a>
</p>

</div>

**MINT** is a pure-Python, GPU-capable, differentiable port of the tracer
transport in REAM, the Regional chEmical trAnsport Model. It implements Walcek
(2000) monotone advection and implicit Kz vertical diffusion in JAX, and it is
validated against the original C++. The name comes from REAM's transport driver
`MINT`, which this package reproduces, and it is imported as `import mint`.

It is a library of operators, not a model. It advects and mixes tracers on a
REAM grid, given REAM's meteorology, and runs every tracer in one GPU kernel
instead of looping over them. Chemistry lives in a separate solver, and the
coupler between the two is a separate project.

> [!IMPORTANT]
> **The tracer state is always float64; there is no all-float32 mode.**
> `mint` and `advect3d` keep the state in float64 (and `vertical_diffusion`
> does its bookkeeping in float64); only the sweeps and the tridiagonal solve
> run in float32 (the default `dtype`).
> A float32 `q` is accepted and promoted, and `state_dtype` other than float64
> raises. The reason: mass is conserved by exact corrections (`ALPHA`, the
> per-column diffusion rescale) that only work in a float64 state. A float32
> state drifts about 1e7 times faster (-1.9e-5 against -1.9e-12 per model
> year) to save about 12% of the run time. See
> [Precision](#-precision-hand-it-a-float64-state).

```python
import numpy as np, mint

grid = mint.Grid(nx=140, ny=90, nz=35, dx=36000.0)   # the shared chem_grid.Grid
adv = mint.AdvectionMet(ub=..., vb=..., wb=..., dp=..., psb=..., xmsf=...)
adv = mint.adjust_winds(adv, grid, dpdt=...)   # REAM's ADJUV: mass-consistent u, v, wb
met = mint.TransportMet(
    advection=adv,
    diffusion=mint.DiffusionMet(dzq=..., xzb=..., den=...),
)
q = np.zeros((140, 90, 35, 52))       # (nx, ny, nz, ntracer), v/v

q, diag = mint.mint(q, met, grid, dt=300.0, topk=2)   # one transport step, all tracers
```

`mint.mint` mirrors REAM's `MINT`: advection, then the Kz diffusion tendency, over
REAM's index ranges and with REAM's clipping thresholds. `jax.jit` and
`jax.grad` both work through it. By default it keeps the tracer state in
float64 and runs the sweeps and the solve in float32, which is fast and, as
[measured below](#4-mass-conservation), conserves mass as
well as all-float64 does.

`adjust_winds` matters as much as the transport itself. It is REAM's own
`ADJUV`/`ADJW` step: it adjusts `u` and `v` and rebuilds `wb` from continuity,
so the air mass the winds carry matches the next step's `dp`. Skip it with
winds that don't already satisfy continuity, and tracer that reaches the
ground disappears; see [Mass-consistent winds](#-mass-consistent-winds).

**At a glance** (details and reproduction commands under [Evaluation](#-evaluation)):

| | |
|---|---|
| Agreement with the REAM C++ | Walcek kernels within 2.8e-7 relative (float32 round-off) on 288 cases; diffusion within 1e-12 on 189 cases |
| Mass conservation, default float64-state / float32-sweep split | float64 round-off in a closed 3-D domain: ≤2.3e-16 per full step, ≤3.8e-15 after 576 steps (2 days), the same as all-float64 |
| Shape preservation | no negatives in any run; advection creates no new extrema beyond float32 round-off |
| Mass-consistent winds | `adjust_winds` (REAM's `ADJUV`) closes each step's air mass to 1e-15; without it a biased `w` lost 99% of a sinking tracer in 10 days |
| Speed, one full step, 150×150×35, 52 tracers | 72 ms on an RTX 4070 Ti vs 3.1 s on a 16-core Ryzen 9 5950X; the GPU is ~40-50× faster from 100×100 grids or 32 tracers up |
| Tests | 1325, passing on CPU (JAX 0.11.2) |

## 📑 Contents

- [Install](#-install)
- [Inputs: shapes, dtypes and units](#-inputs-shapes-dtypes-and-units)
- [What is implemented](#-what-is-implemented)
- [The scheme, in brief](#-the-scheme-in-brief)
- [Mass-consistent winds](#-mass-consistent-winds)
- [Boundary conditions](#-boundary-conditions)
- [Precision: hand it a float64 state](#-precision-hand-it-a-float64-state)
- [Evaluation](#-evaluation)
  - [Agreement with the REAM C++](#1-agreement-with-the-ream-c)
  - [A sequential oracle for the drivers](#2-a-sequential-numpy-oracle-for-the-drivers)
  - [Idealised physics tests](#3-idealised-physics-tests)
  - [Mass conservation](#4-mass-conservation)
  - [Runtime scaling](#5-runtime-scaling)
  - [Real meteorology](#6-real-meteorology)
- [Multiple GPUs](#-multiple-gpus)
- [Known limitations](#-known-limitations)
- [Reproducibility, and a genuine discontinuity](#-reproducibility-and-a-genuine-discontinuity)
- [Deviations from REAM](#-deviations-from-ream)
- [Index conventions](#-index-conventions)
- [Examples](#-examples)
- [Repository layout](#-repository-layout)
- [License](#-license)
- [References](#-references)

---

## 📦 Install

```bash
git clone git@github.com:fzhao70/MINT.git && cd MINT
pip install -e .            # chem-grid, jax, jaxlib, numpy
pip install -e '.[cuda13]'  # with CUDA wheels
pip install -e '.[dev]'     # pytest, ruff
pip install -e '.[bench]'   # matplotlib, for the examples and benchmark figures
```

It requires Python 3.11+. The grid is the shared
[`Chem_Grid`](https://github.com/fzhao70/Chem_Grid) package's `chem_grid.Grid`,
which pip installs from GitHub over SSH. Importing `mint` enables `jax_enable_x64`,
because the tracer state must be float64 (see
[Precision](#-precision-hand-it-a-float64-state)).

---

## 📥 Inputs: shapes, dtypes and units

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
their own (see [Precision](#-precision-hand-it-a-float64-state)).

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
| `den` | `(nx, ny, nz)` | molec/m^3 | air number density. It only converts v/v to a concentration and back, so its unit cancels; it just has to be the same field both ways |

Pass the met fields in **float64** as well. They carry no tracer axis, so they
cost `1/nt` of the state's memory and are effectively free. The mass
bookkeeping also reads the pressure fields directly, and rounding the geometry
is the first of the two traps under
[Precision](#-precision-hand-it-a-float64-state).

### `BoundaryValues` (optional)

| field | shape | covers |
|---|---|---|
| `south`, `north` | `(nx, nz, nt)` | `j = 0` and `j = ny-1` |
| `west`, `east` | `(ny, nz, nt)` | `i = 0` and `i = nx-1` |
| `top` | `(nx, ny, topk, nt)` | layers `0 .. topk-1` |

Any field may be `None`, which leaves that face as it is in `q`. See
[Boundary conditions](#-boundary-conditions).

### Other arguments

| argument | shape | meaning |
|---|---|---|
| `dt` | scalar | the step, REAM's `DT`; 300 s in REAM's configuration |
| `mw_ratio` | `(nt,)` | REAM's `FMWL = MW/28.9`; it scales the flux diagnostics only and cancels out of `ALPHA` |

### Which cells transport actually updates

One ring on each lateral side and `topk` layers at the top are held. The cells
that move are `i = 1..nx-2` and `j = 1..ny-2`. The vertical range depends on
the stage: horizontal sweeps cover `k = topk..nz-1`, the vertical sweep covers
`k = 1..nz-1`, and the diffusion is applied over `k = topk-1..nz-1`. A useful
domain therefore wants `nx, ny >= 5` or so, and `nz` comfortably above `topk`.
The `Grid` constructor rejects the degenerate cases.

---

## 🧩 What is implemented

| Module | REAM original | What it does |
|---|---|---|
| `advection/walcek_h.py` | `ADVECT1D` | Walcek monotone flux-form sweep, horizontal, batched |
| `advection/walcek_v.py` | `VADVCT` | the same in the vertical: per-unit-area fluxes, sigma thickness, fake zero layer below the surface |
| `advection/face_value.py` | -- | the shared limiter: face interpolation, extremum widening, bracket clip |
| `advection/pressure.py` | `ADVECT` lines 474-540 | upwind pre-update of the layer pressure thickness |
| `advection/adjust.py` | `ADJUV`, `ADJW` (`intrdat.cpp`) | `adjust_winds`: mass-consistent `u`, `v` and continuity `wb` |
| `advection/advect3d.py` | `ADVECT` | X to Y to Z driver, the `ALPHA` mass fixer, flux diagnostics |
| `diffusion.py` | `TRI_SOLVER`, `TDIFFU_1D`, `TDIFFU_ZYZ` | implicit backward-Euler Kz diffusion, batched Thomas |
| `driver.py` | `MINT`, `Q_BOUND` | composes them in REAM's order; `BoundaryValues` for prescribing the rings and top |
| `grid.py` | -- | `Grid` (static scalars) and `AdvectionMet` |

Deliberately out of scope: KF-eta convection, lightning NOx, wet deposition,
and the WRF/ENV/GCBC/KFETA readers. REAM's `convection.cpp` consumes
precomputed mass fluxes from NetCDF (`read_kfeta.cpp`), so that work can be
added on its own whenever it is wanted.

---

## 🧮 The scheme, in brief

Walcek's 1-D sweep is a recurrence along the swept axis and independent across
every other axis. That makes it a good fit for a GPU: a `lax.scan` along the
axis with everything else batched. The recurrence only chains through faces
with the same wind sign, because the C loop breaks the chain wherever the flow
reverses. It therefore decomposes into a forward and a backward scan, combined
with a `where`. Each interior cell is written by exactly one of them:

| left face `u[i]` | right face `u[i+1]` | cell | written by |
|---|---|---|---|
| >=0 | >=0 | through-flow, positive | forward sweep |
| <0 | >=0 | divergence (outflow both faces) | backward, with `CF1 = q0[i]` |
| >=0 | <0 | **convergence** (inflow both), `EM` accrues | backward sweep |
| <0 | <0 | through-flow, negative | backward sweep |

Face `f`'s flux comes from the forward sweep exactly when `u[f] >= 0`, which
is known before either scan runs.

**`ALPHA` is structurally necessary, not cosmetic.** The limiter's bounds are
built from the *concentrations* of the cell and its upwind neighbours, and take
no account of the pressure change across the step. So whenever `PS1 != PS0`,
the mass-conserving update `q*PS0/PS1` can fall outside the bounds and be
clipped. Measured against the C++ reference: zero wind with `PS1 == PS0` is a
no-op to 2.1e-8, but zero wind with `PS1 = 1.001*PS0` misses `q*PS0/PS1` by
9.5e-4. On the falling limb of a peak, the lower bound is the cell's own value
and clips the dilution away entirely. Raw `ADVECT1D` also loses 0.1-0.9% of
interior mass under divergent or convergent winds. `ALPHA` repairs all of it at
the `ADVECT` level, so do not "tidy up" the scheme by dropping `ALPHA` while
keeping the limiter.

**The Kz diffusion, by contrast, is exactly conservative by construction.**
Written in the original layer order, row `k` of the implicit matrix has
diagonal `1 + a_up[k] + a_dn[k]` and off-diagonals `-a_up[k]`, `-a_dn[k]`. The
thickness-weighted column sums telescope, because each `h` cancels against the
`1/h` inside its own coefficient, leaving exactly `h[j]`. So `sum(C*h)` is
invariant, and REAM's runtime 2% mass check can never fire. It also means the
operator is fragile to rounding, which is the subject of
[Precision](#-precision-hand-it-a-float64-state). Unit row sums additionally
make a constant *concentration* profile a fixed point, up to the rounding of
`1 + a_up + a_dn`. A constant *mixing ratio* is not one; see
[Known limitations](#-known-limitations).

---

## 🌀 Mass-consistent winds

**The winds must carry exactly the air-mass change between one step's `dp` and
the next, or tracer is created and destroyed at every step.** The advection
conserves tracer against the air mass the winds imply, which is the pressure
pre-update's `tpsz`. Each step, though, starts again from the `dp` you supply.
Any difference between the two is dropped at the start of the next step,
together with the tracer that air carried.

It is worst at the ground. The face below the surface layer is closed; it is
not an input, and the driver always sets it to zero. So sinking air that no
horizontal outflow balances piles up in the surface layer every step
(`tpsz > dp`), and the next step discards it. **Tracer that reaches the ground
drains away.**

REAM never feeds raw vertical velocities to its transport. `INTRDAT` zeroes
`WB` and calls `ADJUV` (`intrdat.cpp:113`), which:

1. computes each column's air-mass residual, `sum_k (DPDT - horizontal
   convergence)`, from the same upwind face fluxes the pressure pre-update
   uses;
2. removes the residual by adjusting `u` and `v`. The residual is spread over
   the column by `DSIG`, half to x and half to y, as face-flux corrections that
   sweep outward from the domain centre;
3. calls `ADJW`, which integrates continuity down from zero at the model top:
   `WB(K+1) = WB(K) + (DPDT - HDIVG)/PSB`.

`adjust_winds` is that step, ported:

```python
adv = mint.adjust_winds(adv, grid, dpdt=(dp_next - dp) / interval)  # mb/s; default 0
adv, residual = mint.adjust_winds(adv, grid, dpdt, return_residual=True)
```

It ignores any incoming `wb` and rebuilds it. `dpdt` is REAM's `WRF.DPDT`
(`read_wrf.cpp:1549`). With the result, `pressure_pre_update` returns
`tpsz = dp + dt*dpdt` for any `dt`, so every step hands the next one exactly
the air mass its `dp` expects. `residual` is the surface-face `wb` implied by
continuity, which the transport assumes is zero; after the adjustment it is
round-off. Column residuals at round-off level are treated as zero, so winds
that already satisfy continuity come back unchanged, with still faces still
exactly zero (see [Deviations](#-deviations-from-ream), item 5, for why that
matters).

Measured with `benchmarks/ground_trap.py` in a closed domain. A tracer layer
released aloft sinks to the ground in a non-divergent overturning cell; the
exact answer is that its mass never changes:

| winds | air-mass error per step, `max|tpsz/dp - 1|` | tracer mass after 1 / 3 / 5 / 9 / 10 days |
|---|---|---|
| consistent overturning cell | 2.2e-16 | 1.000000 throughout |
| same cell + 2e-6 s⁻¹ subsidence that no horizontal divergence balances | 7.2e-2 | 0.99996 / 0.62 / 0.18 / 0.012 / **0.006** |
| the biased met passed through `adjust_winds` | 3.8e-15 | 1.000000 throughout |

![The ground trap and adjust_winds](benchmarks/output/ground_trap.png)

The unit tests (`tests/test_adjust.py`) check the property directly on random
divergent winds and pressure tendencies: `tpsz` matches `dp + dt*dpdt` to
1e-13 relative, the surface residual is below 1e-15, and consistent winds pass
through unchanged. Differences from the C: float64 throughout (REAM's `ADJUV`
is `float`), `DSIG` taken per column as `dp/sum(dp)` (REAM's `DSIG` whenever
`dp = DSIG*PSB`), no Courant-driven step halving, and area-weighted face
fluxes by default, so the winds match the tracer kernel where the map factor
varies ([Deviations](#-deviations-from-ream), item 6; `area_weighted=False` for
REAM's own form). Check `|wb|*dt/(dp/psb)` yourself if your winds are strong:
on the China 36 km met it reaches ~1.5 at `dt = 300` s, so pass `nsub` to keep
it below REAM's `COURAN = 0.5`.

When only the vertical Courant number is too large, as on that grid (the
horizontal ones stay below 0.8 at 300 s), pass `nsub_vertical` instead:
`mint(..., nsub=1, nsub_vertical=2)` runs the two horizontal sweeps once and
the vertical sweep twice with half the step, moving the layer pressure from
`tpsy` to `tpsz` in equal parts. The horizontal sweeps are most of a step's
cost, so this is much cheaper than `nsub=2`. In general
`nsub = ceil(C_horizontal/limit)` and `nsub_vertical = ceil(C_vertical/limit/nsub)`
do the least work that keeps every sweep inside the limit. It is another valid
splitting of the same step, not the same arithmetic as `nsub`: the two agree
exactly without horizontal wind and to the splitting error otherwise. The
default, `nsub_vertical=1`, is the single sweep, bit for bit.

---

## 🧱 Boundary conditions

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

---

## 🎯 Precision: hand it a float64 state

**The tracer state must be float64, and the library enforces it; the sweeps
and the solve run in float32 by default.** That split is the only configuration that is both fast and
conservative, and it is REAM's own arrangement (`Q` is `dvec4`, `ADVECT1D`
copies into `fvec1`).

Both schemes conserve mass by an *exact cancellation*. The diffusion matrix's
diagonal is `1 + a_up + a_dn` against off-diagonals `-a_up` and `-a_dn`, and
advection's `ALPHA` divides one mass sum by another. Round the operator to
float32 and the identity breaks: the matrix's thickness-weighted column sums
deviate from the layer thickness by up to `6.8e-7` instead of `6.1e-16`.
Because `kz`, `layerh` and `dt` do not change between steps, **the same broken
operator runs every step**. The error repeats with the same sign and
accumulates *linearly* rather than as a random walk.

Measured over 2000 forced steps of a realistic PBL profile in a single column
(`benchmarks/precision_drift_decomposition.py`). In the `|sum|/sum|.|` column,
values near 1 mean perfectly systematic and values near 0 mean a random walk:

| variant | per-step drift | `|sum|/sum|.|` | per model year |
|---|---|---|---|
| all float64 | +1.1e-16 | 0.64 | +1.1e-11 |
| float64 solve, **state** float32 | +1.7e-10 | 0.09 | +1.8e-05 |
| **matrix** float32, rest float64 | -2.6e-08 | 1.0000 | -2.7e-03 |
| **solve** float32, matrix and state float64 | -3.5e-08 | 1.0000 | -3.7e-03 |
| all float32 | -3.3e-08 | 0.9998 | -3.5e-03 |

A float32 *state* costs 1.8e-5 per year with a random sign. It is the float32
*operator* that costs 3.5e-3 per year, systematically. The fix is to keep the
state in float64 and apply the mass correction in the state dtype. For
diffusion that is an explicit per-column rescale (`conserve_mass`, on by
default in float32); for advection it is the `ALPHA` rescale it already
performs:

| operator | configuration | 500-tracer step | per model year |
|---|---|---|---|
| advection | float32 state | 228 ms | -1.9e-05 |
| | **float64 state, float32 sweeps** | **255 ms** | **-1.9e-12** |
| | all float64 | 581 ms | +8.5e-13 |
| diffusion | **float64 state, float32 solve** | **100 ms** | **+4.4e-12** |
| | all float64 | 193 ms | +4.5e-12 |

So the split costs ~12% over an unsafe all-float32 run and is **2.2x faster
than all-float64**, with conservation indistinguishable from float64. That is
why it is the floor: the float32-state rows above were measured before the
library stopped accepting one, and are kept to show why. Passing
`dtype=jnp.float64` to either operator restores REAM's arithmetic.

These single-column tests could not see two leaks that only a full 3-D domain
exposes. Both made the default split drift about 1e-9 of the domain mass per
step (~1e-4 per model year) where float64 did not:

- **A phantom flux through still boundary faces.** Every run has at least one:
  the surface.
- **The diffusion rescale spilling into the held top layer.** The
  whole-column rescale also scaled layers that `mint` then overwrites.

Both are now fixed ([Deviations](#-deviations-from-ream), items 2 and 5); the
full-domain measurements under [Mass conservation](#4-mass-conservation) are
taken with the fixes in place.

What the split buys is *conservation*, not float64 *accuracy*. After ten
steps, the float32 sweeps differ from float64 by ~2% in the field. The reason
is that the `IMXMN` extremum test is a tie comparison and therefore
discontinuous; see
[Reproducibility](#-reproducibility-and-a-genuine-discontinuity).

Two traps, both already dealt with in the code:

1. **The mass sums must use unrounded geometry.** Casting `layerh` to float32
   and then reusing it for the mass bookkeeping makes the rescale conserve the
   *rounded* `sum(C*h)`: 8.5e-7 per year instead of 4.4e-12.
2. **The rescale must multiply in the state dtype.** A float32 rescale on a
   float32 state only moves the drift from -3.6e-3 to -3.0e-3 per year,
   because the multiply rounds, and that rounding is systematic too.

---

## ✅ Evaluation

Five independent lines of evidence. Everything below can be reproduced from
this repository with the command given in each subsection.

### 1. Agreement with the REAM C++

`ADVECT1D`, `VADVCT`, `TRI_SOLVER` and `TDIFFU_1D` take every input as an
explicit argument, and REAM's `seam.h` is header-only. So all four lift
verbatim into standalone translation units:

```bash
cd reference && REAM_SRC=/path/to/REAM ./build.sh   # extracts, checks for drift, compiles
python gen_cases.py                                 # 288 Walcek cases    -> cases.npz
python gen_diffu_cases.py                           # 189 diffusion cases -> diffu_cases.npz
```

The REAM source is needed only to regenerate the corpora. The generated
`cases.npz` and `diffu_cases.npz` are committed, and the tests run against
them without it. REAM's own source is not redistributed here; `build.sh` pulls
it in at build time and `reference/.gitignore` keeps the extracted copies out
of the repository.

Results: the Walcek `q` agrees within **2.8e-7** relative (about 2.4 float32
eps) on all 288 cases. Fluxes and `EM` agree within one float32 ulp of the
increment scale per scan step. Diffusion agrees within **1e-12** relative on
all 189 cases, with column mass conserved to <1e-12 on every one.

Bit-identical agreement is neither the target nor achievable. REAM builds with
`-O3 -march=native`, which permits FMA contraction, and the C evaluates parts
of the face interpolation in double before rounding into `float`.

### 2. A sequential numpy oracle, for the drivers

`ADVECT` and `MINT` read model globals, so they cannot be lifted. Instead,
`reference/seq_reference.py` and `reference/seq_advect3d.py` transcribe the
kernels and the `ADVECT` driver as plain scalar numpy loops, on top of the
1-D oracles that *are* validated against the C++. `advect3d` matches that
transcription on 12 randomised cases (`topk` 1 and 2, both `ifhadv` settings)
to 5e-5 on `q`, 2e-6 on the pressure fields and 2e-4 on the fluxes.

The oracle is also the debugging tool. It shares the C's operation order while
being steppable in Python, which is what isolated the FMA contraction above.

### 3. Idealised physics tests

The oracle was written from the same C as the driver, so agreement does not
prove that either reads REAM correctly. Idealised cases do:

- **Solid-body rotation** (`examples/01_solid_body_rotation.py`): a cone and
  a slotted cylinder rotate around the domain centre for 640 steps, exactly
  one revolution, at Courant 0.393. The mass drift, net of the reported
  boundary flux, is -4.5e-9, with **zero overshoot and zero negatives**. The
  cylinder's slot is still open after a full revolution, and the cone's peak
  is retained exactly while its flanks spread 6% and its footprint grows 31%.
  The normalised L1 error is 0.177 (L2 0.246).

  ![Solid-body rotation](examples/output/rotation_montage.png)

- **Continuous-source plume** (`examples/02_plume_stability.py`): 2000 steps
  (167 h of model time, 4.9x the slowest domain transit) across nine
  wind/diffusivity combinations with three source heights. Every case reaches
  a steady state: the domain mass ramps linearly and then plateaus, flat to
  **4.5e-6**. **Nothing ever goes negative**: 0 cells needed the floor in
  108,000 steps of accumulated integration, and the fields stay finite. The
  physics comes out right too. An elevated release above the PBL stays a thin
  ribbon because Kz is ~0 there, a mid-level release fans down to the surface,
  and a near-surface release fills the PBL.

  ![Plume steady states](examples/output/plume_wind_kz.png)

- **Direction and speed**: a blob moves downwind on all three axes for both
  wind signs, which pins `W = -WB` (positive `WB` is upward). Horizontal
  displacement matches `u*dt/dx` to within 10% over ten steps.

The rotation and plume numbers were last measured on 2026-09-27, just before
the fixes in [Deviations](#-deviations-from-ream) items 6-7 became the default.
Both examples use a constant map factor, so item 6 does not change them. Item 7
(one `g` in `ALPHA`'s balance) can shift them slightly wherever tracer crosses
the domain edge; they have not been rerun since.

`pytest tests -q` runs **1328 tests**, all passing on CPU with JAX 0.11.2.

#### A steady-state jitter worth knowing about

In the plume runs, the per-step change levels off at 1e-7 to 2e-3, depending
on the case, rather than falling to round-off. That floor is **not** an
instability and **not** a precision effect:

- it is *identical* in float32 and float64 sweeps (1.38e-3 either way);
- the cell it occurs in is not at a tie, so it is not the `IMXMN`
  discontinuity described below;
- it is confined to about seven cells beside the source;
- its amplitude is constant over 155 h, and the mass budget does not see it.

It is a time-splitting resonance, caused by injecting a point source
*impulsively*, all at once at the end of each step, at moderate Courant
number. Subdividing the step removes it. At u = 5 m/s (Courant 0.38),
splitting the injection into four sub-steps drops the plateau from 1.4e-3 to
**2.5e-7**, a factor of 5600.

| injection split over one `dt` | plateau amplitude |
|---|---|
| 1 sub-step | 1.38e-03 |
| 2 sub-steps | 1.62e-03 |
| **4 sub-steps** | **2.46e-07** |
| 8 sub-steps | 3.31e-07 |

It is not monotone (two sub-steps are no better than one), which is what a
resonance looks like, rather than a convergence rate. So if you drive point
sources, pass `nsub=4` (or emit over sub-steps yourself). The effect does not
arise for smooth emission fields.

### 4. Mass conservation

The test problem is a **closed 3-D domain** where the exact answer is known:
every tracer's mass must stay at its initial value forever. It is a 48×48×20
grid (dx = 12 km, `topk = 1`). The flow is a horizontal vortex that reverses
with height plus an x-z overturning cell, both built from stream functions
that vanish on the domain edge. The flow is therefore non-divergent *in the
model's own discretisation*: the pressure pre-update returns `dp` to 2e-16.
Courant numbers are 0.39 (x), 0.30 (y) and 0.01 (z). The column is hydrostatic,
with PBL Kz up to 50 m²/s. There are four tracers: a cosine bell, a slotted
cylinder, a sharp peak on a 1e-12 background, and a uniform field. The problem
is built in `benchmarks/mass_conservation.py`.

Relative change in domain mass, measured on the final code:

| | default: float64 state, float32 sweeps and solve | all float64 |
|---|---|---|
| one `advect3d` step | -2.3e-16 … 0 | -1.4e-16 … +1.3e-16 |
| one full `mint` step | -2.3e-16 … 0 | -1.4e-16 … 0 |
| 576 full steps (2 days), met from `adjust_winds` | -3.8e-15 … -1.5e-15 | -4.6e-14 … +4.0e-15 |
| before the fixes in [Deviations](#-deviations-from-ream) 2 and 5 | about -2e-9 (advection) and +4e-9 to +5e-9 (diffusion) **per step** | unchanged |

Ranges are over the four tracers.

So the fast default now conserves mass to float64 round-off, as all-float64
does. Before the fixes, it drifted by about 1e-9 of the domain mass per step,
about 1e-4 per model year. The unit tests pin this down:
`tests/test_float32_conservation.py` requires closed-domain advection with the
default split to conserve to 1e-13, and the float32 diffusion to conserve the
kept layers to 1e-13 whether or not the held top layer holds tracer.

**The winds' own mass consistency matters far more than precision.** The
`ground_trap.png` result under
[Mass-consistent winds](#-mass-consistent-winds) shows the scale: 99.4% of a
sinking tracer lost in 10 days with a biased `w`, and none with
`adjust_winds`.

`benchmarks/mass_conservation.py` runs these problems for a full model year of
5-minute steps (105,120 steps) in both precision configurations (float64
state with float32 or float64 operators; a float32 state is no longer
accepted). It also runs an open-domain budget-closure test
with lateral inflow and a point source. Those year-long results are not in
this version of the README yet. If the 2-day drift above continued linearly,
it would stay below 1e-12 per year; that is an estimate, not a measurement.

```bash
python benchmarks/mass_conservation.py --days 365   # ~2 h on one RTX 4070 Ti
python benchmarks/ground_trap.py                    # ~2 min
```

### 5. Runtime scaling

`benchmarks/bench_scaling.py` times one jitted step (advection, Kz diffusion,
and the full `mint`) as the grid grows at a fixed 52 tracers (REAM's
`NTRANSPORT`), and as the tracer count grows on a fixed 150×150×35 grid. The
state is float64 with float32 sweeps (the defaults), and `fluxes=False`. Each
case gets 10 warm-up calls, the first of which compiles, and then the best of
5 timed steps.

Both sweeps run on the GPU (RTX 4070 Ti, 12 GB) and on the CPU (Ryzen 9 5950X,
16 cores, through JAX's CPU backend), so the figures show the speed-up
directly.
- The GPU sweeps stop at the card's memory limit: 250×250 at 52 tracers, and
  384 tracers on 150×150×35. Points that had to be split into tracer chunks
  are ringed.
- The CPU sweeps skip a component's larger cases once it takes more than 10 s
  per step.

```bash
python benchmarks/bench_scaling.py                       # GPU sweeps
JAX_PLATFORMS=cpu python benchmarks/bench_scaling.py     # CPU sweeps
python benchmarks/bench_scaling.py --plot-only           # the two figures below
python benchmarks/bench_advect3d.py                      # advection on REAM's real domain sizes
```

![Runtime vs grid size](benchmarks/output/runtime_vs_grid.png)

![Runtime vs number of tracers](benchmarks/output/runtime_vs_tracers.png)

One full `mint` step, 300 s of model time:

| case | GPU | CPU | GPU speed-up |
|---|---|---|---|
| 25×25×35, 52 tracers | 14 ms | 60 ms | 4× |
| 100×100×35, 52 tracers | 33 ms | 1.31 s | 39× |
| **150×150×35, 52 tracers** | **72 ms** | **3.06 s** | **43×** |
| 250×250×35, 52 tracers | 225 ms | 9.42 s | 42× |
| 150×150×35, 1 tracer | 23 ms | 128 ms | 6× |
| 150×150×35, 128 tracers | 165 ms | 8.01 s | 48× |
| 150×150×35, 200 tracers | 274 ms | 13.7 s | 50× |
| 150×150×35, 384 tracers | 636 ms | not run (over 10 s) | -- |

- **The GPU is about 40-50× faster once it has enough work**: 100×100 grids or
  larger, or about 32 tracers or more. On smaller problems it isn't fully
  used; its step time flattens at 15-30 ms and the advantage falls to 4-10×.
- **Runtime is linear in cells × tracers on both devices.** The CPU does a
  steady 12-13 million cell-tracers per second for the full step; the GPU
  does about 570 million.
- **Advection is about two-thirds of the step** on both devices, and the Kz
  diffusion is the cheaper part.
- At REAM's 5-minute step, one model day is 288 steps. For 52 tracers on
  150×150×35 that is ~21 s of GPU time per model day, about 2 hours per
  model year, against ~15 minutes per model day on the CPU.

Transport is a small part of a coupled run. `Chem_Solver`'s figure for the
REAM mechanism is 505 s per interval at 3e6 cells, so transport is **well under
1% of the pipeline**. Optimise it for correctness and gradient memory, not
throughput.

**Memory is the binding constraint, not time.** The working set is ~46 bytes
per cell-tracer (about 34 with `fluxes=False`), so the largest domains need
chunking over the tracer axis. `test_batching_is_independent` proves chunking
is bit-exact. Chunk size matters more than expected, and bigger is better
until memory pressure bites. At 500 tracers on china_36km, advection takes 568
ms with chunk 8 and 238 ms with chunk 100, and diffusion prefers 125. Tuning
the chunk is a 2.5x win and costs nothing.

**The sweeps are launch-bound, so they are unrolled (9 on a GPU, the whole
column for the tridiagonal solve).** Each Walcek sweep and each tridiagonal
solve is a `lax.scan` of 30-170 dependent steps over one row of a few tens of
thousands of lanes. A step compiles to ~7 small kernels, so the time is launch
latency, not arithmetic (about 100 us per step on a WSL2 GPU, whatever the chunk
size). `mint.advection.SCAN_UNROLL = 9` (the GPU default of `mint`, `advect3d`,
`vertical_diffusion`, `advect1d`, `vadvct`) and a complete unroll of the 35-row
`tri_solve` (`default_tridiag_unroll`, up to `TRIDIAG_FULL_UNROLL_MAX = 64` rows)
cut the launches: on china_36km (169×113×35, 249 tracers, chunk 32, one dyn
substep including convection) the substep goes from 1.15 s (unroll 1) to 0.73 s
(2), 0.66 s (5), 0.63 s (9) and 0.39 s with the tridiagonal solve fully unrolled,
all **bit-identical** to unroll 1 on the GPU (after 1 and 6 substeps, every
species). Bit-identity is not monotonic in the factor: 2, 3, 5, 6, 7, 9, 10, 12,
16 are identical; 4, 8, 24+ (and a fully unrolled `vadvct`) let XLA fuse
multiply-adds across iterations and differ at float64 rounding (1.7e-15 relative
after one step, up to ~1e-7 in near-zero cells after six), so they are opt-in.
9 is the fastest bit-identical value measured; re-check after a JAX upgrade. On
the CPU the default is 1 (XLA's CPU backend contracts multiply-adds across
unrolled iterations). Because the cost is per launch, not per tracer, a larger
tracer chunk is almost free until memory pressure bites.

Levers not yet pulled, in order of expected value:
- Spreading the tracers over several GPUs. It needs no communication between
  them, so it should scale near-linearly; see
  [Multiple GPUs](#-multiple-gpus).
- Transporting fewer tracers. REAM advects 52 of ~274 species because the rest
  are short-lived, and cutting 500 to 150 is a 3.3x speed-up that no GPU
  tuning provides.

### 6. Real meteorology

The idealised tests all use a constant map factor and winds built to be
consistent. This one uses real WRF met: REAM's China 36 km Lambert domain
(169×113×35, `XMSF` 0.991-1.065), with the day `wrfout_d01_2018-03-01` looped
for 7 days at `dt = 300` s. The winds go through `adjust_winds`, `dp` is
interpolated in time between the 30-min records, and `nsub` keeps every Courant
number below REAM's 0.5 (2-3 sub-steps). Transport only: no chemistry,
deposition or convection. There are three passive tracers:

- **uniform**: 1 everywhere, with a boundary of 1 and no source. The exact
  answer is 1 forever.
- **CO** and **NOx**: zero initial and boundary values, with a constant
  March-mean anthropogenic source from MEIC/REAS (`MEIC_2017_REAS_03.h5`).
  CO goes into the surface layer, and NOx 50/50 into the lowest two layers.

Each case ran alone on one RTX 4070 Ti, in 4 min with Kz diffusion and 2.5 min
without. The driver is `runs/mint_real_wrf_meic.py` in the JaxREAM project; it
is not shipped here because it needs the WRF and MEIC files.

| day 7 | Kz diffusion on | Kz diffusion off |
|---|---|---|
| uniform tracer: mass / air mass - 1 | -2.1e-3 | **-4.8e-7** |
| uniform tracer: range | 0.714 - 1.112 | **0.999996 - 1.0000001** |
| CO in the domain / CO emitted | 0.528 | 0.606 |
| NaN, negatives floored | 0, 0 | 0, 0 |

With diffusion off, advection keeps the uniform tracer at 1 to 4e-6 for a week
on real, divergent met. Before Deviations items 6-7 were fixed, the same run
lost 2% of it. With diffusion on, the spread and the -0.2% come from REAM's
Kz diffusion, which mixes number concentration rather than mixing ratio
([Known limitations](#-known-limitations)). It lowers the tracer near the
ground and raises it aloft (bottom figure). The operator conserves each
column's mass, so the -0.2% has to leave through the held top and lateral
cells, which are reset to 1 every step. CO
stays below its emitted total from the first step (outflow through the
boundaries), and is still rising slowly after a week.

![Time series](benchmarks/output/real_met/real_met_timeseries.png)

*Interior CO mass as a fraction of the cumulative emission (top left) and in
molecules (top right); uniform-tracer mass relative to air mass (bottom left)
and its maximum (solid) and minimum (dashed) (bottom right). Orange: Kz
diffusion on. Black: off.*

![Surface CO](benchmarks/output/real_met/real_met_surface_co.png)

*Surface CO on days 1, 3, 5 and 7 at 00 UTC. Each row has its own colour
scale.*

![Surface NOx](benchmarks/output/real_met/real_met_surface_nox.png)

*Surface NOx (passive, no chemistry), same layout.*

![CO cross-sections](benchmarks/output/real_met/real_met_co_xz.png)

*CO averaged over the south-north axis, as west-east cross-sections of the
lowest 25 layers (k = 34 is the surface).*

![Uniform tracer maps](benchmarks/output/real_met/real_met_uniform_maps.png)

*Uniform tracer, q - 1, on day 7 at the surface and at about 1 km. Each panel
has its own colour scale: about ±0.3 with diffusion on, about ±3e-6 with it
off.*

![Uniform tracer cross-section](benchmarks/output/real_met/real_met_uniform_xz.png)

*Uniform tracer, q - 1, averaged over the south-north axis, on day 7. The top
six layers are held at the boundary value.*

---

## 🔀 Multiple GPUs

MINT runs on several GPUs by **splitting the tracers** between them. Every
tracer is transported independently: the Walcek sweeps, the `ALPHA` mass
fixer, the Kz solve and every diagnostic are computed per tracer, and only the
met fields, which have no tracer axis and are small, are shared. So when the
tracer axis of `q` is sharded and the met is copied to every GPU, each GPU
transports its own tracers without exchanging any data. No MINT code changes
are needed; this is standard JAX sharding:

```python
import jax, numpy as np, mint
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

mesh = Mesh(np.array(jax.devices()), ("tracers",))
q = jax.device_put(q, NamedSharding(mesh, P(None, None, None, "tracers")))  # split the tracers
met = jax.device_put(met, NamedSharding(mesh, P()))                        # copy the met to every GPU

step = jax.jit(lambda q, m: mint.mint(q, m, grid, 300.0, topk=2)[0])
q = step(q, met)        # each GPU steps its own tracers; q stays split between steps
```

The number of tracers must divide evenly by the number of GPUs; pad `q` with
empty tracers if it doesn't. `jax.shard_map` over the same mesh works too, and
gives the same result.

**What has been checked.** The development machine has one GPU, so this was
tested on four simulated devices (JAX's CPU backend with
`XLA_FLAGS=--xla_force_host_platform_device_count=4`):

| check | result |
|---|---|
| work spread across devices | yes: the output stays split over all four |
| cross-device communication in the compiled step | none: no all-reduce, all-gather or other collective |
| agreement with a single-device run | to float32 round-off, 3.6e-7 relative. Not bit-identical: separate devices compile the float32 sweeps with slightly different rounding, the same kind of difference as CPU against GPU ([Reproducibility](#-reproducibility-and-a-genuine-discontinuity)) |
| mass conservation while split, closed domain, 50 full steps | 1.5e-14 |

**What to expect on real GPUs.**
- **Capacity scales with the number of cards.** GPU memory is the binding
  constraint ([Runtime scaling](#5-runtime-scaling)), and each card holds only
  its share of the tracers. Four 12 GB cards hold about four times the tracers
  of one: roughly 1,500 on 150×150×35 instead of 384.
- **Speed should scale near-linearly,** because the cards never exchange data.
  That follows from the zero-communication result above but has not been
  measured on real multi-GPU hardware.

**Splitting the grid across GPUs is not supported.** Each Walcek sweep is a
recurrence along a whole grid line, so dividing the domain spatially would
need boundary exchange between cards at every sweep. Splitting the tracers
avoids that entirely.

---

## 🚧 Known limitations

- **The winds must be mass-consistent.** A `wb` that doesn't satisfy
  continuity with `ub`, `vb` and the next `dp` creates or destroys air, and
  tracer, every step; it is worst at the ground. Build the winds with
  `adjust_winds` ([Mass-consistent winds](#-mass-consistent-winds)).
- **A well-mixed tracer is not a fixed point of the Kz diffusion.** Like REAM
  (`mint.cpp:207`), the operator diffuses number concentration `q*den`, not
  mixing ratio. Wherever density falls with height, that adds an upward flux
  proportional to `K*q*d(den)/dz`. Mass is conserved, but a uniform mixing
  ratio does not stay uniform: in the 48×48×20 hydrostatic test column with Kz
  up to 50 m²/s, a field that starts at 1.0 everywhere spreads to 0.80-1.08
  within two days. This is REAM's formulation, reproduced faithfully.
- **Only exactly-still boundary faces are exactly zero-flux.** A float32 sweep
  takes the flux through an end face with `u >= 0` from its recurrence, which
  is accurate to ~1e-7 of the line's mass flux. At a face whose wind is
  exactly zero it is now exactly zero
  ([Deviations](#-deviations-from-ream), item 5). At a face with a tiny but
  non-zero wind, such as 1e-17 m/s from round-off, the ~1e-7 remainder
  returns. `adjust_winds` treats round-off residuals as zero for this reason.
  Real boundary winds are orders of magnitude larger, and there the error is
  ~1e-7 of the real flux.
- **The float32-state path will break in a future JAX release.** With
  `state_dtype=None` and a float32 `q`, `advect3d` does not cast the met
  fields to float32, and the sweep's result is scattered back as float64.
  JAX 0.11 warns about this (`FutureWarning`); a later release will make it an
  error. The default float64 state is unaffected.
- **GPU memory, not time, is the limit.** A 12 GB card fits about 64 million
  cell-tracers per `mint` call, so larger problems must be run in tracer
  chunks. Tracers are independent, so chunking is exact
  ([Runtime scaling](#5-runtime-scaling)).

---

## 🔁 Reproducibility, and a genuine discontinuity

`IMXMN`, Walcek's local-extremum flag, is a tie comparison:
`q[i] >= max(q[i-1], q[i+1]) || q[i] <= min(...)`. On a *flat* region every
cell satisfies it exactly, so a 1-ulp perturbation flips the classification.
That matters because a cell's flag feeds its **neighbour's** face-value
widening (coefficient 1.0 against 1.5-1.75), so a flip changes the results by
O(1e-4).

Measured on a cone over a flat background in float64: one sweep reproduces to
2e-16 between `jit` and eager execution. Two sweeps amplify that to 4e-4 and
three to 9e-4, with ten of 336 background cells changing classification.

So `jit` against eager, CPU against GPU, and float32 against float64 cannot be
expected to agree beyond ~1e-3 for a composed step on a field with ties. No
test asserts bit-equality across those axes at driver level. The 1-D kernels,
being a single sweep, are fine. For gradients, `jax.grad` treats the flag as a
constant. That is the correct subgradient of a `where`, but it carries no
information about the classification, and near flat regions the function
really is discontinuous.

---

## 🔬 Deviations from REAM

Everything else is a faithful transcription, down to reproducing REAM's own
inconsistencies: the placeholder `12`s in the `FFMWL` molecular-weight table, the dead
double assignment in `VADVCT`'s outflow branch, and the `KB1 = 2` clamp. These
seven are departures, each deliberate:

1. **`ALPHA` is guarded against an empty line.** REAM divides
   unconditionally, so a line whose tracer mass is exactly zero gives `0/0`.
   REAM never hits this because its tracers all carry background values, but a
   NaN would poison the line and every gradient through it. A zero-mass line
   has nothing to rescale, so `ALPHA = 1` is the only sensible value, and it
   cannot change any result REAM would have produced.
2. **The diffusion solve defaults to float32** with a mass rescale, where REAM
   uses float64 throughout (see
   [Precision](#-precision-hand-it-a-float64-state)). Two details keep this
   exact:
   - The float32 solution is applied as an *increment* on the float64 state,
     `C + (x32 - C32)`. A layer the solve leaves alone therefore comes back
     bit-identical rather than re-rounded to float32.
   - The rescale is confined to the transported interior, `k >= topk`. Its
     target is that interior's initial mass plus the exchange across the
     interface above it; in backward Euler that exchange is exactly
     `dt*kz*(C[topk-1] - C[topk])/delh` per sub-cycle.

   A whole-column rescale also scaled the held top layers that `mint` then
   overwrites. Whenever those held tracer, which in REAM they always do, the
   interior kept an unbalanced remainder: +4e-9 to +5e-9 of its mass per step. Now the
   interior conserves to float64 when `kz` into the held layer is zero. When
   it isn't, it keeps REAM's genuine top-boundary sink, to float32 accuracy
   in the exchange.
3. **`exit(0)` becomes a returned diagnostic.** REAM aborts the run on a
   negative after diffusion (`mint.cpp:404`) and on a >2% mass imbalance
   (`mint.cpp:143`). Those are reported in `TransportDiagnostics` instead.
4. **REAM's sub-step retry is not ported.** On a negative, `MINT` retries with
   `DTIN = DTMMX`. But `DTMMX = DTIN/2.0` is commented out (`mint.cpp:537`),
   so `DTMMX` keeps its initial `1e20`, and the retry runs a 1e20-second step.
   It also jumps to `a65` without incrementing `LTIMC`, so nothing bounds it.
   **That path is an unbounded loop in REAM as it stands.** `mint` takes a
   fixed `nsub` and reports the negatives it saw. Adaptive sub-stepping should
   be designed from scratch rather than ported, and it would then need
   record-and-replay, since `lax.while_loop` has no transpose rule.
5. **A still end face carries exactly zero flux.** Walcek's recurrence
   doesn't compute the flux through a face with `u >= 0` directly. It carries
   it along the chain as a running sum of upstream mass changes, which is zero
   at a still face in exact arithmetic but float32 round-off (~1e-7 of the
   line's mass flux) in practice. REAM's `ADVECT1D` and `VADVCT`, which run in
   `float`, report that remainder, and `ALPHA` adds it to the line. The face
   below the surface is still in every run, so this was a phantom surface
   flux of ~1e-9 of the domain mass per step (~1e-4 per model year), against
   1e-19 in float64. The two end fluxes are now set to zero wherever that
   face's wind is exactly zero. This touches only what `ALPHA` and the flux
   diagnostics read; the Walcek cell update is unchanged.
6. **The pressure pre-update and `adjust_winds` are area-weighted, like the
   tracer kernel** (`area_weighted=True`, the default in `pressure_pre_update`,
   `advect3d`, `mint` and `adjust_winds`). REAM's Walcek kernel moves tracer
   with the flux `u*dt*DP_donor*DX0_donor`, divided by the receiving cell's
   area `DX0**2` (`DX0 = DX/XMSF`). But its `TPSX`/`TPSY` update
   (`advection.cpp:474-540`), and `ADJUV`/`ADJW` too, change `DP` by
   `u*dt*DP_donor/DX0_donor` with no area weighting. The two agree only where
   `XMSF` is the same in both cells. Elsewhere they differ by
   `(DX0_donor/DX0_i)**2 ~ 1 + 2*dln(XMSF)`, so the tracer is moved with a
   slightly different air flux from the one that updates the air. A uniform
   field then drifts, and `ALPHA` rescales each line to the wrong total. None
   of the idealised tests could see it, because they all use a constant
   `XMSF`. On real WRF met on REAM's China 36 km Lambert grid (`XMSF`
   0.991-1.065), a well-mixed tracer lost **~2% of its mass in a week** with
   REAM's form. One 100 s step on that grid:

   | | mean `q - 1`, uniform field | `ALPHA` max |
   |---|---|---|
   | REAM's form (`area_weighted=False`) | -1.3e-5 | 1.00003 |
   | area-weighted (default) | ~1e-8 | 1.000001 |

   `area_weighted=False` reproduces REAM exactly; the reference tests against
   the C use it. Use the same setting in `adjust_winds` and `mint`, or the winds
   are consistent with the wrong pressure update.
7. **The horizontal flux conversion uses the same `g` as `P2M`**
   (`g_flux`, default `g_p2m`). REAM converts `ADVECT1D`'s fluxes with
   `*100/9.81` (`advection.cpp:140`) but builds the line masses with
   `P2M = DX**2*100/9.8`. `ALPHA` balances one against the other, so every line
   with net flow through its ends is rescaled by ~0.1% of that end flux. It is
   small next to item 6, but it is why a uniform field was still off by ~4e-6
   per step with a constant map factor. With both fixed, a uniform field under
   divergent, adjusted winds stays at 1 to **1e-15** and `ALPHA` is exactly 1.
   `g_flux=9.81` (with `area_weighted=False`) reproduces REAM.

One more thing worth knowing rather than fixing: `ADVECT`'s `EM` diagnostic is
dead in REAM, because `EMX`/`EMY`/`EMZ` are function-local and never read. It
is also a cancellation 7-8 orders of magnitude below the flux scale, so float32
cannot resolve it anyway. It is computed and returned here for structural
fidelity only.

---

## 🧭 Index conventions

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

---

## 💡 Examples

```bash
python examples/01_solid_body_rotation.py          # ~8 s
python examples/02_plume_stability.py --steps 2000 # ~7 min, 9 configurations
```

Both write to `examples/output/`:

| file | what it shows |
|---|---|
| `rotation_surface.gif`, `rotation_montage.png` | a cone and a slotted cylinder through one full revolution |
| `plume_wind_kz.png` | steady-state x-z sections, wind x diffusivity |
| `plume_heights.png` | steady-state x-z sections by source height |
| `plume_stability.png` | convergence and mass history, all nine cases |
| `plume_evolution.gif` | one plume developing from empty to steady state |
| `plume_dashboard.gif` | **one large animation of everything**: the nine wind/diffusivity conditions, the three source heights, three slice directions (x-z, plan, cross-wind) and a live cursor on the convergence trace |
| `plume_cases/plume_u<u>_kz<kz>.png` | a sheet per case: x-z and plan sections for all three source heights, plus that case's own convergence and mass history |

Both scripts print quantitative metrics as well as plotting, so they double as
integration checks.

---

## 📁 Repository layout

```
MINT/
  src/mint/      the library
  tests/                   1328 tests; pytest tests -q
  reference/               C++ harnesses, case corpora, numpy oracles
  benchmarks/              bench_scaling.py, mass_conservation.py,
                           bench_advect3d.py, precision_drift_decomposition.py
    output/                benchmark CSVs and figures
  examples/                01_solid_body_rotation.py, 02_plume_stability.py
    output/                figures and animations the examples write
```

The module docstrings carry the line-by-line REAM references. This file is the
map and the record of the decisions everything else depends on.

---

## 🔗 Part of the JaxREAM family

`mint` is one of the standalone libraries that [JaxREAM](https://github.com/fzhao70/JaxREAM) couples into a full regional chemical transport model. Each library works on its own, with arrays in and arrays out.

<table><tr>
<td align="center" width="96"><a href="https://github.com/fzhao70/JaxREAM"><img src="assets/modules/jaxream.svg" width="40" alt="jaxream"><br><b>jaxream</b></a><br>coupler</td>
<td align="center" width="96"><a href="https://github.com/fzhao70/SMVGEAR"><img src="assets/modules/smvgear.svg" width="40" alt="smvgear"><br><b>smvgear</b></a><br>chemistry</td>
<td align="center" width="96"><a href="https://github.com/fzhao70/MINT"><img src="assets/modules/mint.svg" width="40" alt="mint"><br><b>mint</b></a><br><i>this repo</i></td>
<td align="center" width="96"><a href="https://github.com/fzhao70/DepConv"><img src="assets/modules/depconv.svg" width="40" alt="depconv"><br><b>depconv</b></a><br>deposition</td>
<td align="center" width="96"><a href="https://github.com/fzhao70/FastJ"><img src="assets/modules/fastj.svg" width="40" alt="fastj"><br><b>fastj</b></a><br>photolysis</td>
<td align="center" width="96"><a href="https://github.com/fzhao70/EMIS_GEOS"><img src="assets/modules/emis_geos.svg" width="40" alt="emis_geos"><br><b>emis_geos</b></a><br>emissions</td>
<td align="center" width="96"><a href="https://github.com/fzhao70/Chem_Grid"><img src="assets/modules/chem_grid.svg" width="40" alt="chem_grid"><br><b>chem_grid</b></a><br>grid</td>
</tr></table>

## 📄 License

MINT is released under the [Mozilla Public License 2.0](LICENSE) (MPL-2.0).
You may use, modify and distribute it, including in larger works under other
licenses. Modified versions of MPL-covered source files must stay under the
MPL and be made available in source form.

The MPL covers the code in this repository only. REAM's own source is not
included; `reference/build.sh` reads it from a local checkout you supply.

---

## 📚 References

- Walcek, C. J. (2000), *Minor flux adjustment near mixing ratio extremes for
  simplified yet highly accurate monotonic calculation of tracer advection*,
  J. Geophys. Res., **105**(D7), 9335-9348.
- REAM source files cited throughout: `advection.cpp`, `mint.cpp`,
  `emissions.cpp`, `intrdat.cpp`, `read_wrf.cpp`, `read_kfeta.cpp`,
  `ream.cpp`, `tracers.cpp`, `constants.cpp`.

<div align="center">
<br>
<a href="https://github.com/fzhao70/JaxREAM"><img src="assets/logo.svg" width="56" alt="mint in the JaxREAM family"></a>
<br>
<sub>Part of the <a href="https://github.com/fzhao70/JaxREAM">JaxREAM</a> family of modular JAX atmospheric-chemistry libraries</sub>
</div>
