<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="MINT" src="assets/banner-light.svg" width="860">
</picture>

<p>
  <a href="LICENSE"><img alt="license: MPL 2.0" src="https://img.shields.io/badge/license-MPL%202.0-blue"></a>
  <img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white">
  <img alt="built with: JAX" src="https://img.shields.io/badge/built%20with-JAX-orange">
  <img alt="runs on: GPU | CPU" src="https://img.shields.io/badge/runs%20on-GPU%20%7C%20CPU-brightgreen">
  <img alt="differentiable: jit + grad" src="https://img.shields.io/badge/differentiable-jit%20%2B%20grad-blueviolet">
</p>

<p>
  <a href="#install"><b>Install</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#validation"><b>Validation</b></a> ·
  <a href="#examples"><b>Examples</b></a> ·
  <a href="#documentation"><b>Documentation</b></a> ·
  <a href="#notes"><b>Notes</b></a>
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
> [Precision](docs/method.md#precision-hand-it-a-float64-state).

<p align="center"><img src="examples/output/rotation_surface.gif" alt="a cone and a slotted cylinder through one full revolution"></p>

<p align="center"><img src="examples/output/plume_dashboard.gif" alt="the nine wind/diffusivity conditions, the three source heights, three slice directions (x-z, plan, cross-wind) and a live cursor on the convergence trace"></p>

<p align="center"><img src="examples/output/band_circuit.gif" alt="five tracers going around a Mercator latitude band with periodic_x=True, one released on the seam"></p>

## Install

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
[Precision](docs/method.md#precision-hand-it-a-float64-state)).

## Quick start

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
REAM's index ranges and with REAM's clipping thresholds. One thing differs by
default: the Kz diffusion acts on the mixing ratio, not on the number density
as in REAM, so a well-mixed column stays well mixed
(`diffuse_absolute_molec=True` gives REAM's form back; see
[Deviations](docs/deviations.md#deviations-from-ream), item 8). `jax.jit` and
`jax.grad` both work through it. By default it keeps the tracer state in
float64 and runs the sweeps and the solve in float32, which is fast and, as
[measured in the evaluation](docs/validation.md#4-mass-conservation), conserves mass as
well as all-float64 does.

`adjust_winds` matters as much as the transport itself. It is REAM's own
`ADJUV`/`ADJW` step: it adjusts `u` and `v` and rebuilds `wb` from continuity,
so the air mass the winds carry matches the next step's `dp`. Skip it with
winds that don't already satisfy continuity, and tracer that reaches the
ground disappears; see [Mass-consistent winds](docs/method.md#mass-consistent-winds).

## How it works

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

The scheme, the mass-consistent winds, precision, the module map and the index conventions are in [docs/method.md](docs/method.md) and [docs/usage.md](docs/usage.md).

## Validation

**At a glance** (details and reproduction commands in the [evaluation](docs/validation.md)):

| | |
|---|---|
| Agreement with the REAM C++ | Walcek kernels within 2.8e-7 relative (float32 round-off) on 288 cases; diffusion within 1e-12 on 189 cases |
| Mass conservation, default float64-state / float32-sweep split | float64 round-off in a closed 3-D domain: ≤2.3e-16 per full step, ≤3.8e-15 after 576 steps (2 days), the same as all-float64 |
| Shape preservation | no negatives in any run; advection creates no new extrema beyond float32 round-off |
| Mass-consistent winds | `adjust_winds` (REAM's `ADJUV`) closes each step's air mass to 1e-15; without it a biased `w` lost 99% of a sinking tracer in 10 days |
| Speed, one full step, 150×150×35, 52 tracers | 72 ms on an RTX 4070 Ti vs 3.1 s on a 16-core Ryzen 9 5950X; the GPU is ~40-50× faster from 100×100 grids or 32 tracers up |
| Tests | 1325, passing on CPU (JAX 0.11.2) |

![The ground trap and adjust_winds](benchmarks/output/ground_trap.png)

![Surface CO](benchmarks/output/real_met/real_met_surface_co.png)

*Surface CO on days 1, 3, 5 and 7 at 00 UTC. Each row has its own colour
scale.*

![Runtime vs grid size](benchmarks/output/runtime_vs_grid.png)

## Examples

```bash
python examples/01_solid_body_rotation.py          # ~8 s
python examples/02_plume_stability.py --steps 2000 # ~7 min, 9 configurations
python examples/03_periodic_band.py                # ~1 min on a CPU
```

The scripts print quantitative metrics as well as plotting, so they double as
integration checks.

The files they write and what each shows are listed in [docs/usage.md](docs/usage.md#examples).

## Documentation

| page | what is in it |
|---|---|
| [docs/usage.md](docs/usage.md) | shapes, dtypes and units of every input, boundary conditions, `periodic_x`, index conventions, the examples and the repository layout |
| [docs/method.md](docs/method.md) | the modules, the scheme, mass-consistent winds, precision, reproducibility, references |
| [docs/validation.md](docs/validation.md) | agreement with the REAM C++, the numpy oracle, idealised tests, the steady-state jitter, mass conservation |
| [docs/real_meteorology.md](docs/real_meteorology.md) | a week on real WRF meteorology with uniform, CO and NOx tracers |
| [docs/performance.md](docs/performance.md) | runtime scaling on a GPU and a CPU, and splitting tracers over several GPUs |
| [docs/deviations.md](docs/deviations.md) | the notes and the numbered deviations from REAM |

## Notes

- **The winds must be mass-consistent.** A `wb` that doesn't satisfy
  continuity with `ub`, `vb` and the next `dp` creates or destroys air, and
  tracer, every step; it is worst at the ground. Build the winds with
  `adjust_winds` ([Mass-consistent winds](docs/method.md#mass-consistent-winds)).
- **`periodic_x` is for a Mercator band.** One map factor serves both
  horizontal directions, so a regular latitude-longitude grid is not
  supported, and there is no pole
  ([A grid around a latitude band](docs/usage.md#a-grid-around-a-latitude-band-periodic_x)).

The other notes are in [docs/deviations.md](docs/deviations.md).

## Part of the JaxREAM family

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

## License

MINT is released under the [Mozilla Public License 2.0](LICENSE) (MPL-2.0).
You may use, modify and distribute it, including in larger works under other
licenses. Modified versions of MPL-covered source files must stay under the
MPL and be made available in source form.

The MPL covers the code in this repository only. REAM's own source is not
included; `reference/build.sh` reads it from a local checkout you supply.

---

<div align="center">
<br>
<a href="https://github.com/fzhao70/JaxREAM"><img src="assets/logo.svg" width="56" alt="mint in the JaxREAM family"></a>
<br>
<sub>Part of the <a href="https://github.com/fzhao70/JaxREAM">JaxREAM</a> family of modular JAX atmospheric-chemistry libraries</sub>
</div>

<div align="center">
<br>
<img src="assets/figure03_bg.png" height="110" align="middle" alt="Atmospheric Chemistry, Wang Group">
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/uwyo_logo_dark.svg">
  <img src="assets/uwyo_logo.svg" height="100" align="middle" alt="University of Wyoming">
</picture>
</div>
