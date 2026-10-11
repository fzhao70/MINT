# How MINT works

[Back to the README](../README.md)

## What is implemented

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

## The scheme, in brief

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
Written in the original layer order, row `k` of REAM's implicit matrix has
diagonal `1 + a_up[k] + a_dn[k]` and off-diagonals `-a_up[k]`, `-a_dn[k]`. The
thickness-weighted column sums telescope, because each `h` cancels against the
`1/h` inside its own coefficient, leaving exactly `h[j]`. So `sum(C*h)` is
invariant, and REAM's runtime 2% mass check can never fire. It also means the
operator is fragile to rounding, which is the subject of
[Precision](#precision-hand-it-a-float64-state). Unit row sums additionally
make a constant *concentration* profile a fixed point, up to the rounding of
`1 + a_up + a_dn`. A constant *mixing ratio* is not one in REAM's form, which
is why the default here is the mixing-ratio form
([Deviations](deviations.md#deviations-from-ream), item 8): each coupling is weighted by
the interface density over the layer's own, the same column sums telescope, so
`sum(C*h)` is conserved in exactly the same way, and the fixed point is a
constant mixing ratio.

## Mass-consistent winds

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
exactly zero (see [Deviations](deviations.md#deviations-from-ream), item 5, for why that
matters).

Measured with `benchmarks/ground_trap.py` in a closed domain. A tracer layer
released aloft sinks to the ground in a non-divergent overturning cell; the
exact answer is that its mass never changes:

| winds | air-mass error per step, `max|tpsz/dp - 1|` | tracer mass after 1 / 3 / 5 / 9 / 10 days |
|---|---|---|
| consistent overturning cell | 2.2e-16 | 1.000000 throughout |
| same cell + 2e-6 s⁻¹ subsidence that no horizontal divergence balances | 7.2e-2 | 0.99996 / 0.62 / 0.18 / 0.012 / **0.006** |
| the biased met passed through `adjust_winds` | 3.8e-15 | 1.000000 throughout |

![The ground trap and adjust_winds](../benchmarks/output/ground_trap.png)

The unit tests (`tests/test_adjust.py`) check the property directly on random
divergent winds and pressure tendencies: `tpsz` matches `dp + dt*dpdt` to
1e-13 relative, the surface residual is below 1e-15, and consistent winds pass
through unchanged. Differences from the C: float64 throughout (REAM's `ADJUV`
is `float`), `DSIG` taken per column as `dp/sum(dp)` (REAM's `DSIG` whenever
`dp = DSIG*PSB`), no Courant-driven step halving, and area-weighted face
fluxes by default, so the winds match the tracer kernel where the map factor
varies ([Deviations](deviations.md#deviations-from-ream), item 6; `area_weighted=False` for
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

## Precision: hand it a float64 state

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

Both are now fixed ([Deviations](deviations.md#deviations-from-ream), items 2 and 5); the
full-domain measurements under [Mass conservation](validation.md#4-mass-conservation) are
taken with the fixes in place.

What the split buys is *conservation*, not float64 *accuracy*. After ten
steps, the float32 sweeps differ from float64 by ~2% in the field. The reason
is that the `IMXMN` extremum test is a tie comparison and therefore
discontinuous; see
[Reproducibility](#reproducibility-and-a-genuine-discontinuity).

Two traps, both already dealt with in the code:

1. **The mass sums must use unrounded geometry.** Casting `layerh` to float32
   and then reusing it for the mass bookkeeping makes the rescale conserve the
   *rounded* `sum(C*h)`: 8.5e-7 per year instead of 4.4e-12.
2. **The rescale must multiply in the state dtype.** A float32 rescale on a
   float32 state only moves the drift from -3.6e-3 to -3.0e-3 per year,
   because the multiply rounds, and that rounding is systematic too.

## Reproducibility, and a genuine discontinuity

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

`extremum_width` ([Deviations](deviations.md#deviations-from-ream) item 9) removes this
discontinuity: the flag becomes a weight that is continuous in the mixing
ratio and that round-off on a flat stretch cannot move (0.5 there, to 1e-3,
in float32 and float64 alike), and its derivative is part of the gradient.

## References

- Walcek, C. J. (2000), *Minor flux adjustment near mixing ratio extremes for
  simplified yet highly accurate monotonic calculation of tracer advection*,
  J. Geophys. Res., **105**(D7), 9335-9348.
- REAM source files cited throughout: `advection.cpp`, `mint.cpp`,
  `emissions.cpp`, `intrdat.cpp`, `read_wrf.cpp`, `read_kfeta.cpp`,
  `ream.cpp`, `tracers.cpp`, `constants.cpp`.
