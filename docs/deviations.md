# Known limitations and deviations from REAM

[Back to the README](../README.md)

## Known limitations

- **The winds must be mass-consistent.** A `wb` that doesn't satisfy
  continuity with `ub`, `vb` and the next `dp` creates or destroys air, and
  tracer, every step; it is worst at the ground. Build the winds with
  `adjust_winds` ([Mass-consistent winds](method.md#mass-consistent-winds)).
- **With REAM's Kz diffusion a well-mixed tracer is not a fixed point.**
  REAM (`mint.cpp:207`) diffuses number concentration `q*den`, not mixing
  ratio. Wherever density falls with height, that adds an upward flux
  proportional to `K*q*d(den)/dz`. Mass is conserved, but a uniform mixing
  ratio does not stay uniform: in the 48×48×20 hydrostatic test column with Kz
  up to 50 m²/s, a field that starts at 1.0 everywhere spreads to 0.80-1.08
  within two days. This applies to `diffuse_absolute_molec=True` only; the
  default mixing-ratio form keeps the field uniform
  ([Deviations](#deviations-from-ream), item 8).
- **The default float32 solve keeps a uniform mixing ratio to round-off, not
  exactly.** In a float64 solve (`dtype=jnp.float64`) the uniform field is an
  exact fixed point of the mixing-ratio form (8e-14 after 288 steps on real
  met). In the float32 solve it moves by the solve's round-off: up to 3.5e-5
  anywhere in a one-day real-met run, and in the closed test domain, where no
  boundary resets it, 1.4e-4 after two days and 7e-4 after 30 (4e-12 in all
  float64). The column mass is exact either way, because the rescale restores
  it in float64.
- **Only exactly-still boundary faces are exactly zero-flux.** A float32 sweep
  takes the flux through an end face with `u >= 0` from its recurrence, which
  is accurate to ~1e-7 of the line's mass flux. At a face whose wind is
  exactly zero it is now exactly zero
  ([Deviations](#deviations-from-ream), item 5). At a face with a tiny but
  non-zero wind, such as 1e-17 m/s from round-off, the ~1e-7 remainder
  returns. `adjust_winds` treats round-off residuals as zero for this reason.
  Real boundary winds are orders of magnitude larger, and there the error is
  ~1e-7 of the real flux.
- **The float32-state path will break in a future JAX release.** With
  `state_dtype=None` and a float32 `q`, `advect3d` does not cast the met
  fields to float32, and the sweep's result is scattered back as float64.
  JAX 0.11 warns about this (`FutureWarning`); a later release will make it an
  error. The default float64 state is unaffected.
- **`periodic_x` is for a Mercator band.** One map factor serves both
  horizontal directions, so a regular latitude-longitude grid is not
  supported, and there is no pole
  ([A grid around a latitude band](usage.md#a-grid-around-a-latitude-band-periodic_x)).
- **GPU memory, not time, is the limit.** A 12 GB card fits about 64 million
  cell-tracers per `mint` call, so larger problems must be run in tracer
  chunks. Tracers are independent, so chunking is exact
  ([Runtime scaling](performance.md#5-runtime-scaling)).

## Deviations from REAM

Everything else is a faithful transcription, down to reproducing REAM's own
inconsistencies: the placeholder `12`s in the `FFMWL` molecular-weight table, the dead
double assignment in `VADVCT`'s outflow branch, and the `KB1 = 2` clamp. These
eight are departures, each deliberate:

1. **`ALPHA` is guarded against an empty line.** REAM divides
   unconditionally, so a line whose tracer mass is exactly zero gives `0/0`.
   REAM never hits this because its tracers all carry background values, but a
   NaN would poison the line and every gradient through it. A zero-mass line
   has nothing to rescale, so `ALPHA = 1` is the only sensible value, and it
   cannot change any result REAM would have produced.
2. **The diffusion solve defaults to float32** with a mass rescale, where REAM
   uses float64 throughout (see
   [Precision](method.md#precision-hand-it-a-float64-state)). Two details keep this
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
8. **The Kz diffusion acts on the mixing ratio** (`diffuse_absolute_molec=False`,
   the default in `mint`; `absolute_molec=False` in `vertical_diffusion`).
   The switch is named for the non-default: keep it `False` unless testing
   against REAM.
   REAM's `TDIFFU_ZYZ` solves `dC/dt = d/dz(K dC/dz)` for the number density
   `C = q*den`, whose steady state is a uniform `C`. Where the air thins with
   height a well-mixed tracer is therefore pulled apart: the surface loses
   tracer to the layers above. The default here solves

       d(C h)/dt = F(above) - F(below),   F = K * den_interface * (q_upper - q_lower) / delh

   with `den_interface` the mean of the two layers. Row `k` of the matrix
   then has `rho/den[k]` on its own terms and `rho/den[k-1]`, `rho/den[k+1]`
   on the couplings. **Mass is conserved exactly as before**: the
   thickness-weighted column sums still telescope to `h`, so `sum(C*h)`, i.e.
   each column's `sum(q*den*dzq)`, is invariant in a float64 solve; the
   default float32 solve, its float64 mass rescale and the `keep_from`
   exchange (item 2) are unchanged in design, the exchange being the same
   mixing-ratio flux. And `C = q0*den` solves every row, so a uniform mixing
   ratio is a fixed point.

   **`diffuse_absolute_molec=True` (`absolute_molec=True`) reproduces REAM**,
   bit for bit as before this became the default. `diffuse_column`, the port
   of `TDIFFU_1D` that the C++ corpus is checked against, is REAM's form
   unless it is given `den`.

   Measured, both forms, default precision unless noted:

   | | mixing-ratio form (default) | REAM's form |
   |---|---|---|
   | one column, `sum(q*den*dzq)` after a call (tests) | unchanged to 1e-13 | unchanged to 1e-13 |
   | real met, diffusion alone, 288 steps, GEOS-Chem CO field: largest change of any column's mass in a step | 1.1e-15 | 1.1e-15 |
   | closed 3-D domain, 576 full steps: domain mass | -8.5e-15 … -2.0e-15 | -2.9e-15 … -1.9e-15 |
   | the same, all float64 | +8.9e-16 … +1.2e-13 | -4.1e-14 … -5.7e-15 |
   | closed 3-D domain, 8640 full steps (30 days): domain mass | -7.9e-14 … -3.9e-14 | -6.5e-14 … -3.9e-14 |
   | the same, all float64 | +1.5e-13 … +9.8e-13 | -5.7e-13 … -1.1e-13 |
   | closed domain, uniform tracer after 576 steps | 1 ± 1.4e-4 (all float64: ± 4e-13) | 0.80 - 1.08 |
   | real met, one day, uniform tracer and inflow: surface at 490 station cells, day mean | 1.000000 | 0.9756 |
   | the same, 15-17 h local | 1.0000 | 0.955-0.957 |
   | the same, largest deviation anywhere | 3.5e-5 (all float64: 8e-7) | -20% / +11% |
   | the same, tracer mass / air mass of the interior at the end | 1 - 4.3e-7 (all float64: 1 - 7e-9) | 1 - 1.56e-4 |

   The closed domain is the problem of
   [Mass conservation](validation.md#4-mass-conservation); the real-met day is eastern
   China at 36 km, 78×108×35, 300 s steps from 2018-03-13 16 UTC, `topk = 6`.
   With REAM's form the 1.56e-4 leaves through the held top and lateral cells,
   which are reset to the uniform value every step. The 4e-7 of the default
   precision comes with the float32 sweeps: it is the same in both forms
   (REAM's form gives 1 - 1.553e-4 in all float64), and the float32 diffusion
   alone accounts for 1e-9 of it.
9. **A gradual near-extremum rule, as an option** (`extremum_width`, off by
   default, on `mint`, `advect3d`, `advect1d` and `vadvct`; all three sweeps).
   Walcek's `IMXMN` is a yes/no test and the coefficient it selects jumps from
   1.0 to 1.5 or `1.75 - 0.45*C`, so the step is discontinuous in the mixing
   ratio wherever two neighbouring cells are nearly equal. With
   `extremum_width=w` the flag becomes

       weight = clip(0.5 - s/(2*w), 0, 1),   s = d1*d2 / max(|d1|, |d2|)**2

   from the cell's two one-sided slopes `d1`, `d2` (slopes below 1e-5 of the
   local value count as zero), and the two coefficient overwrites become two
   blends in the same order. The weight is 1 for a clear extremum, 0 for a
   clearly monotone cell, 0.5 where one side is flat; with weights of exactly
   0 and 1 the result is Walcek's. The bracket, the clamp and `ALPHA` are
   untouched, so the bounds and the mass budget are those of the default.
   `mint.GRADUAL_WIDTH = 0.25` is the tested width. What it is for, what it
   costs and the measurements are under
   [A steady-state jitter](validation.md#a-steady-state-jitter-worth-knowing-about).

One more thing worth knowing rather than fixing: `ADVECT`'s `EM` diagnostic is
dead in REAM, because `EMX`/`EMY`/`EMZ` are function-local and never read. It
is also a cancellation 7-8 orders of magnitude below the flux scale, so float32
cannot resolve it anyway. It is computed and returned here for structural
fidelity only.
