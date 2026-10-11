# Evaluation

[Back to the README](../README.md)

Five independent lines of evidence. Everything below can be reproduced from
this repository with the command given in each subsection.

## 1. Agreement with the REAM C++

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

## 2. A sequential numpy oracle, for the drivers

`ADVECT` and `MINT` read model globals, so they cannot be lifted. Instead,
`reference/seq_reference.py` and `reference/seq_advect3d.py` transcribe the
kernels and the `ADVECT` driver as plain scalar numpy loops, on top of the
1-D oracles that *are* validated against the C++. `advect3d` matches that
transcription on 12 randomised cases (`topk` 1 and 2, both `ifhadv` settings)
to 5e-5 on `q`, 2e-6 on the pressure fields and 2e-4 on the fluxes.

The oracle is also the debugging tool. It shares the C's operation order while
being steppable in Python, which is what isolated the FMA contraction above.

## 3. Idealised physics tests

The oracle was written from the same C as the driver, so agreement does not
prove that either reads REAM correctly. Idealised cases do:

- **Solid-body rotation** (`examples/01_solid_body_rotation.py`): a cone and
  a slotted cylinder rotate around the domain centre for 640 steps, exactly
  one revolution, at Courant 0.393. The mass drift, net of the reported
  boundary flux, is -4.5e-9, with **zero overshoot and zero negatives**. The
  cylinder's slot is still open after a full revolution, and the cone's peak
  is retained exactly while its flanks spread 6% and its footprint grows 31%.
  The normalised L1 error is 0.177 (L2 0.246).

  ![Solid-body rotation](../examples/output/rotation_montage.png)

- **Continuous-source plume** (`examples/02_plume_stability.py`): 2000 steps
  (167 h of model time, 4.9x the slowest domain transit) across nine
  wind/diffusivity combinations with three source heights. Every case reaches
  a steady state: the domain mass ramps linearly and then plateaus, flat to
  **4.5e-6**. **Nothing ever goes negative**: 0 cells needed the floor in
  108,000 steps of accumulated integration, and the fields stay finite. The
  physics comes out right too. An elevated release above the PBL stays a thin
  ribbon because Kz is ~0 there, a mid-level release fans down to the surface,
  and a near-surface release fills the PBL.

  ![Plume steady states](../examples/output/plume_wind_kz.png)

- **Direction and speed**: a blob moves downwind on all three axes for both
  wind signs, which pins `W = -WB` (positive `WB` is upward). Horizontal
  displacement matches `u*dt/dx` to within 10% over ten steps.

The rotation and plume numbers were last measured on 2026-09-27, just before
the fixes in [Deviations](deviations.md#deviations-from-ream) items 6-7 became the default.
Both examples use a constant map factor, so item 6 does not change them. Item 7
(one `g` in `ALPHA`'s balance) can shift them slightly wherever tracer crosses
the domain edge; they have not been rerun since.

`pytest tests -q` runs **1416 tests** on the CPU (20 min): 1415 pass and one is an
expected failure, the plume-jitter test with the default diffusion (below).

### A steady-state jitter worth knowing about

With a steady wind and a steady source the plume should come to rest. With
Walcek's scheme as published, and as REAM runs it, it often does not: a few
cells beside a maximum keep changing, in a fixed cycle of some tens of steps,
by about 1e-3 of the plume's peak per step (1-3% of their own value). The
mass budget does not see it and it does not grow.

**The cause is the yes/no near-extremum rule.** The two cells beside a local
maximum or minimum get a larger face-value coefficient (1.5 or
`1.75 - 0.45*C` instead of 1.0), and which cell *is* the extremum is the tie
comparison `IMXMN`. Where a standing maximum lies between two cells, a
difference of 1e-4 between them moves the flag, and the flag moves a few
percent of tracer. Measured on the test fixture
(`tests/test_plume.py`, level 12, near-surface source, a 13-step cycle):

| step | cell 6 | cell 7 | cell 8 | flagged |
|---|---|---|---|---|
| 2 | 0.17273 | 0.40275 | 0.40326 | 8 |
| 3 | 0.17270 | 0.40345 | 0.40328 | 7 |
| 4 | 0.16807 | 0.40854 | 0.40363 | 7 |
| 7 | 0.16382 | 0.40945 | 0.40946 | 8 |
| 8 | 0.16805 | 0.40405 | 0.40986 | 8 |

Cell 7 passes cell 8 by 0.04%; cell 6 then sends it 15% more per step; the
surplus moves on into cell 8, which becomes the maximum; the rule switches
back. It is not a time-splitting resonance, not the Kz diffusion and not
precision:

- with the flag forced off the same runs settle (to 2e-6, the plume still
  filling in at the outflow end); advection alone, with no diffusion, is
  steady to 5e-10: the diffusion only supplies the rounded maximum downwind
  of the source that the flag then acts on;
- one line of cells with Walcek's sweep written out from `advection.cpp` in
  plain float64 numpy, a fixed source and a linear loss shows it: of 301
  source widths 13 never settle (three bands, where the maximum passes from
  one cell to the next), 2.7e-3 of the peak per step, and none with the flag
  off or with the larger coefficient switched on everywhere;
- **sub-steps do not cure it**: 12 and 13 of the 301 lines with 2 and 4
  sub-steps, with a larger amplitude. An earlier version of this section
  recommended `nsub=4`; that was a coincidence of this one fixture (below);
- a steady state does exist for those lines, and holds if the run is started
  on it, but a start from an empty domain ends in the cycle: the switch
  throws the lead of one cell over the other to ten times its steady value,
  and on the way back it crosses zero.

On a uniform background there is a second form of the same thing, described
under [Reproducibility](method.md#reproducibility-and-a-genuine-discontinuity): the
flag of the empty cell next to a plume is decided by round-off. REAM's Kz
diffusion happens to hide it (it tilts an empty background); the default
mixing-ratio form keeps the background flat and shows it.

**The cure is the gradual rule, `extremum_width`** (off by default; a
deliberate deviation, [Deviations](deviations.md#deviations-from-ream) item 9). The flag
becomes a weight between 0 and 1 from the two one-sided slopes of the cell,
and the coefficient is blended with it, so a small difference between two
cells gives a small change. Per-step change at steady state relative to the
peak, cells `i < 30` of the fixture, 40 steps after 3 transits:

| case | Walcek's flag (default) | `extremum_width=0.25` |
|---|---|---|
| REAM diffusion, 1 sub-step | 8.1e-04 | 3.4e-08 |
| REAM diffusion, 2 sub-steps | 2.0e-03 | 2.3e-07 |
| REAM diffusion, 4 sub-steps | 2.9e-07 | 3.8e-07 |
| mixing-ratio diffusion, 1 sub-step | 9.4e-04 | 7.7e-08 |
| mixing-ratio diffusion, 2 sub-steps | 2.0e-07 | 5.0e-08 |
| mixing-ratio diffusion, 4 sub-steps | 1.8e-03 | 6.6e-08 |
| mixing-ratio diffusion, u = 2 m/s | 1.2e-04 | 9.1e-08 |
| mixing-ratio diffusion, float64 sweeps, 1 sub-step | 1.2e-03 | 1.6e-13 |
| mixing-ratio diffusion, float64 sweeps, 4 sub-steps | 8.1e-04 | 7.0e-11 |

The plume's peak is the same to five digits and nothing goes negative. What
the rule costs, on one line of cells (shapes moved 150 cells at Courant 0.375;
peak kept / mean absolute error × 1e-3):

| rule | narrow bell (sd 2 cells) | wide bell (sd 6) | triangle | square | standing-hump lines that never settle |
|---|---|---|---|---|---|
| Walcek's flag | 0.927 / 2.41 | 1.000 / 1.75 | 0.947 / 1.47 | 1.000 / 3.92 | 61 of 1204 |
| no near-extremum rule | 0.647 / 10.5 | 0.967 / 1.80 | 0.811 / 3.89 | 1.000 / 18.1 | 0 of 1204 |
| gradual, width 0.25 | 0.972 / 2.93 | 1.000 / 1.86 | 0.955 / 2.24 | 1.000 / 7.48 | 0 of 1505 |
| gradual, width 0.4 | 0.984 / 6.37 | 1.000 / 2.49 | 0.957 / 3.35 | 1.000 / 4.89 | 0 of 1505 |
| gradual, width 0.1 | 0.931 / 2.21 | 1.000 / 1.57 | 0.951 / 2.41 | 1.000 / 14.9 | 65 of 1505 |

So 0.25 (`mint.GRADUAL_WIDTH`) is the smallest width that never cycled in
these tests and the closest to Walcek's accuracy; narrower ramps cycle again
and a ramp on one side of the tie only does not help. At Courant 0.1 its
errors are 1.2 to 2.6 times Walcek's. `tests/test_gradual_extrema.py` holds
the assertions; `pytest tests --extremum-width 0.25` runs the whole suite
with the rule as the default: 1322 tests pass, and the 91 that fail are the
89 that pin REAM's own numbers (`test_walcek_reference`,
`test_advect3d_oracle`) and the two that assert the discontinuity is there
(`jit` and eager now agree to 7e-16 on the cone over a flat background, and
the plume fixture shows no jitter to remove).

**On real meteorology** (China 36 km grid, 169×113×35, 300 s steps, 2 or 3
vertical sweeps per step, the default diffusion; both rules run side by side
on the same WRF fields; CO with a GEOS-Chem inflow, an inventory with an
hour-of-day shape and fires):

- *One WRF record repeated for 30 days with constant emissions*, the real-met
  form of the plume test. Surface CO over the last 60 steps, 17,985 cells:

  | record | cells uneven above 1e-5 | above 1e-4 | largest swing of a cell over 60 steps | per-step change / peak |
  |---|---|---|---|---|
  | 2018-03-14 06 UTC, Walcek's flag | 2121 | 283 | 2.6% | 1.3e-4 |
  | the same, `extremum_width=0.25` | 78 | 0 | 0.76% | 3.3e-5 |
  | 2018-03-14 18 UTC, Walcek's flag | 2384 | 447 | 21% | 5.5e-4 |
  | the same, `extremum_width=0.25` | 291 | 28 | 3.1% | 9.4e-5 |

  ("uneven" is `|q[t+1] - 2q[t] + q[t-1]| / q[t]`.) So with real winds the
  flag leaves an eighth of the surface cells moving for good, and the gradual
  rule removes most of that but **not all of it**: a few hundred cells still
  move, by up to a few percent. It is not a matter of the width, and it is
  not only the switch. The 18 UTC case with other rules in place of the flag:

  | rule | cells uneven above 1e-5 | above 1e-4 | largest swing | steady surface CO against Walcek's, rms (cells above 10 ppb) | highest value against Walcek's |
  |---|---|---|---|---|---|
  | Walcek's flag | 2384 | 447 | 21% | - | - |
  | gradual, width 0.25 | 291 | 28 | 3.1% | 1.2% | 0.9999 |
  | gradual, width 0.4 | 216 | 25 | 2.0% | 1.4% | 0.994 |
  | gradual, width 1.0 | 321 | 36 | 5.8% | 2.6% | 0.982 |
  | the larger coefficients in every cell (weight 0.5, no switching) | 798 | 79 | 3.0% | 4.4% | 0.966 |
  | no near-extremum rule (coefficient 1.0; not an option of this package, a test control) | 1 | 1 | 0.94% | 5.8% | 0.909 |

  So in three dimensions with real winds the larger coefficient itself keeps
  cells moving, switched or not, which one line of cells does not show; only
  dropping the rule altogether brings the field to rest, at the price of a
  more diffuse answer (the highest value 9% lower here). The gradual rule at
  0.25 is the variant that stays closest to Walcek's field while removing
  most of the movement.
- *69 days of the real, changing fields* (2018-02-20 to 04-29). Neither rule
  floors a single negative, a uniform tracer is kept alike (largest deviation
  at a day's end 1.8e-4 with either), and the two runs do not drift apart:
  daily-mean surface CO differs by 0.3% rms in the first week and in the last
  (99th percentile of all cell-days 1.1%, the 69-day mean 0.1% rms), the mean
  at 536 observed cells by +0.07% and the domain burden by +0.04%. For a
  tracer on an empty background the daily means differ more, 1.3% rms where
  the value is above 10 ppb. With changing fields the step-to-step unevenness
  is mostly the fields changing: the gradual rule lowers it on every one of
  the 69 days, but by 1-3%.

## 4. Mass conservation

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
| before the fixes in [Deviations](deviations.md#deviations-from-ream) 2 and 5 | about -2e-9 (advection) and +4e-9 to +5e-9 (diffusion) **per step** | unchanged |

Ranges are over the four tracers. The table was measured with REAM's form of
the Kz diffusion, the default at the time; the 576-step row for both forms,
measured again after the mixing-ratio form became the default, is under
[Deviations](deviations.md#deviations-from-ream), item 8.

So the fast default now conserves mass to float64 round-off, as all-float64
does. Before the fixes, it drifted by about 1e-9 of the domain mass per step,
about 1e-4 per model year. The unit tests pin this down:
`tests/test_float32_conservation.py` requires closed-domain advection with the
default split to conserve to 1e-13, and the float32 diffusion, in both of its
forms, to conserve the kept layers to 1e-13 whether or not the held top layer
holds tracer, over one call and over 600.

**The winds' own mass consistency matters far more than precision.** The
`ground_trap.png` result under
[Mass-consistent winds](method.md#mass-consistent-winds) shows the scale: 99.4% of a
sinking tracer lost in 10 days with a biased `w`, and none with
`adjust_winds`.

`benchmarks/mass_conservation.py` runs these problems for a full model year of
5-minute steps (105,120 steps) in both precision configurations (float64
state with float32 or float64 operators; a float32 state is no longer
accepted). It also runs an open-domain budget-closure test
with lateral inflow and a point source. Those year-long results are not in
this documentation yet. If the 2-day drift above continued linearly,
it would stay below 1e-12 per year; that is an estimate, not a measurement.

```bash
python benchmarks/mass_conservation.py --days 365   # ~2 h on one RTX 4070 Ti
python benchmarks/ground_trap.py                    # ~2 min
```
