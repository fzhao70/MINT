# Performance and multiple GPUs

[Back to the README](../README.md)

## 5. Runtime scaling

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

![Runtime vs grid size](../benchmarks/output/runtime_vs_grid.png)

![Runtime vs number of tracers](../benchmarks/output/runtime_vs_tracers.png)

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
  [Multiple GPUs](#multiple-gpus).
- Transporting fewer tracers. REAM advects 52 of ~274 species because the rest
  are short-lived, and cutting 500 to 150 is a 3.3x speed-up that no GPU
  tuning provides.

## Multiple GPUs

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
| agreement with a single-device run | to float32 round-off, 3.6e-7 relative. Not bit-identical: separate devices compile the float32 sweeps with slightly different rounding, the same kind of difference as CPU against GPU ([Reproducibility](method.md#reproducibility-and-a-genuine-discontinuity)) |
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
