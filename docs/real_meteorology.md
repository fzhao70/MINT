# Real meteorology

[Back to the README](../README.md)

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
lost 2% of it. The diffusion-on column was measured with REAM's form of the
Kz diffusion (now `diffuse_absolute_molec=True`), before the mixing-ratio form
became the default, and has not been rerun; a one-day run with both forms is
under [Deviations](deviations.md#deviations-from-ream), item 8. With REAM's form the
spread and the -0.2% come from the diffusion itself, which mixes number
concentration rather than mixing ratio
([Known limitations](deviations.md#known-limitations)). It lowers the tracer near the
ground and raises it aloft (bottom figure). The operator conserves each
column's mass, so the -0.2% has to leave through the held top and lateral
cells, which are reset to 1 every step. CO
stays below its emitted total from the first step (outflow through the
boundaries), and is still rising slowly after a week.

![Time series](../benchmarks/output/real_met/real_met_timeseries.png)

*Interior CO mass as a fraction of the cumulative emission (top left) and in
molecules (top right); uniform-tracer mass relative to air mass (bottom left)
and its maximum (solid) and minimum (dashed) (bottom right). Orange: Kz
diffusion on. Black: off.*

![Surface CO](../benchmarks/output/real_met/real_met_surface_co.png)

*Surface CO on days 1, 3, 5 and 7 at 00 UTC. Each row has its own colour
scale.*

![Surface NOx](../benchmarks/output/real_met/real_met_surface_nox.png)

*Surface NOx (passive, no chemistry), same layout.*

![CO cross-sections](../benchmarks/output/real_met/real_met_co_xz.png)

*CO averaged over the south-north axis, as west-east cross-sections of the
lowest 25 layers (k = 34 is the surface).*

![Uniform tracer maps](../benchmarks/output/real_met/real_met_uniform_maps.png)

*Uniform tracer, q - 1, on day 7 at the surface and at about 1 km. Each panel
has its own colour scale: about ±0.3 with diffusion on, about ±3e-6 with it
off.*

![Uniform tracer cross-section](../benchmarks/output/real_met/real_met_uniform_xz.png)

*Uniform tracer, q - 1, averaged over the south-north axis, on day 7. The top
six layers are held at the boundary value.*
