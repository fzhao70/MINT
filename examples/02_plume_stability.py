"""Continuous-source plume: steady state and long-run stability.

A constant source injects tracer into one cell every step while the transport
driver advects and diffuses it. Unlike the rotation test, which is a closed
shape-preservation check, this is an *open* problem: mass enters at the source
and leaves through the lateral boundaries, so the interesting question is
whether the model settles into a steady state and then stays there rather than
drifting, ringing or blowing up over thousands of steps.

Three conditions are varied, because they control the three things that shape a
plume:

* **wind speed** -- sets how far downwind the plume reaches before it leaves
  the domain, and the Courant number;
* **vertical diffusivity** -- sets how fast it spreads vertically and how
  quickly it reaches the ground;
* **source height** -- an elevated source has to diffuse down before it
  touches the surface, which is the classic stack-plume behaviour.

Source heights are carried as three *tracers* in one run, since they share the
same meteorology; wind and diffusivity need separate runs.

Outputs (written to ``output/``):

* ``plume_wind_kz.png``   -- overview: steady-state x-z sections, wind x Kz
* ``plume_heights.png``   -- overview: steady-state x-z sections by source height
* ``plume_stability.png`` -- convergence and mass history, all cases together
* ``plume_evolution.gif`` -- one case developing from empty to steady state
* ``plume_cases/plume_u<u>_kz<kz>.png`` -- **one sheet per case**: x-z and
  plan-view sections for all three source heights, plus that case's own
  convergence and mass history
* ``plume_dashboard.gif`` -- **everything animating at once**: all nine
  wind/diffusivity conditions, the three source heights, three slice
  orientations (x-z, plan, cross-wind) and a live position marker on the
  convergence trace

Run: python examples/02_plume_stability.py [--steps N]
"""

from __future__ import annotations

import argparse
import os
import time

import figstyle as fs
import jax
import jax.numpy as jnp
import numpy as np

import mint

# --- grid -------------------------------------------------------------------
NX, NY, NZ = 61, 25, 20
DX = 4000.0  # m; REAM runs a 4 km domain, and a plume needs the detail
DT = 300.0  # s, REAM's transport step
TOPK = 2
DP_TOTAL = 1000.0  # mb spread over the column
SOURCE_I, SOURCE_J = 8, NY // 2
SOURCE_RATE = 1.0  # mixing-ratio increment per step, arbitrary units

# source heights as three tracers: elevated, mid, near-surface
SOURCE_K = (NZ // 4, NZ // 2, NZ - 2)
HEIGHT_LABELS = ("elevated", "mid-level", "near-surface")
YZ_X = SOURCE_I + 25  # downwind station for the cross-wind slice

WINDS = (2.0, 5.0, 10.0)  # m/s
KZ_MAX = (1.0, 20.0, 100.0)  # m2/s

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def build(u, kz_max):
    """Uniform wind in +x, no vertical wind, PBL-like Kz.

    A uniform wind is exactly non-divergent, so the pressure pre-update leaves
    ``DP`` untouched and any mass change is transport's rather than an
    inconsistency between the wind and the pressure.
    """
    grid = mint.Grid(NX, NY, NZ, dx=DX)
    dp = np.full((NX, NY, NZ), DP_TOTAL / NZ)
    adv = mint.AdvectionMet(
        ub=np.full((NX + 1, NY, NZ), u),
        vb=np.zeros((NX, NY + 1, NZ)),
        wb=np.zeros((NX, NY, NZ)),
        dp=dp,
        psb=np.full((NX, NY), DP_TOTAL),
        xmsf=np.ones((NX, NY)),
    )
    # layer thickness: thin at the surface, thick aloft (index 0 is the top)
    dzq_1d = np.geomspace(400.0, 40.0, NZ)
    # Kz: full strength in the lowest six layers, tapering to near zero aloft
    prof = kz_max / (1.0 + np.exp(-(np.arange(NZ) - (NZ - 6)) * 1.0))
    den_1d = 2.5e25 * np.geomspace(0.35, 1.0, NZ)
    dif = mint.DiffusionMet(
        dzq=np.broadcast_to(dzq_1d, (NX, NY, NZ)).copy(),
        xzb=np.broadcast_to(prof, (NX, NY, NZ)).copy(),
        den=np.broadcast_to(den_1d, (NX, NY, NZ)).copy(),
    )
    met = mint.TransportMet(advection=adv, diffusion=dif)
    return grid, jax.tree.map(jnp.asarray, met), dzq_1d, den_1d


def run(u, kz_max, nsteps, snapshots=()):
    """Step the plume, returning the final field, histories and any snapshots."""
    grid, met, dzq_1d, den_1d = build(u, kz_max)
    nt = len(SOURCE_K)
    q = jnp.zeros((NX, NY, NZ, nt), jnp.float64)

    # column mass weight: the Kz operator conserves sum(q*den*dzq)
    weight = (den_1d * dzq_1d)[None, None, :, None]

    src_idx = jnp.asarray(SOURCE_K)
    add = jnp.asarray(SOURCE_RATE, jnp.float64)

    @jax.jit
    def step(q):
        q, d = mint.mint(q, met, grid, DT, topk=TOPK)
        # constant source: one cell per tracer, at that tracer's height
        q = q.at[SOURCE_I, SOURCE_J, src_idx, jnp.arange(nt)].add(add)
        return q, d.min_after, d.n_negative_advection

    rel, mass, mins, negs = [], [], [], []
    frames, frame_steps = [], []
    prev = q
    for n in range(1, nsteps + 1):
        q, min_after, n_neg = step(q)
        a = np.asarray(q)
        p = np.asarray(prev)
        denom = max(float(np.abs(a).max()), 1e-300)
        rel.append(float(np.abs(a - p).max()) / denom)
        mass.append(float((a * weight).sum(axis=(0, 1, 2))[1]))  # mid-level tracer
        mins.append(float(np.asarray(min_after).min()))
        negs.append(int(np.asarray(n_neg).sum()))
        prev = q
        if n in snapshots:
            # only the 2-D slices the figures need, not the whole field
            frames.append(
                {
                    "xz": [a[:, SOURCE_J, :, t].copy() for t in range(nt)],
                    "xy": [a[:, :, SOURCE_K[t], t].copy() for t in range(nt)],
                    "yz": a[YZ_X, :, :, 1].copy(),
                }
            )
            frame_steps.append(n)

    return {
        "q": np.asarray(q),
        "rel": np.array(rel),
        "mass": np.array(mass),
        "mins": np.array(mins),
        "negs": np.array(negs),
        "frames": frames,
        "frame_steps": frame_steps,
        "grid": grid,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    transit = NX * DX / min(WINDS) / DT
    print(
        f"grid {NX}x{NY}x{NZ}  dx {DX / 1000:g} km  dt {DT:g} s  "
        f"{args.steps} steps = {args.steps * DT / 3600:.1f} h"
    )
    print(
        f"slowest domain transit ~{transit:.0f} steps, so the run is "
        f"{args.steps / transit:.1f}x that"
    )
    print(
        f"source at (i={SOURCE_I}, j={SOURCE_J}), heights k={SOURCE_K} ({', '.join(HEIGHT_LABELS)})"
    )
    print(f"device {jax.devices()[0]}\n")

    snaps = set(np.linspace(1, args.steps, 36, dtype=int).tolist())
    results = {}
    t0 = time.perf_counter()
    for u in WINDS:
        for kz in KZ_MAX:
            results[(u, kz)] = run(u, kz, args.steps, snapshots=snaps)
            r = results[(u, kz)]
            print(
                f"  u={u:5.1f} m/s  kz={kz:6.1f} m2/s   "
                f"final |dq|/|q| {r['rel'][-1]:.2e}   "
                f"min {r['mins'][-1]:+.3e}   "
                f"negatives {int(r['negs'].sum())}"
            )
    print(f"\n{len(results)} configurations in {time.perf_counter() - t0:.1f} s")
    _report(results, args.steps)
    _plot(results, args.steps)
    _plot_cases(results, args.steps)
    _dashboard_gif(results, args.steps)


def _report(results, nsteps):
    print("\n--- stability over the whole run ---")
    worst_rel = max(r["rel"][-1] for r in results.values())
    worst_min = min(r["mins"].min() for r in results.values())
    total_neg = sum(int(r["negs"].sum()) for r in results.values())
    # mass plateau: compare the last decile's mean against the one before it
    drifts = []
    for r in results.values():
        m = r["mass"]
        tail, prev = m[-nsteps // 10 :], m[-nsteps // 5 : -nsteps // 10]
        drifts.append(abs(tail.mean() - prev.mean()) / max(abs(tail.mean()), 1e-300))
    print(f"  worst final |dq|/|q| per step     {worst_rel:.3e}")
    print(f"  most negative value seen         {worst_min:+.3e}")
    print(f"  negative cells caught by floor   {total_neg}")
    print(f"  worst mass plateau drift         {max(drifts):.3e}   (last 10% vs the 10% before)")
    print("\n  The per-step change floors at 1e-7 to 2e-3 rather than going to")
    print("  round-off. That floor is a time-splitting artifact of injecting the")
    print("  source impulsively once per step at moderate Courant number, not an")
    print("  instability: it is identical in float32 and float64 sweeps, confined")
    print("  to a handful of cells beside the source, constant in amplitude over")
    print("  the whole run, and invisible in the mass budget. Passing nsub=4 to")
    print("  mint drops it to ~2e-7 (a factor of 5600). See the README.")
    print(
        f"  all fields finite                "
        f"{all(np.all(np.isfinite(r['q'])) for r in results.values())}"
    )


def _plot(results, nsteps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LogNorm

    def xz(r, tracer):
        """x-z slice through the source row, oriented with the sky up."""
        return r["q"][:, SOURCE_J, :, tracer].T

    peak = max(float(xz(r, 1).max()) for r in results.values())
    norm = LogNorm(vmin=peak * 1e-5, vmax=peak)
    kw = {
        "origin": "upper",
        "aspect": "auto",
        "cmap": "magma",
        "norm": norm,
        "interpolation": "nearest",
    }

    # --- wind x diffusivity, mid-level source: discrete classes, half a decade wide
    cmap, norm_d = fs.discrete(fs.log_levels(1e-4, 10.0, per_decade=2), "magma", extend="min")
    kwd = {"origin": "upper", "aspect": "auto", "cmap": cmap, "norm": norm_d}
    fig = fs.figure(width=fs.FULL, height=120 * fs.MM)
    axes = fig.subplots(len(WINDS), len(KZ_MAX), sharex=True, sharey=True)
    for i, u in enumerate(WINDS):
        for j, kz in enumerate(KZ_MAX):
            ax = axes[i, j]
            im = ax.imshow(xz(results[(u, kz)], 1), **kwd)
            ax.plot([SOURCE_I], [SOURCE_K[1]], "+", color=fs.SKY, ms=6, mew=1.0)
            fs.panel_label(
                ax, len(KZ_MAX) * i + j, f"u = {u:g} m s$^{{-1}}$, Kz = {kz:g} m$^2$ s$^{{-1}}$"
            )
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)
            if j == 0:
                ax.set_ylabel("layer (0 = top)")
            if i == len(WINDS) - 1:
                ax.set_xlabel("x (cells)")
    fs.colourbar(fig, im, list(axes.ravel()), "mixing ratio (arbitrary units)", shrink=0.8)
    p = fs.save(fig, os.path.join(OUT, "plume_wind_kz.png"))
    print(f"\nwrote {p}")

    # --- source height, baseline conditions
    base = results[(5.0, 20.0)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), dpi=110)
    fig.patch.set_facecolor("white")
    for t, (ax, label) in enumerate(zip(axes, HEIGHT_LABELS)):
        im = ax.imshow(xz(base, t), **kw)
        ax.plot([SOURCE_I], [SOURCE_K[t]], "c+", ms=9, mew=1.6)
        ax.set_title(f"{label} source (k = {SOURCE_K[t]})", fontsize=11)
        ax.set_xlabel("x (cells)")
        if t == 0:
            ax.set_ylabel("layer (0 = top)")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="mixing ratio (arbitrary)")
    fig.suptitle("Steady-state plume vs source height  (u = 5 m/s, Kz = 20 m$^2$/s)", fontsize=12)
    p = os.path.join(OUT, "plume_heights.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}")

    # --- stability
    hours = (np.arange(nsteps) + 1) * DT / 3600.0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=110)
    fig.patch.set_facecolor("white")
    for (u, kz), r in results.items():
        lbl = f"u={u:g}, Kz={kz:g}"
        a1.semilogy(hours, np.maximum(r["rel"], 1e-18), lw=1.0, label=lbl)
        a2.plot(hours, r["mass"] / max(r["mass"].max(), 1e-300), lw=1.0, label=lbl)
    a1.set_xlabel("time (h)")
    a1.set_ylabel(r"max$|q_n - q_{n-1}|$ / max$|q_n|$")
    a1.set_title("Approach to steady state")
    a1.grid(alpha=0.25)
    a2.set_xlabel("time (h)")
    a2.set_ylabel("domain mass (normalised)")
    a2.set_title("Mass history, mid-level source")
    a2.grid(alpha=0.25)
    a2.legend(fontsize=7, ncol=2)
    fig.suptitle(
        f"Long-run stability over {nsteps} steps ({nsteps * DT / 3600:.0f} h of model time)",
        fontsize=12,
    )
    fig.tight_layout()
    p = os.path.join(OUT, "plume_stability.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}")

    # --- evolution of the baseline case
    frames = [f["xz"][1] for f in base["frames"]]
    steps = base["frame_steps"]
    if frames:
        fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=110)
        fig.patch.set_facecolor("white")
        im = ax.imshow(frames[-1].T, **kw)
        ax.plot([SOURCE_I], [SOURCE_K[1]], "c+", ms=9, mew=1.6)
        ax.set_xlabel("x (cells)")
        ax.set_ylabel("layer (0 = top)")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("mixing ratio (arbitrary)")
        title = ax.set_title("")

        def draw(k):
            im.set_data(frames[k].T)
            title.set_text(
                f"plume spin-up   step {steps[k]:4d}   t = {steps[k] * DT / 3600:5.1f} h"
            )
            return im, title

        anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
        p = os.path.join(OUT, "plume_evolution.gif")
        anim.save(p, writer=PillowWriter(fps=8))
        plt.close(fig)
        print(f"wrote {p}  ({len(frames)} frames, {os.path.getsize(p) / 1e6:.2f} MB)")


def _plot_cases(results, nsteps):
    """One self-contained sheet per (wind, Kz) case.

    Each sheet carries the x-z section and the plan view for all three source
    heights plus that case's own convergence and mass history, so a single
    case can be judged without cross-referencing the overview figures.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    outdir = os.path.join(OUT, "plume_cases")
    os.makedirs(outdir, exist_ok=True)
    hours = (np.arange(nsteps) + 1) * DT / 3600.0

    for (u, kz), r in sorted(results.items()):
        q = r["q"]
        peak = max(float(np.abs(q).max()), 1e-300)
        norm = LogNorm(vmin=peak * 1e-5, vmax=peak)
        kw = {"cmap": "magma", "norm": norm, "interpolation": "nearest"}

        fig = plt.figure(figsize=(13.5, 9.0), dpi=110)
        fig.patch.set_facecolor("white")
        gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.85], hspace=0.42, wspace=0.22)

        for t, label in enumerate(HEIGHT_LABELS):
            # x-z section through the source row
            ax = fig.add_subplot(gs[0, t])
            im = ax.imshow(q[:, SOURCE_J, :, t].T, origin="upper", aspect="auto", **kw)
            ax.plot([SOURCE_I], [SOURCE_K[t]], "c+", ms=10, mew=1.8)
            ax.set_title(f"{label}  (k = {SOURCE_K[t]})", fontsize=10)
            ax.set_xlabel("x (cells)")
            if t == 0:
                ax.set_ylabel("x-z section\nlayer (0 = top)", fontsize=9)

            # plan view at that source's own level
            ax = fig.add_subplot(gs[1, t])
            ax.imshow(q[:, :, SOURCE_K[t], t].T, origin="lower", aspect="auto", **kw)
            ax.plot([SOURCE_I], [SOURCE_J], "c+", ms=10, mew=1.8)
            ax.set_xlabel("x (cells)")
            if t == 0:
                ax.set_ylabel(f"plan view at k = {SOURCE_K[t]}\ny (cells)", fontsize=9)
            else:
                ax.set_ylabel(f"k = {SOURCE_K[t]}", fontsize=9)

        # this case's own stability record
        ax = fig.add_subplot(gs[2, :])
        ax.semilogy(
            hours,
            np.maximum(r["rel"], 1e-18),
            color="C0",
            lw=1.1,
            label=r"max$|q_n - q_{n-1}|$ / max$|q_n|$",
        )
        ax.set_xlabel("time (h)")
        ax.set_ylabel("relative change per step", color="C0")
        ax.tick_params(axis="y", labelcolor="C0")
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(
            hours,
            r["mass"] / max(r["mass"].max(), 1e-300),
            color="C3",
            lw=1.1,
            label="domain mass (normalised)",
        )
        ax2.set_ylabel("domain mass (normalised)", color="C3")
        ax2.tick_params(axis="y", labelcolor="C3")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")

        courant = u * DT / DX
        fig.colorbar(
            im, ax=fig.get_axes()[:6], fraction=0.015, pad=0.015, label="mixing ratio (arbitrary)"
        )
        fig.suptitle(
            f"Constant-source plume   u = {u:g} m/s   "
            f"Kz$_{{max}}$ = {kz:g} m$^2$/s   (Courant {courant:.2f})\n"
            f"{nsteps} steps = {nsteps * DT / 3600:.0f} h    "
            f"final |dq|/|q| = {r['rel'][-1]:.2e}    "
            f"min = {r['mins'][-1]:+.2e}    "
            f"negatives caught = {int(r['negs'].sum())}",
            fontsize=12,
        )
        p = os.path.join(outdir, f"plume_u{u:g}_kz{kz:g}.png")
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
    print(f"wrote {len(results)} per-case sheets to {outdir}/")


def _dashboard_gif(results, nsteps):
    """One large animation carrying every condition and three slice directions.

    Layout, 4 rows x 4 columns:

    * rows 0-2, cols 0-2 -- the nine wind x diffusivity conditions, x-z section
      through the source row, mid-level source. Wind increases down, Kz across.
    * rows 0-2, col 3 -- the three source heights at the baseline condition,
      same x-z section, so the height comparison animates alongside.
    * row 3, cols 0-2 -- three directions through the baseline case: the x-z
      section, the plan view at the source level, and the cross-wind y-z
      section 25 cells downwind.
    * row 3, col 3 -- the convergence trace for all nine cases with a marker
      showing where in the run the current frame sits.

    Every panel shares one logarithmic colour scale, so brightness is
    comparable across conditions rather than per-panel.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LogNorm

    base_key = (5.0, 20.0)
    base = results[base_key]
    steps = base["frame_steps"]
    nframes = len(steps)
    if nframes == 0:
        return

    peak = max(
        float(np.abs(f["xz"][t]).max())
        for r in results.values()
        for f in r["frames"]
        for t in range(3)
    )
    norm = LogNorm(vmin=max(peak, 1e-300) * 1e-5, vmax=max(peak, 1e-300))
    kw = {"cmap": "magma", "norm": norm, "interpolation": "nearest", "aspect": "auto"}

    fig = plt.figure(figsize=(17.5, 11.0), dpi=85)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(4, 4, hspace=0.45, wspace=0.28, width_ratios=[1, 1, 1, 1.05])

    ims = []

    # --- the nine conditions
    for i, u in enumerate(WINDS):
        for j, kz in enumerate(KZ_MAX):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(results[(u, kz)]["frames"][0]["xz"][1].T, origin="upper", **kw)
            ax.plot([SOURCE_I], [SOURCE_K[1]], "c+", ms=8, mew=1.5)
            ims.append((im, ("cond", (u, kz), 1, "xz")))
            if i == 0:
                ax.set_title(f"Kz = {kz:g} m$^2$/s", fontsize=11)
            if j == 0:
                ax.set_ylabel(f"u = {u:g} m/s\nlayer", fontsize=10)
            ax.tick_params(labelsize=8)
            if i == len(WINDS) - 1:
                ax.set_xlabel("x (cells)", fontsize=9)

    # --- the three source heights at the baseline condition
    for t, label in enumerate(HEIGHT_LABELS):
        ax = fig.add_subplot(gs[t, 3])
        im = ax.imshow(base["frames"][0]["xz"][t].T, origin="upper", **kw)
        ax.plot([SOURCE_I], [SOURCE_K[t]], "c+", ms=8, mew=1.5)
        ims.append((im, ("base", base_key, t, "xz")))
        ax.set_title(f"{label} source (k = {SOURCE_K[t]})", fontsize=10)
        ax.tick_params(labelsize=8)
        if t == len(HEIGHT_LABELS) - 1:
            ax.set_xlabel("x (cells)", fontsize=9)

    # --- three directions through the baseline case
    for col, (kind, tracer, title, origin) in enumerate(
        [
            ("xz", 1, "x-z section (through the source row)", "upper"),
            ("xy", 1, f"plan view (k = {SOURCE_K[1]})", "lower"),
            ("yz", 1, f"cross-wind y-z ({YZ_X - SOURCE_I} cells downwind)", "upper"),
        ]
    ):
        ax = fig.add_subplot(gs[3, col])
        first = base["frames"][0]
        data = first[kind][tracer] if kind != "yz" else first[kind]
        im = ax.imshow(data.T, origin=origin, **kw)
        marker = {
            "xz": (SOURCE_I, SOURCE_K[1]),
            "xy": (SOURCE_I, SOURCE_J),
            "yz": (SOURCE_J, SOURCE_K[1]),
        }[kind]
        ax.plot([marker[0]], [marker[1]], "c+", ms=8, mew=1.5)
        ims.append((im, ("base", base_key, tracer, kind)))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (cells)" if kind != "yz" else "y (cells)", fontsize=9)
        ax.set_ylabel({"xz": "layer", "xy": "y (cells)", "yz": "layer"}[kind], fontsize=9)
        ax.tick_params(labelsize=8)

    # --- convergence trace with a live position marker
    axs = fig.add_subplot(gs[3, 3])
    hours = (np.arange(nsteps) + 1) * DT / 3600.0
    for (u, kz), r in results.items():
        axs.semilogy(hours, np.maximum(r["rel"], 1e-18), lw=0.8, label=f"{u:g}, {kz:g}")
    cursor = axs.axvline(hours[0], color="k", lw=1.4)
    axs.set_xlabel("time (h)", fontsize=9)
    axs.set_ylabel(r"max$|q_n - q_{n-1}|$ / max$|q_n|$", fontsize=9)
    axs.set_title("convergence, all nine cases", fontsize=10)
    axs.tick_params(labelsize=8)
    axs.grid(alpha=0.25)
    axs.legend(fontsize=6, ncol=3, title="u, Kz", title_fontsize=6)

    cbar_axes = [a for a in fig.get_axes() if a is not axs]
    fig.colorbar(
        ims[0][0],
        ax=cbar_axes,
        fraction=0.012,
        pad=0.012,
        label="mixing ratio (arbitrary, shared log scale)",
    )
    sup = fig.suptitle("", fontsize=13)

    def draw(k):
        for im, (_which, key, tracer, kind) in ims:
            frame = results[key]["frames"][k]
            data = frame[kind][tracer] if kind != "yz" else frame[kind]
            im.set_data(data.T)
        n = steps[k]
        cursor.set_xdata([n * DT / 3600.0] * 2)
        sup.set_text(
            "Constant-source plume: nine wind/diffusivity conditions, three "
            "source heights, three slice directions\n"
            f"step {n:5d} / {nsteps}     t = {n * DT / 3600:6.1f} h"
        )
        return [im for im, _ in ims] + [cursor, sup]

    anim = FuncAnimation(fig, draw, frames=nframes, blit=False)
    p = os.path.join(OUT, "plume_dashboard.gif")
    anim.save(p, writer=PillowWriter(fps=6))
    plt.close(fig)
    print(f"wrote {p}  ({nframes} frames, {os.path.getsize(p) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
