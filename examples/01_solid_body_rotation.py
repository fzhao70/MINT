"""Solid-body rotation: the classic advection test, run end to end.

Rotates a smooth cone and a slotted cylinder once around the domain centre and
compares the result against the initial field. After exactly one revolution the
exact answer is the initial condition, so every difference is scheme error --
which makes this the standard way to see numerical diffusion, phase error and
limiter behaviour at a glance. The slotted cylinder is the hard half: a
monotone scheme must not round its corners into ringing or fill its slot with
overshoot.

The wind is ``u = -omega*(y-y0)``, ``v = +omega*(x-x0)``, which is exactly
non-divergent on this grid: ``u`` depends only on the ``y`` index and ``v``
only on ``x``, so both discrete flux differences vanish and REAM's upwind
pressure pre-update leaves ``DP`` untouched. That matters -- it means any mass
change is the scheme's, not an inconsistency between the wind and the pressure.

Prints quantitative error metrics and writes an animation of the surface level.

Run: python examples/01_solid_body_rotation.py
"""

from __future__ import annotations

import os
import time

import figstyle as fs
import jax
import jax.numpy as jnp
import numpy as np

import mint
from mint import AdvectionMet, Grid, advect3d

# --- case setup -------------------------------------------------------------
N = 81  # horizontal cells (square domain)
NZ = 5  # layers; the wind is horizontal so all layers are identical
DX = 36000.0  # m, REAM's china_36km spacing
DT = 300.0  # s, REAM's transport step
NSTEPS = 640  # one full revolution
FRAME_EVERY = 16  # -> 41 frames
DP0 = 20.0  # mb, uniform layer thickness
RADIUS = 22.0  # cells: the circle the shapes travel on
SHAPE_R = 11.0  # cells: radius of each shape

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def rotation_met(n, nz, omega, dx):
    """Face winds for solid-body rotation, exactly non-divergent."""
    c = (n - 1) / 2.0
    j = np.arange(n, dtype=np.float32)
    i = np.arange(n, dtype=np.float32)
    # u on x-faces depends only on the cell's y index; v on y-faces only on x
    u = (-omega * (j - c) * dx).astype(np.float32)
    v = (omega * (i - c) * dx).astype(np.float32)
    return AdvectionMet(
        ub=np.broadcast_to(u[None, :, None], (n + 1, n, nz)).astype(np.float32),
        vb=np.broadcast_to(v[:, None, None], (n, n + 1, nz)).astype(np.float32),
        wb=np.zeros((n, n, nz), np.float32),
        dp=np.full((n, n, nz), DP0, np.float32),
        psb=np.full((n, n), 1000.0, np.float32),
        xmsf=np.ones((n, n), np.float32),
    )


def initial_field(n, nz):
    """A cosine-squared cone and a slotted cylinder, on opposite sides."""
    c = (n - 1) / 2.0
    # axis 0 is the solver's x, axis 1 its y -- q is (nx, ny, nz, nt)
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    q = np.zeros((n, n), np.float64)

    # smooth cone, above centre in y
    r = np.hypot(x - c, y - (c + RADIUS)) / SHAPE_R
    q += np.where(r < 1.0, np.cos(0.5 * np.pi * r) ** 2, 0.0)

    # slotted cylinder, below centre in y: flat-topped disc with a radial notch
    cy = c - RADIUS
    r2 = np.hypot(x - c, y - cy)
    disc = r2 < SHAPE_R
    slot = (np.abs(x - c) < 2.5) & (y < cy + 3.0)
    q += np.where(disc & ~slot, 1.0, 0.0)

    return np.repeat(q[:, :, None, None], nz, axis=2).astype(np.float32)


def _cone_box():
    """Index box around the cone's home position, for measuring its peak."""
    c = (N - 1) / 2.0
    lo_x, hi_x = int(c - SHAPE_R - 3), int(c + SHAPE_R + 4)
    lo_y, hi_y = int(c + RADIUS - SHAPE_R - 3), int(c + RADIUS + SHAPE_R + 4)
    return (slice(lo_x, hi_x), slice(lo_y, hi_y), slice(None), slice(None))


def interior_mass(q, grid):
    """Mass over the block the sweeps conserve (xmsf == 1, uniform dp)."""
    nx, ny, nz = grid.shape
    sl = (slice(1, nx - 1), slice(1, ny - 1), slice(1, nz))
    return float(np.sum(np.asarray(q, np.float64)[sl] * DP0 * mint.grid.p2m(grid.dx)))


def main():
    os.makedirs(OUT, exist_ok=True)
    omega = 2.0 * np.pi / (NSTEPS * DT)
    grid = Grid(N, N, NZ, dx=DX)
    met = jax.tree.map(jnp.asarray, rotation_met(N, NZ, omega, DX))
    q0 = initial_field(N, NZ)
    q = jnp.asarray(q0)

    courant = float(omega * ((N - 1) / 2.0) * DT)
    print(f"grid {N}x{N}x{NZ}  dt {DT:g}s  {NSTEPS} steps = 1 revolution")
    print(f"max Courant number {courant:.3f}  (REAM runs COURAN = 0.5)")
    print(f"device {jax.devices()[0]}\n")

    @jax.jit
    def step(q):
        qn, diag = advect3d(q, met, grid, DT, topk=1)
        return qn, diag.tf, diag.alpha_max, diag.tpsz

    m0 = interior_mass(q0, grid)
    cone_box = _cone_box()
    frames = [np.asarray(q)[:, :, NZ - 1, 0].copy()]
    frame_steps = [0]
    total_tf = 0.0
    worst_alpha = 1.0
    worst_dp = 0.0

    t0 = time.perf_counter()
    for n in range(1, NSTEPS + 1):
        q, tf, alpha_max, tpsz = step(q)
        total_tf += float(np.asarray(tf, np.float64)[:, 0].sum())
        worst_alpha = max(worst_alpha, float(np.asarray(alpha_max).max()))
        worst_dp = max(worst_dp, float(np.abs(np.asarray(tpsz)[1:-1, 1:-1] - DP0).max()))
        if n % FRAME_EVERY == 0:
            frames.append(np.asarray(q)[:, :, NZ - 1, 0].copy())
            frame_steps.append(n)
    jax.block_until_ready(q)
    elapsed = time.perf_counter() - t0

    qf = np.asarray(q, np.float64)
    qi = np.asarray(q0, np.float64)
    m1 = interior_mass(qf, grid)

    # --- correctness metrics ------------------------------------------------
    print(f"ran {NSTEPS} steps in {elapsed:.2f} s ({elapsed / NSTEPS * 1e3:.2f} ms/step)\n")
    print("--- exactness of the setup ---")
    print(f"  max |tpsz - dp|                 {worst_dp:.3e} mb   (wind is non-divergent)")
    print(f"  max alpha seen                  {worst_alpha:.6f}")
    print("    (ALPHA is 0 on rows that were exactly empty and picked up")
    print("     round-off, which is correct -- it deletes the round-off. So the")
    print("     meaningful conservation number is the mass drift below.)")
    print("--- conservation ---")
    print(f"  mass drift vs reported flux     {(m1 - m0 - total_tf) / m0:+.3e} relative")
    print(f"  total boundary flux / mass      {total_tf / m0:+.3e}")
    print("--- one revolution vs the exact answer (the initial field) ---")
    l1 = np.abs(qf - qi).sum() / np.abs(qi).sum()
    l2 = np.sqrt(((qf - qi) ** 2).sum() / (qi**2).sum())
    print(f"  normalised L1 error             {l1:.4f}")
    print(f"  normalised L2 error             {l2:.4f}")
    # The global max is the slotted cylinder's flat plateau, which a monotone
    # scheme preserves exactly, so it says nothing about diffusion. Measure the
    # smooth cone's peak separately -- that is what decays.
    box = cone_box
    print(
        f"  cone peak retained              "
        f"{qf[box].max() / qi[box].max():.4f}   (the smooth shape)"
    )
    print(
        f"  global peak retained            {qf.max() / qi.max():.4f}   "
        f"(the cylinder plateau; monotone schemes hold this exactly)"
    )
    print(f"  overshoot above initial max     {max(0.0, qf.max() - qi.max()):.3e}")
    print(f"  minimum value (must be >= 0)    {qf.min():.3e}")

    _animate(frames, frame_steps, omega)


def _animate(frames, frame_steps, omega):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    c = (N - 1) / 2.0
    fig, ax = plt.subplots(figsize=(5.2, 5.4), dpi=110)
    fig.patch.set_facecolor("white")

    im = ax.imshow(
        frames[0].T, origin="lower", cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest"
    )
    # the circle the shapes should travel on, for reference
    ax.add_patch(plt.Circle((c, c), RADIUS, fill=False, color="white", lw=0.8, ls=":", alpha=0.55))
    ax.plot([c], [c], "+", color="white", ms=6, alpha=0.6)
    ax.set_xlim(-0.5, N - 0.5)
    ax.set_ylim(-0.5, N - 0.5)
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("mixing ratio (v/v, arbitrary scale)")
    title = ax.set_title("")

    def draw(k):
        im.set_data(frames[k].T)
        n = frame_steps[k]
        rev = n / NSTEPS
        title.set_text(
            f"surface level, solid-body rotation\n"
            f"step {n:4d}/{NSTEPS}   t = {n * DT / 3600:5.1f} h   "
            f"{rev:4.2f} revolutions"
        )
        return im, title

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    path = os.path.join(OUT, "rotation_surface.gif")
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)
    size = os.path.getsize(path) / 1e6
    print(f"\nwrote {path}  ({len(frames)} frames, {size:.2f} MB)")

    # static montage: the same run at quarter-revolution intervals
    picks = [0, len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4, len(frames) - 1]
    cmap, norm = fs.discrete(np.linspace(0.0, 1.0, 11), "magma", extend="neither")
    fig2 = fs.figure(width=fs.FULL, height=50 * fs.MM)
    axes = fig2.subplots(1, len(picks), sharey=True)
    for k, (axp, idx) in enumerate(zip(axes, picks)):
        im2 = axp.imshow(frames[idx].T, origin="lower", cmap=cmap, norm=norm)
        axp.add_patch(
            plt.Circle((c, c), RADIUS, fill=False, color="white", lw=0.5, ls=":", alpha=0.6)
        )
        fs.panel_label(axp, k, f"{frame_steps[idx] / NSTEPS:.2f} rev")
        axp.set_xlim(-0.5, N - 0.5)
        axp.set_ylim(-0.5, N - 0.5)
        axp.set_xticks([0, 20, 40, 60, 80])
        axp.set_xlabel("x (cells)")
        axp.spines["top"].set_visible(True)
        axp.spines["right"].set_visible(True)
    axes[0].set_yticks([0, 20, 40, 60, 80])
    axes[0].set_ylabel("y (cells)")
    for axp in axes[1:]:
        axp.tick_params(labelleft=False)
    fs.colourbar(fig2, im2, list(axes), "mixing ratio (arbitrary units)", shrink=0.8, pad=0.015)
    mpath = fs.save(fig2, os.path.join(OUT, "rotation_montage.png"))
    print(f"wrote {mpath}")


if __name__ == "__main__":
    main()
