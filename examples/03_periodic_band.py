"""A latitude band, once around the globe: transport with ``periodic_x=True``.

A regional domain has a boundary on all four sides. A grid that goes all the way around a
latitude band has none in ``x``: its last column lies beside its first, and what leaves through
the east side comes in on the west. ``periodic_x=True`` is that, on ``mint``, ``advect3d``,
``adjust_winds`` and ``pressure_pre_update``. The south, north and top boundaries stay.

The grid here is a **Mercator** band, 60S to 60N. Mercator is the projection that closes on
itself in longitude and has one map factor for both directions, ``xmsf = 1/cos(lat)``, which is
what this package assumes (a Lambert grid is a cone and cannot close). The cells are 1.5 degrees
of longitude wide, 167 km at the equator and 83 km at 60 degrees.

The wind is steady and exactly non-divergent on the grid, built from a stream function:
westerly jets near 45N and 45S that meander (wave 4 in the north, wave 3 in the south) and
easterlies in the tropics. In a steady non-divergent wind a tracer follows the stream lines, so
the tracers released in the jets go around the globe along the meanders and the one on the
equator drifts the other way.

Five tracers are released, one of them exactly on the seam, and a sixth is uniform. The script
prints, for each, how far around it went and what happened to its mass, and writes an animation
with the seam in the middle of the picture.

Run: python examples/03_periodic_band.py          (~1 min on a CPU)
"""

from __future__ import annotations

import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import mint

# --- case setup -------------------------------------------------------------
R_EARTH = 6.371e6  # m
NX = 240  # columns around the globe, 1.5 degrees each
NY = 102  # rows, Mercator: 60.2S to 60.2N, the outer two are the boundary rings
NZ = 4  # layers; the wind is horizontal, so they are all alike
TOPK = 1
DX = 2.0 * np.pi * R_EARTH / NX  # m, grid distance at the equator (the true latitude)
DT = 1200.0  # s
DAYS = 20
NSTEPS = int(DAYS * 86400 / DT)
FRAME_EVERY = 18  # 6 h
DP0 = 50.0  # mb, uniform layer thickness

JET, EASTERLY = 34.0, 7.0  # m/s: zonal wind = JET*sin(2*lat)**2 - EASTERLY
WAVE_V = 10.0  # m/s, meridional wind of the meanders at 45 degrees
WAVES = {"north": (4, 0.0), "south": (3, 1.0)}  # wave number and phase (rad) per hemisphere

# name, longitude and latitude of release (degrees), colour
RELEASES = [
    ("north jet, on the seam", 0.0, 45.0, "#0072B2"),
    ("north jet, 120E", 120.0, 45.0, "#D55E00"),
    ("north jet, 120W", 240.0, 45.0, "#009E73"),
    ("south jet, 90E", 90.0, -45.0, "#CC79A7"),
    ("equator, 180", 180.0, 0.0, "#E69F00"),
]
BLOB_RADIUS = 7.0e5  # m

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def mercator_rows():
    """Latitude (rad) of the cell centres and of the cell corners, south to north."""
    y_centre = (np.arange(NY) - (NY - 1) / 2.0) * DX
    y_corner = (np.arange(NY + 1) - NY / 2.0) * DX

    def lat(y):
        return 2.0 * np.arctan(np.exp(y / R_EARTH)) - np.pi / 2.0

    return lat(y_centre), lat(y_corner)


def stream_function(lat_corner):
    """The stream function at the cell corners, ``(NX+1, NY+1)``, in m2/s.

    Zonal part: ``u = JET*sin(2*lat)**2 - EASTERLY``. Meanders: a wave in longitude under an
    envelope centred on each jet, which is brought to exactly zero before the boundary rows so
    that nothing crosses the south and north boundaries.
    """
    lam = 2.0 * np.pi * np.arange(NX + 1) / NX
    phi = lat_corner
    psi = -R_EARTH * (JET * (phi / 2.0 - np.sin(4.0 * phi) / 8.0) - EASTERLY * phi)
    psi = np.broadcast_to(psi, (NX + 1, NY + 1)).copy()

    a = np.abs(phi)
    envelope = np.exp(-(((a - np.radians(45.0)) / np.radians(15.0)) ** 2))
    fade = np.clip((np.radians(57.0) - a) / np.radians(7.0), 0.0, 1.0)
    envelope = envelope * np.sin(0.5 * np.pi * fade) ** 2
    for name, (k, phase) in WAVES.items():
        side = phi > 0 if name == "north" else phi < 0
        amp = WAVE_V * R_EARTH * np.cos(np.radians(45.0)) / k
        psi += amp * np.cos(k * lam[:, None] + phase) * (envelope * side)[None, :]
    return psi


def band_met(lat_centre, psi):
    """Face winds from the stream function: exactly non-divergent in the form the scheme
    moves mass, ``wind * dp * (grid distance of the cell the air leaves)``.
    """
    xmsf = 1.0 / np.cos(lat_centre)
    dx0 = DX / xmsf  # m, true size of a cell, per row

    u = -(psi[:, 1:] - psi[:, :-1]) / dx0[None, :]  # (NX+1, NY); u[NX] is u[0]
    dpsi = psi[1:, :] - psi[:-1, :]  # (NX, NY+1), at the y-faces
    south = np.concatenate([dx0[:1], dx0])  # the cell south of each y-face
    north = np.concatenate([dx0, dx0[-1:]])  # and north of it
    v = dpsi / np.where(dpsi > 0, south, north)

    def layers(a):
        return np.repeat(a[:, :, None], NZ, axis=2)

    adv = mint.AdvectionMet(
        ub=layers(u),
        vb=layers(v),
        wb=np.zeros((NX, NY, NZ)),
        dp=np.full((NX, NY, NZ), DP0),
        psb=np.full((NX, NY), DP0 * NZ),
        xmsf=np.broadcast_to(xmsf, (NX, NY)).copy(),
    )
    return jax.tree.map(jnp.asarray, adv), dx0


def initial_field(lat_centre):
    """A blob per release, each its own tracer, and a uniform sixth."""
    lam = 2.0 * np.pi * (np.arange(NX) + 0.5) / NX
    q = np.zeros((NX, NY, NZ, len(RELEASES) + 1))
    for n, (_, lon0, lat0, _) in enumerate(RELEASES):
        dlam = (lam - np.radians(lon0) + np.pi) % (2.0 * np.pi) - np.pi
        east = R_EARTH * np.cos(np.radians(lat0)) * dlam[:, None]
        north = R_EARTH * (lat_centre - np.radians(lat0))[None, :]
        q[:, :, TOPK:, n] = np.exp(-(east**2 + north**2) / BLOB_RADIUS**2)[:, :, None]
    q[..., -1] = 1.0
    return q


def moved(adv, k):
    """The same band with every column moved ``k`` places around the ring."""
    ub = jnp.roll(adv.ub[:NX], k, axis=0)
    rolled = {n: jnp.roll(getattr(adv, n), k, axis=0) for n in ("vb", "wb", "dp", "psb", "xmsf")}
    return mint.AdvectionMet(ub=jnp.concatenate([ub, ub[:1]], axis=0), **rolled)


def main():
    os.makedirs(OUT, exist_ok=True)
    lat_centre, lat_corner = mercator_rows()
    grid = mint.Grid(NX, NY, NZ, dx=DX)
    psi = stream_function(lat_corner)
    raw, dx0 = band_met(lat_centre, psi)

    # Winds always go through adjust_winds. These are consistent already, so it has nothing
    # to do, and saying so is the check that the ring is closed.
    adv = mint.adjust_winds(raw, grid, periodic_x=True)
    shape = grid.shape
    met = mint.TransportMet(
        advection=adv,
        diffusion=mint.DiffusionMet(
            dzq=jnp.full(shape, 500.0), xzb=jnp.zeros(shape), den=jnp.full(shape, 2.5e25)
        ),
    )
    boundary = mint.constant_boundary(grid, len(RELEASES) + 1, 0.0, topk=TOPK, periodic_x=True)
    boundary = boundary._replace(top=None)  # keep the top layer as it starts

    u, v = np.asarray(adv.ub), np.asarray(adv.vb)
    courant = (
        max(
            float(np.abs(u[:NX] / dx0[None, :, None]).max()),
            float(np.abs(v[:, 1:-1] / np.minimum(dx0[1:], dx0[:-1])[None, :, None]).max()),
        )
        * DT
    )
    print(f"Mercator band {np.degrees(lat_corner[1]):.1f} .. {np.degrees(lat_corner[-2]):.1f} deg")
    print(f"grid {NX}x{NY}x{NZ}, {360 / NX:g} deg of longitude per column")
    print(f"cell size {DX / 1e3:.0f} km at the equator, {dx0.min() / 1e3:.0f} km at the edge")
    print(f"dt {DT:g} s, {NSTEPS} steps = {DAYS} days, max Courant number {courant:.2f}")
    print(f"zonal wind {u.min():+.1f} .. {u.max():+.1f} m/s, meridional up to {abs(v).max():.1f}")
    print(f"device {jax.devices()[0]}\n")
    print("--- adjust_winds(periodic_x=True) on a wind that is already consistent ---")
    print(
        f"  largest change of u, v          {abs(u - np.asarray(raw.ub)).max():.1e}, "
        f"{abs(v - np.asarray(raw.vb)).max():.1e} m/s"
    )
    print(f"  largest vertical wind           {float(jnp.abs(adv.wb).max()):.1e} 1/s")

    @jax.jit
    def step(q, met):
        return mint.mint(
            q, met, grid, DT, topk=TOPK, periodic_x=True, idifu=False, boundary=boundary
        )[0]

    q0 = initial_field(lat_centre)
    q = jnp.asarray(q0)

    # One step with the seam somewhere else: the same band, 80 columns along.
    k = NX // 3
    one = step(q, met)
    other = step(jnp.roll(q, k, axis=0), met._replace(advection=moved(adv, k)))
    seam = float(jnp.abs(jnp.roll(one, k, axis=0) - other).max())
    print("--- the seam is nowhere ---")
    print(f"  one step, seam moved {k} columns  max difference {seam:.1e}  (peak is 1)")

    area = (dx0**2)[None, :, None, None]  # m2 per cell
    inner = (slice(None), slice(1, NY - 1), slice(TOPK, NZ))

    def mass(q):
        return np.sum((np.asarray(q, np.float64) * area)[inner], axis=(0, 1, 2))

    lam_cell = 2.0 * np.pi * (np.arange(NX) + 0.5) / NX

    def longitude(q):
        """Mass-weighted mean longitude of each blob, as an angle on the circle."""
        w = np.sum((np.asarray(q, np.float64) * area)[inner], axis=(1, 2))[:, :-1]
        return np.angle(np.sum(w * np.exp(1j * lam_cell)[:, None], axis=0))

    m0 = mass(q0)
    lon_prev = longitude(q0)
    travelled = np.zeros(len(RELEASES))
    frames, frame_steps = [np.asarray(q)[:, :, NZ - 1, :-1].copy()], [0]
    hov = [np.asarray(q)[:, NY // 2 :, NZ - 1, 0].max(axis=1)]

    t0 = time.perf_counter()
    for n in range(1, NSTEPS + 1):
        q = step(q, met)
        if n % 6 == 0:  # every 2 h: a blob moves far less than half the ring in that time
            lon = longitude(q)
            travelled += (lon - lon_prev + np.pi) % (2.0 * np.pi) - np.pi
            lon_prev = lon
        if n % FRAME_EVERY == 0:
            frames.append(np.asarray(q)[:, :, NZ - 1, :-1].copy())
            frame_steps.append(n)
            hov.append(np.asarray(q)[:, NY // 2 :, NZ - 1, 0].max(axis=1))
    jax.block_until_ready(q)
    elapsed = time.perf_counter() - t0
    print(f"\nran {NSTEPS} steps in {elapsed:.1f} s ({elapsed / NSTEPS * 1e3:.1f} ms/step)\n")

    qf = np.asarray(q, np.float64)
    m1 = mass(qf)
    print(f"--- after {DAYS} days ---")
    print(f"  {'tracer':26s}{'times around':>14s}{'mass change':>14s}{'peak':>8s}")
    for n, (name, *_rest) in enumerate(RELEASES):
        turns = travelled[n] / (2.0 * np.pi)
        print(f"  {name:26s}{turns:+14.2f}{m1[n] / m0[n] - 1:+14.1e}{qf[inner][..., n].max():8.3f}")
    dev = np.abs(qf[inner][..., -1] - 1.0).max()
    print(f"  {'uniform':26s}{'':14s}{m1[-1] / m0[-1] - 1:+14.1e}   max |q - 1| = {dev:.1e}")
    print("  (positive = eastward. Nothing crosses the south and north boundaries in this wind,")
    print("   so the mass change is the scheme's own: the ring correction holds it.)")

    _plot(frames, frame_steps, np.array(hov), psi, lat_centre)


def _composite(frame):
    """One RGB picture of the five tracers on white, each in its own colour."""
    import matplotlib.colors as mcolors

    img = np.ones((*frame.shape[:2], 3))
    for n, (*_rest, colour) in enumerate(RELEASES):
        strength = np.clip(frame[..., n], 0.0, 1.0) ** 0.5
        img -= strength[..., None] * (1.0 - np.array(mcolors.to_rgb(colour)))
    return np.clip(img, 0.0, 1.0)


def _plot(frames, frame_steps, hov, psi, lat_centre):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Patch

    half = NX // 2  # show longitude -180..180, so that the seam (0 degrees) is in the middle

    def centred(a):
        return np.roll(a, half, axis=0)

    def row_of(lat_deg):
        y = R_EARTH * np.log(np.tan(np.pi / 4.0 + np.radians(lat_deg) / 2.0))
        return y / DX + (NY - 1) / 2.0

    lon_ticks = np.arange(-180, 181, 60)
    lat_ticks = np.array([-60, -30, 0, 30, 60])
    psi_c = 0.25 * (psi[:-1, :-1] + psi[1:, :-1] + psi[:-1, 1:] + psi[1:, 1:])
    labels = [Patch(color=c, label=name) for name, _, _, c in RELEASES]

    def draw_map(ax, frame, lat_labels=True):
        im = ax.imshow(
            np.transpose(_composite(centred(frame)), (1, 0, 2)),
            origin="lower",
            interpolation="nearest",
            extent=(-0.5, NX - 0.5, -0.5, NY - 0.5),
        )
        ax.contour(
            np.arange(NX),
            np.arange(NY),
            centred(psi_c).T,
            levels=14,
            colors="0.55",
            linewidths=0.4,
            linestyles="solid",
        )
        ax.axvline(half - 0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks((lon_ticks + 180) / 360 * NX - 0.5)
        ax.set_xticklabels([f"{t}°" for t in lon_ticks])
        ax.set_yticks(row_of(lat_ticks))
        ax.set_yticklabels([f"{t}°" for t in lat_ticks] if lat_labels else [])
        return im

    # --- animation ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=100)
    fig.patch.set_facecolor("white")
    im = draw_map(ax, frames[0])
    ax.set_xlabel("longitude (the dashed line is the seam: column NX-1 | column 0)")
    ax.set_ylabel("latitude")
    ax.legend(
        handles=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=5,
        frameon=False,
        fontsize=8,
    )
    title = ax.set_title("")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.2)

    def draw(k):
        im.set_data(np.transpose(_composite(centred(frames[k])), (1, 0, 2)))
        title.set_text(
            f"Mercator band, periodic in x: day {frame_steps[k] * DT / 86400:5.2f} of {DAYS}"
            "   (grey: stream lines of the wind)"
        )
        return im, title

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    path = os.path.join(OUT, "band_circuit.gif")
    anim.save(path, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"\nwrote {path}  ({len(frames)} frames, {os.path.getsize(path) / 1e6:.2f} MB)")

    # --- montage, and where the seam tracer is at each time --------------------
    picks = [0, len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4, len(frames) - 1]
    fig2 = plt.figure(figsize=(13.5, 8.6), dpi=110)
    fig2.patch.set_facecolor("white")
    spec = fig2.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.38, wspace=0.12)
    for n, k in enumerate(picks):
        axp = fig2.add_subplot(spec[n // 2, n % 2])
        draw_map(axp, frames[k], lat_labels=n % 2 == 0)
        axp.set_title(f"day {frame_steps[k] * DT / 86400:g}", fontsize=10)
    axh = fig2.add_subplot(spec[2, 1])
    days = np.array(frame_steps) * DT / 86400
    axh.pcolormesh(
        (np.arange(NX) + 0.5) * 360.0 / NX - 180.0,
        days,
        centred(hov.T).T,
        cmap="Blues",
        vmin=0,
        vmax=1,
        shading="nearest",
        rasterized=True,
    )
    axh.axvline(0.0, color="k", lw=0.8, ls="--")
    axh.set_xticks(lon_ticks)
    axh.set_xticklabels([f"{t}°" for t in lon_ticks])
    axh.set_ylabel("day")
    axh.set_title("tracer released on the seam: its largest value at each longitude", fontsize=10)
    fig2.legend(handles=labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig2.suptitle(
        "Transport around a Mercator latitude band with periodic_x=True "
        "(dashed: the seam; grey: stream lines)",
        fontsize=12,
        y=0.95,
    )
    mpath = os.path.join(OUT, "band_montage.png")
    fig2.savefig(mpath, bbox_inches="tight")
    plt.close(fig2)
    print(f"wrote {mpath}")


if __name__ == "__main__":
    main()
