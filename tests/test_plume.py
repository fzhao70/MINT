"""Continuous-source plume tests: does the driver reach a steady state and stay
there, and does it respond correctly to wind, diffusivity and source height?

The rotation test in ``test_advect3d.py`` is a closed, conservative problem.
This is the open counterpart -- mass enters at a source and leaves through the
lateral boundaries -- which is what an operational run actually looks like and
what exposes slow instabilities: a scheme can be perfectly conservative and
still ring, drift or grow without bound once it is forced.

``examples/02_plume_stability.py`` runs the same setup for 2000 steps and plots
it; these tests are the shorter assertions of the same properties.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mint

NX, NY, NZ = 41, 15, 16
DX = 4000.0
DT = 300.0
TOPK = 2
DP_TOTAL = 1000.0
SRC_I, SRC_J = 6, NY // 2
SRC_K = (NZ // 4, NZ // 2, NZ - 2)  # elevated, mid, near-surface
RATE = 1.0


def build(u=5.0, kz_max=20.0, v=0.0):
    grid = mint.Grid(NX, NY, NZ, dx=DX)
    adv = mint.AdvectionMet(
        ub=np.full((NX + 1, NY, NZ), u),
        vb=np.full((NX, NY + 1, NZ), v),
        wb=np.zeros((NX, NY, NZ)),
        dp=np.full((NX, NY, NZ), DP_TOTAL / NZ),
        psb=np.full((NX, NY), DP_TOTAL),
        xmsf=np.ones((NX, NY)),
    )
    dzq_1d = np.geomspace(400.0, 40.0, NZ)
    prof = kz_max / (1.0 + np.exp(-(np.arange(NZ) - (NZ - 6)) * 1.0))
    den_1d = 2.5e25 * np.geomspace(0.35, 1.0, NZ)
    dif = mint.DiffusionMet(
        dzq=np.broadcast_to(dzq_1d, (NX, NY, NZ)).copy(),
        xzb=np.broadcast_to(prof, (NX, NY, NZ)).copy(),
        den=np.broadcast_to(den_1d, (NX, NY, NZ)).copy(),
    )
    met = jax.tree.map(jnp.asarray, mint.TransportMet(advection=adv, diffusion=dif))
    return grid, met, dzq_1d, den_1d


def evolve(nsteps, u=5.0, kz_max=20.0, v=0.0, history=False):
    grid, met, dzq_1d, den_1d = build(u, kz_max, v)
    nt = len(SRC_K)
    q = jnp.zeros((NX, NY, NZ, nt), jnp.float64)
    weight = (den_1d * dzq_1d)[None, None, :, None]
    src = jnp.asarray(SRC_K)

    @jax.jit
    def step(q):
        q, d = mint.mint(q, met, grid, DT, topk=TOPK)
        q = q.at[SRC_I, SRC_J, src, jnp.arange(nt)].add(jnp.asarray(RATE, q.dtype))
        return q, d.min_after, d.n_negative_advection, d.n_negative_diffusion

    rel, mass, worst_min, negs = [], [], np.inf, 0
    prev = q
    for _ in range(nsteps):
        q, min_after, na, nd = step(q)
        a, p = np.asarray(q), np.asarray(prev)
        if history:
            rel.append(float(np.abs(a - p).max()) / max(float(np.abs(a).max()), 1e-300))
            mass.append((a * weight).sum(axis=(0, 1, 2)))
        worst_min = min(worst_min, float(np.asarray(min_after).min()))
        negs += int(np.asarray(na).sum()) + int(np.asarray(nd).sum())
        prev = q
    return {
        "q": np.asarray(q),
        "rel": np.array(rel),
        "mass": np.array(mass),
        "worst_min": worst_min,
        "negs": negs,
        "weight": weight,
    }


def transit_steps(u):
    """Steps for the wind to cross the domain -- the timescale a plume needs to
    reach steady state.
    """
    return NX * DX / u / DT


# ------------------------------------------------------------- steady state


def test_plume_reaches_a_steady_state():
    """Run past three domain transits and the per-step change must collapse.

    Steady state is the real test of an open forced problem: the source keeps
    adding mass, the boundaries keep removing it, and the two must come into
    balance instead of oscillating.
    """
    u = 10.0
    nsteps = int(3 * transit_steps(u))
    r = evolve(nsteps, u=u, history=True)

    early = r["rel"][: nsteps // 10].max()
    late = r["rel"][-nsteps // 10 :].max()
    assert late < 1e-3, f"still changing at {late:.2e} per step after {nsteps} steps"
    assert late < early / 50, f"convergence stalled: {early:.2e} -> {late:.2e}"


def test_plume_mass_plateaus():
    """The domain mass must level off, not keep climbing. A source balanced by
    outflow gives a plateau; a leak or a slow instability gives a trend.
    """
    u = 10.0
    nsteps = int(3 * transit_steps(u))
    r = evolve(nsteps, u=u, history=True)

    m = r["mass"][:, 1]  # mid-level source
    tail = m[-nsteps // 10 :]
    before = m[-nsteps // 5 : -nsteps // 10]
    drift = abs(tail.mean() - before.mean()) / tail.mean()
    assert drift < 5e-3, f"mass still drifting {drift:.2e} between the last deciles"
    assert m[-1] > 0


@pytest.mark.parametrize("u", [2.0, 5.0, 10.0])
@pytest.mark.parametrize("kz_max", [1.0, 100.0])
def test_plume_stays_positive_and_bounded(u, kz_max):
    """The stability matrix: across wind speeds and diffusivities, nothing may
    go negative or grow without bound over a long run.
    """
    nsteps = int(1.5 * transit_steps(u))
    r = evolve(nsteps, u=u, kz_max=kz_max)
    q = r["q"]

    assert np.all(np.isfinite(q)), "non-finite values"
    assert q.min() >= 0.0, f"negative mixing ratio {q.min():.3e}"
    assert r["negs"] == 0, f"{r['negs']} cells needed the negative floor"
    # a steady plume cannot exceed what the source can accumulate in the time
    # a parcel spends in the domain
    assert q.max() < RATE * transit_steps(u) * 3, f"unbounded growth: {q.max():.3e}"


# --------------------------------------------------- response to the conditions


def test_faster_wind_carries_the_plume_further_per_step():
    """Before either plume reaches the domain edge, the faster wind's front
    must be further downwind.

    Measured early on purpose: run long enough and both fronts sit against the
    outflow boundary, and the comparison stops meaning anything.
    """
    steps = 30  # u=10 reaches ~22 cells, u=2 only ~4

    def front(u):
        line = evolve(steps, u=u)["q"][:, SRC_J, SRC_K[1], 1]
        thr = line.max() * 0.05
        return int(np.nonzero(line > thr)[0].max())

    slow, fast = front(2.0), front(10.0)
    assert fast > slow + 5, f"front barely moved with wind: {slow} -> {fast}"
    assert fast < NX - 1, "the fast plume already hit the boundary; shorten the run"


def test_steady_state_burden_scales_inversely_with_wind():
    """The physically meaningful dilution statement.

    At steady state the domain holds one residence time's worth of emission,
    and residence time is the domain length over the wind speed, so the total
    burden should scale roughly as ``1/u``. Note the *concentration at the
    release level* does **not** behave this way -- a faster wind gives a
    higher value there, because the tracer has less time to diffuse away
    vertically before it leaves. That trap is why this test measures the
    burden rather than a point value.
    """

    def burden(u):
        r = evolve(int(3 * transit_steps(u)), u=u, history=True)
        return float(r["mass"][-1, 1])

    b5, b10 = burden(5.0), burden(10.0)
    ratio = b5 / b10
    assert 1.4 < ratio < 2.6, f"burden ratio {ratio:.2f}, expected about 2"


def test_stronger_diffusivity_spreads_the_plume_vertically():
    """Kz is the only vertical mixing here (w = 0), so a larger Kz must give a
    broader vertical profile downwind of the source.
    """
    steps = 240
    x = SRC_I + 12

    def spread(kz):
        col = evolve(steps, kz_max=kz)["q"][x, SRC_J, :, 2]  # near-surface source
        total = col.sum()
        if total <= 0:
            return 0.0
        k = np.arange(NZ)
        mean = (col * k).sum() / total
        return float(np.sqrt((col * (k - mean) ** 2).sum() / total))

    weak, strong = spread(1.0), spread(100.0)
    assert strong > weak * 1.5, f"Kz barely changed the spread: {weak:.2f} -> {strong:.2f}"


def test_elevated_source_takes_longer_to_reach_the_ground():
    """The classic stack-plume behaviour: with the same Kz, a plume released
    aloft needs longer to mix down than one released near the surface.
    """
    r = evolve(240, kz_max=20.0)
    q = r["q"]
    surface = NZ - 1
    elevated_at_ground = q[:, SRC_J, surface, 0].max()
    near_surface_at_ground = q[:, SRC_J, surface, 2].max()
    assert near_surface_at_ground > elevated_at_ground * 5, (
        "an elevated source reached the ground as strongly as a surface one: "
        f"{elevated_at_ground:.3e} vs {near_surface_at_ground:.3e}"
    )


def test_plume_follows_the_wind_direction():
    """A diagonal wind must tilt the plume in both x and y."""
    r = evolve(240, u=5.0, v=5.0)
    q = r["q"][:, :, SRC_K[1], 1]
    xs, ys = np.nonzero(q > q.max() * 0.05)
    # the plume centre of mass must sit downwind of the source in both axes
    w = q[xs, ys]
    assert (xs * w).sum() / w.sum() > SRC_I
    assert (ys * w).sum() / w.sum() > SRC_J


# ------------------------------------------------------------------ interface


def test_source_injection_composes_with_mint():
    """The emission-as-a-separate-operator pattern these tests use: one
    ``mint`` call then an in-place add. Check the add lands where intended and
    that ``mint`` does not undo it, which the boundary restore would if the
    source sat in a restored cell.
    """
    grid, met, _, _ = build()
    q = jnp.zeros((NX, NY, NZ, 1), jnp.float64)
    q = q.at[SRC_I, SRC_J, SRC_K[1], 0].add(RATE)
    assert float(q[SRC_I, SRC_J, SRC_K[1], 0]) == RATE

    out, _ = mint.mint(q, met, grid, DT, topk=TOPK)
    # the source cell is interior and below topk, so transport must move it
    assert float(np.asarray(out)[SRC_I, SRC_J, SRC_K[1], 0]) < RATE
    assert float(np.asarray(out).sum()) > 0
    for k in SRC_K:
        assert k >= TOPK, "a source inside the restored top layers would vanish"


def test_long_run_is_differentiable():
    """Ten forced steps, then a gradient of a scalar of the final state with
    respect to the source strength -- the shape an emission-sensitivity study
    takes, and the reason the driver avoids ``lax.while_loop``.
    """
    grid, met, _, _ = build()
    src = jnp.asarray(SRC_K)
    nt = len(SRC_K)

    def total_after(rate):
        q = jnp.zeros((NX, NY, NZ, nt), jnp.float64)
        for _ in range(10):
            q, _ = mint.mint(q, met, grid, DT, topk=TOPK)
            q = q.at[SRC_I, SRC_J, src, jnp.arange(nt)].add(rate)
        return jnp.sum(q**2)

    g = float(jax.grad(total_after)(jnp.asarray(RATE, jnp.float64)))
    assert np.isfinite(g) and g > 0, f"gradient wrt source strength is {g}"


@pytest.mark.parametrize(
    "mixing_ratio",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                strict=True,
                reason="with the default mixing-ratio Kz diffusion four sub-steps do not remove "
                "the jitter in this fixture: 7.2e-4 at nsub=1, 1.8e-3 at nsub=4 (measured "
                "2026-10-04; 9.8e-6 at nsub=2, 2.2e-4 at nsub=8). See the docstring.",
            ),
        ),
    ],
    ids=["ream", "mixing-ratio"],
)
def test_substepping_removes_the_steady_state_jitter(mixing_ratio):
    """With Walcek's yes/no near-extremum flag the per-step change at steady state
    floors well above round-off, and in this fixture four sub-steps happen to remove it
    for REAM's form of the Kz diffusion.

    This pins the behaviour of the default rule in one fixture; it is not a cure.
    The floor is a cycle of the flag where a standing maximum lies between two cells
    (README, "A steady-state jitter"): it is the same in float32 and float64 sweeps,
    confined to a few cells, and invisible in the mass budget. Which sub-step count
    is quiet is chance: 8.1e-4 without sub-steps and 3.1e-6 with four in REAM's form,
    but with the default mixing-ratio form two are quiet (9.8e-6) and four are not
    (1.8e-3), which is kept here as a strict expected failure. On one line of cells
    sub-steps make the cycle neither rarer nor smaller. ``extremum_width`` removes it
    in every case of this fixture (``test_gradual_extrema.py``).
    """
    grid, met, _, _ = build(u=5.0, kz_max=20.0)
    nt = len(SRC_K)
    src = jnp.asarray(SRC_K)

    def plateau(nsub):
        @jax.jit
        def step(q):
            for _ in range(nsub):
                q, _ = mint.mint(
                    q, met, grid, DT / nsub, topk=TOPK, diffuse_absolute_molec=not mixing_ratio
                )
                q = q.at[SRC_I, SRC_J, src, jnp.arange(nt)].add(jnp.asarray(RATE / nsub, q.dtype))
            return q

        q = jnp.zeros((NX, NY, NZ, nt), jnp.float64)
        for _ in range(int(3 * transit_steps(5.0))):
            q = step(q)
        prev, amps = q, []
        for _ in range(20):
            q = step(q)
            amps.append(
                float(np.abs(np.asarray(q) - np.asarray(prev)).max())
                / float(np.abs(np.asarray(q)).max())
            )
            prev = q
        return float(np.mean(amps))

    one, four = plateau(1), plateau(4)
    assert one > 1e-5, f"expected a visible jitter without sub-stepping, got {one:.2e}"
    assert four < one / 100, f"sub-stepping did not help: {one:.2e} -> {four:.2e}"
