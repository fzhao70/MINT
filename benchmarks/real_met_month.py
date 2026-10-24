"""MINT on a month of real WRF meteorology: a uniform tracer and a full tracer budget.

**Needs REWIND** (``pip install -e ../REWIND`` or the shared environment) **for the WRF reader**
(``rewind.wrf``), and the raw WRF files ``wrfout_d01_YYYY-MM-DD_00:00:00`` (48 half-hourly
records, 48 layers) of the China (``/mnt/x/china_new``) and US (``/mnt/x/us_new``) 36 km grids.

The forward run is driven as in REWIND's ``examples/10_co_forward.py``: each half-hour record is
held for 6 steps of 300 s (the held-record form; the first record has ``dpdt = 0``, after that
``dpdt = (dp - dp_previous_record) / 1800``), the winds go through ``mint.adjust_winds`` once per
record, the step is split by the Courant number (``nsub = ceil(max(cx, cy) / 0.9)``, then
``nsub_vertical`` for the vertical Courant number), ``topk = 6``, and every sub-step is one
``mint.mint`` call. The default Kz diffusion (mixing-ratio form) is on. Three tracers:

* ``uniform``: 1 everywhere, inflow 1 on all rings and the top, no source. The exact answer is 1
  for ever; any departure is the scheme's (the transport of a uniform field on real, divergent
  winds with a varying map factor).
* ``surface``: zero initial value and inflow, a constant CO-like source into the lowest layer,
  ``2e12`` molec cm-2 s-1 at the peak of eight large cities (Gaussians of 1.5 cells) on a
  ``2e10`` background, converted to a mixing-ratio increment with the layer's air column
  (``den * dzq``) as ``10_co_forward.py`` does.
* ``elevated``: the same pattern at half the rate injected into the layer 10 above the surface
  (about 1 km), a stack-like source.

**Budget.** The control volume is the interior columns ``i, j = 1 .. n-2`` and layers ``k = 1 ..
nz-1``: the cells whose tracer mass ``q dp p2m / xmsf^2`` MINT's advection conserves (the held ring
is outside; layers ``1 .. topk-1`` take part in the vertical sweep only). With ``M(q, w)`` that
mass for the air-mass weights ``w``, per sub-step:

* ``tf``: ``diag.advection[0].tf`` summed over the three sweeps, the net inflow through the
  control volume's faces as MINT reports it; ``tf_faces``: the same from the ``xflux``, ``yflux``
  and ``zflux`` arrays at the boundary faces summed in float64 (as ``mass_conservation.py``);
* ``eps = M(q', tpsz) - M(q, dp) - tf - held_xy``: what the advection and the Kz diffusion fail to
  conserve inside the control volume, given the air mass the winds imply (``tpsz``); the closure
  residual of the scheme;
* ``held_xy``: the horizontal sweeps do not act on layers ``1 .. topk-1``, but the pressure
  pre-update still changes their air mass from ``dp`` to ``tpsy``; ``sum q (tpsy - dp)`` there is
  not a tracer flux and is counted as part of the boundary;
* ``restore = M(q'', tpsz) - M(q', tpsz)``: what the restore of the held layers ``1 .. topk-1``
  changes (the held-cell bookkeeping: tracer carried into them is discarded, the boundary value
  put back); the net outflow through the lateral ring and the top is
  ``outflow = -(tf + held_xy + restore)``;
* ``reset = M(q'', dp) - M(q'', tpsz)``: the held-record form restarts every step from the
  record's ``dp``, not from the ``tpsz`` the previous step ended on; this is the air-mass
  inconsistency of the met, not of the scheme;
* ``jump``: ``dp`` changing from one record to the next;
* ``E``: the emitted mass, ``M(dq, dp)``.

The identity ``M_end - M_start = tf + held_xy + eps + restore + reset + jump + E`` holds by construction
(its remainder is printed as a check). The ``closure residual`` of the user's question is
``M_end - M_start - (E - outflow) = eps + reset + jump``; it is reported with and without the
met terms, relative to the emitted mass for the emitted tracers and to the initial mass for
the uniform one.

The mint call is ``mint.mint(..., restore_boundaries=False)`` followed by ``apply_boundary``,
which is what the default ``boundary=`` argument does inside one call; the two are compared on the
first step (``restore_equivalence`` in the JSON; 0 means bit for bit).

Per half-hour record are saved: the uniform tracer's minimum, maximum and mean over the transported
interior (``k >= topk``), the mass-weighted mean (tracer mass / air mass), the budget terms,
negatives floored and non-finite values. Daily surface maps are saved too.

Run (GPU job; reading the files is most of the time, about N seconds per record):
    python benchmarks/real_met_month.py                    # China and US, 2018-03-01 .. 03-31
    python benchmarks/real_met_month.py --start 2018-04-01 --end 2018-04-30 --domains china
Smoke test: JAX_PLATFORMS=cpu python benchmarks/real_met_month.py --quick   # 1 day, China
Output: benchmarks/output/real_met_month_<domain>.npz, real_met_month.json, real_met_month.png/.pdf
(``*_quick.*`` with ``--quick``).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import mint

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

DX = 36000.0  # m
DT = 300.0  # s
STEPS_PER_RECORD = 6
TOPK = 6
COURANT_LIMIT = 0.9
NT = 3
TRACERS = ("uniform", "surface", "elevated")
ELEV_LAYERS_ABOVE_SURFACE = 10

DOMAINS = {
    "china": dict(
        wrf_dir="/mnt/x/china_new",
        cities=[(39.9, 116.4), (31.2, 121.5), (23.1, 113.3), (30.7, 104.1), (30.6, 114.3),
                (34.3, 108.9), (34.8, 113.6), (41.8, 123.4)],
    ),
    "us": dict(
        wrf_dir="/mnt/x/us_new",
        cities=[(40.7, -74.0), (34.05, -118.2), (41.9, -87.6), (29.8, -95.4), (33.7, -84.4),
                (39.7, -105.0), (38.9, -77.0), (25.8, -80.2)],
    ),
}  # fmt: skip
PEAK_FLUX = 2.0e12  # molec cm-2 s-1
BACKGROUND_FLUX = 2.0e10
ELEVATED_FRACTION = 0.5
SIGMA_CELLS = 1.5


# ------------------------------------------------------------------ inputs
def record_loader(wrf_dir, first_day, margin=5):
    """``load(r)``: record ``r`` counted from midnight of ``first_day``, as numpy arrays."""
    from rewind import wrf

    def load(r):
        day, rec = divmod(r, wrf.RECORDS_PER_DAY)
        path = wrf.day_file(wrf_dir, first_day + dt.timedelta(days=day))
        return wrf.read_record(path, rec, margin=margin)

    return load


def emission_fields(lat, lon, cities, nz):
    """Surface and elevated fluxes (molec cm-2 s-1), ``(nx, ny)`` each, zero on the held ring."""
    nx, ny = lat.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    f = np.full((nx, ny), BACKGROUND_FLUX)
    for la, lo in cities:
        c = np.unravel_index(
            np.argmin((lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2), lat.shape
        )
        f += PEAK_FLUX * np.exp(-((ii - c[0]) ** 2 + (jj - c[1]) ** 2) / (2 * SIGMA_CELLS**2))
    ring = np.zeros((nx, ny))
    ring[1:-1, 1:-1] = 1.0
    return f * ring, f * ring * ELEVATED_FRACTION


# ------------------------------------------------------------------ the step
def make_functions(grid):
    nx, ny, nz = grid.shape
    p2m = mint.grid.p2m(grid.dx)
    v1 = (slice(1, nx - 1), slice(1, ny - 1), slice(1, nz))
    interior_k = (slice(1, nx - 1), slice(1, ny - 1), slice(TOPK, nz))
    k_elev = nz - 1 - ELEV_LAYERS_ABOVE_SURFACE
    bc = mint.constant_boundary(grid, NT, [1.0, 0.0, 0.0], topk=TOPK)

    def to64(tree):
        return jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), tree)

    @jax.jit
    def prep(rec, dp_before):
        """Mass-consistent winds for a record and its Courant numbers."""
        adv = to64(rec.advection)._replace(wb=jnp.zeros(grid.shape, jnp.float64))
        dif = to64(rec.diffusion)
        dpdt = (adv.dp - dp_before) / (STEPS_PER_RECORD * DT)
        adv = mint.adjust_winds(adv, grid, dpdt)
        ms = adv.xmsf[..., None]
        cx = jnp.max(jnp.abs(adv.ub[1:]) * ms) * DT / DX
        cy = jnp.max(jnp.abs(adv.vb[:, 1:]) * ms) * DT / DX
        cz = jnp.max(jnp.abs(adv.wb) / (adv.dp / adv.psb[..., None])) * DT
        return adv, dif, cx, cy, cz

    def mass(q, w):
        """Tracer mass of the control volume, ``(nt,)``; ``w`` is ``dp * p2m / xmsf^2``."""
        return (q[v1] * w[v1][..., None]).sum((0, 1, 2))

    def faces(adv):
        """Net inflow through the control volume's faces from the flux arrays, float64."""
        ks = slice(TOPK, nz)
        xa, xb = adv.xflux[1, 1:-1, ks], adv.xflux[nx - 1, 1:-1, ks]
        ya, yb = adv.yflux[1:-1, 1, ks], adv.yflux[1:-1, ny - 1, ks]
        za, zb = adv.zflux[1:-1, 1:-1, 0], adv.zflux[1:-1, 1:-1, nz - 1]
        net = sum(a.sum((0, 1)) - b.sum((0, 1)) for a, b in ((xa, xb), (ya, yb)))
        return net + za.sum((0, 1)) - zb.sum((0, 1))

    steppers = {}

    def stepper(nsub, nv):
        if (nsub, nv) in steppers:
            return steppers[nsub, nv]

        @jax.jit
        def step(q, adv, dif, dp_prev, f_sfc, f_elv):
            c = (p2m / adv.xmsf**2)[..., None]
            w, w_prev = adv.dp * c, dp_prev * c
            met = mint.TransportMet(advection=adv, diffusion=dif)
            dt_sub = DT / nsub
            zero = jnp.zeros((NT,), jnp.float64)
            tf = tfa = d_adv = d_rest = d_reset = held = zero
            neg = jnp.zeros((NT,), jnp.int32)
            jump = mass(q, w) - mass(q, w_prev)
            q = mint.apply_boundary(q, bc, grid)
            for _ in range(nsub):
                m_n = mass(q, w)
                q1, d = mint.mint(
                    q,
                    met,
                    grid,
                    dt_sub,
                    topk=TOPK,
                    nsub_vertical=nv,
                    fluxes=True,
                    restore_boundaries=False,
                )
                a = d.advection[0]
                tpw = a.tpsz * c
                # the horizontal sweeps do not act on layers 1 .. topk-1, but the air mass there
                # still goes from dp to tpsy: not a tracer flux, so counted here
                held = held + (
                    q[v1[0], v1[1], 1:TOPK] * ((a.tpsy - adv.dp) * c)[v1[0], v1[1], 1:TOPK, None]
                ).sum((0, 1, 2))
                m_a = mass(q1, tpw)
                q2 = mint.apply_boundary(q1, bc, grid)
                m_b = mass(q2, tpw)
                tf = tf + a.tf.sum(0)
                tfa = tfa + faces(a)
                d_adv = d_adv + (m_a - m_n)
                d_rest = d_rest + (m_b - m_a)
                d_reset = d_reset + (mass(q2, w) - m_b)
                neg = neg + d.n_negative_advection + d.n_negative_diffusion
                q = q2
            # sources: a mixing-ratio increment from the flux and the layer's air column
            air_s = (dif.den * dif.dzq)[:, :, nz - 1] * 1.0e-4  # molec cm-2
            air_e = (dif.den * dif.dzq)[:, :, k_elev] * 1.0e-4
            dq_s = f_sfc * DT / air_s
            dq_e = f_elv * DT / air_e
            q = q.at[:, :, nz - 1, 1].add(dq_s).at[:, :, k_elev, 2].add(dq_e)
            inner = (slice(1, nx - 1), slice(1, ny - 1))
            emitted = jnp.stack(
                [
                    jnp.zeros(()),
                    (dq_s[inner] * w[inner + (nz - 1,)]).sum(),
                    (dq_e[inner] * w[inner + (k_elev,)]).sum(),
                ]
            )
            u = q[interior_k + (0,)]
            wu = w[interior_k]
            stats = jnp.stack(
                [u.min(), u.max(), u.mean(), (u * wu).sum() / wu.sum()]
            )  # uniform tracer, transported interior
            bud = jnp.stack(
                [tf, tfa, d_adv, held, d_rest, d_reset, emitted, jump, mass(q, w)]
            )  # (9, nt)
            nonfinite = jnp.sum(~jnp.isfinite(q))
            return q, bud, stats, neg, nonfinite

        steppers[nsub, nv] = step
        return step

    @jax.jit
    def mass_fn(q, adv):
        return mass(q, adv.dp * (p2m / adv.xmsf**2)[..., None])

    return prep, stepper, bc, k_elev, mass_fn


BUDGET_ROWS = ("tf", "tf_faces", "dM_advection", "held_xy", "dM_restore", "reset", "emitted", "jump",
               "M_end")  # fmt: skip


# ------------------------------------------------------------------ one domain
def run_domain(name, wrf_dir, start, nrec, *, verbose=True, return_state=False):
    """Run ``nrec`` records from midnight of ``start`` (a date). Returns the per-record arrays."""
    from rewind import wrf

    first_day = start
    load = record_loader(wrf_dir, first_day)
    lat, lon = wrf.read_lat_lon(wrf.day_file(wrf_dir, first_day))
    rec0 = load(0)
    nx, ny, nz = rec0.advection.dp.shape
    grid = mint.Grid(nx, ny, nz, dx=DX)
    prep, stepper, bc, k_elev, mass_fn = make_functions(grid)
    f_sfc, f_elv = (
        jnp.asarray(f)
        for f in emission_fields(lat, lon, DOMAINS.get(name, DOMAINS["china"])["cities"], nz)
    )

    q = jnp.concatenate(
        [jnp.ones((nx, ny, nz, 1)), jnp.zeros((nx, ny, nz, NT - 1))], axis=3
    ).astype(jnp.float64)
    q = mint.apply_boundary(q, bc, grid)
    if verbose:
        print(f"[{name}] grid {nx}x{ny}x{nz}, {nrec} records = {nrec * STEPS_PER_RECORD} steps, "
              f"device {jax.devices()[0]}", flush=True)  # fmt: skip

    stats_all = np.zeros((nrec, 4))
    stat_min, stat_max = np.zeros(nrec), np.zeros(nrec)
    bud_all = np.zeros((nrec, len(BUDGET_ROWS), NT))
    neg_all = np.zeros((nrec, NT), np.int64)
    nonfinite_all = np.zeros(nrec, np.int64)
    nsub_all = np.zeros((nrec, 2), np.int64)
    courant_all = np.zeros((nrec, 3))
    snaps = [np.asarray(q[:, :, nz - 1, :], np.float32)]
    snap_every = 48
    m_start = equiv = None

    pool = cf.ThreadPoolExecutor(1)
    pending = pool.submit(load, 0)
    dp_before = None
    t0 = time.perf_counter()
    for r in range(nrec):
        rec = pending.result()
        if r + 1 < nrec:
            pending = pool.submit(load, r + 1)
        rec = jax.tree.map(jnp.asarray, rec)
        if dp_before is None:
            dp_before = jnp.asarray(rec.advection.dp, jnp.float64)
        adv, dif, cx, cy, cz = prep(rec, dp_before)
        cx, cy, cz = float(cx), float(cy), float(cz)
        nsub = max(1, math.ceil(max(cx, cy) / COURANT_LIMIT))
        nv = max(1, math.ceil(max(1, math.ceil(cz / COURANT_LIMIT)) / nsub))
        nsub_all[r], courant_all[r] = (nsub, nv), (cx, cy, cz)
        step = stepper(nsub, nv)
        if r == 0:
            m_start = np.asarray(mass_fn(q, adv))
            equiv = restore_equivalence(grid, adv, dif, q, bc, nsub, nv)
        outs = []
        for n in range(STEPS_PER_RECORD):
            dp_prev = dp_before if n == 0 else adv.dp
            q, bud, stats, neg, nonfinite = step(q, adv, dif, dp_prev, f_sfc, f_elv)
            outs.append((bud, stats, neg, nonfinite))
        bud = np.stack([np.asarray(o[0]) for o in outs])  # (6, rows, nt)
        st = np.stack([np.asarray(o[1]) for o in outs])
        bud_all[r] = bud.sum(0)
        bud_all[r, BUDGET_ROWS.index("M_end")] = bud[-1, BUDGET_ROWS.index("M_end")]
        stat_min[r], stat_max[r] = st[:, 0].min(), st[:, 1].max()
        stats_all[r] = st[-1]
        neg_all[r] = sum(np.asarray(o[2]) for o in outs)
        nonfinite_all[r] = sum(int(o[3]) for o in outs)
        dp_before = adv.dp
        if (r + 1) % snap_every == 0 or r == nrec - 1:
            snaps.append(np.asarray(q[:, :, nz - 1, :], np.float32))
        if verbose and (r + 1) % 48 == 0:
            el = time.perf_counter() - t0
            print(f"[{name}] day {(r + 1) // 48}: {el:.0f} s ({el / (r + 1):.2f} s/record), "
                  f"nsub {nsub}/{nv}, uniform {stat_min[r]:.6f} .. {stat_max[r]:.6f}", flush=True)  # fmt: skip
    pool.shutdown()
    wall = time.perf_counter() - t0

    res = dict(
        name=name,
        grid=(nx, ny, nz),
        nrec=nrec,
        wall_s=wall,
        uniform_stats=stats_all,
        uniform_min=stat_min,
        uniform_max=stat_max,
        budget=bud_all,
        negatives=neg_all,
        nonfinite=nonfinite_all,
        nsub=nsub_all,
        courant=courant_all,
        snapshots=np.stack(snaps),
        restore_equivalence=equiv,
        m_start=m_start,
    )
    if return_state:
        res["q_final"] = np.asarray(q)
    return res


def restore_equivalence(grid, adv, dif, q, bc, nsub, nv):
    """Max difference between ``mint.mint(boundary=bc)`` and the manual apply / no-restore /
    apply pair the budget uses, on one step of the first record with a noisy field.
    """
    nx, ny, nz = grid.shape
    rng = np.random.default_rng(0)
    qn = jnp.asarray(rng.uniform(0.0, 2.0, q.shape))
    met = mint.TransportMet(advection=adv, diffusion=dif)
    a, _ = mint.mint(qn, met, grid, DT / nsub, topk=TOPK, nsub_vertical=nv, boundary=bc)
    b, _ = mint.mint(
        mint.apply_boundary(qn, bc, grid), met, grid, DT / nsub, topk=TOPK, nsub_vertical=nv,
        restore_boundaries=False,
    )  # fmt: skip
    b = mint.apply_boundary(b, bc, grid)
    return float(jnp.abs(a - b).max())


# ------------------------------------------------------------------ report
def summarise(res):
    b = res["budget"]
    idx = {k: i for i, k in enumerate(BUDGET_ROWS)}
    tot = {k: b[:, idx[k], :].sum(0) for k in BUDGET_ROWS if k != "M_end"}
    m_end = b[-1, idx["M_end"], :]
    m_start = res["m_start"]
    terms = tot["dM_advection"] + tot["dM_restore"] + tot["reset"] + tot["jump"] + tot["emitted"]
    identity = (m_end - m_start) - terms  # zero by construction, to round-off
    eps = tot["dM_advection"] - tot["tf"] - tot["held_xy"]
    eps_faces = tot["dM_advection"] - tot["tf_faces"] - tot["held_xy"]
    outflow = -(tot["tf"] + tot["held_xy"] + tot["dM_restore"])
    out = dict(name=res["name"], tracers={})
    for t, tn in enumerate(TRACERS):
        e = tot["emitted"][t]
        scale = e if e > 0 else None
        d = dict(
            emitted=float(e),
            tf=float(tot["tf"][t]),
            tf_faces=float(tot["tf_faces"][t]),
            restore=float(tot["dM_restore"][t]),
            outflow=float(outflow[t]),
            reset=float(tot["reset"][t]),
            jump=float(tot["jump"][t]),
            eps=float(eps[t]),
            eps_faces=float(eps_faces[t]),
            held_xy=float(tot["held_xy"][t]),
            tf_minus_faces_rel=float(
                (tot["tf"][t] - tot["tf_faces"][t]) / max(abs(m_end[t]), 1e-300)
            ),
            M_end=float(m_end[t]),
            M_start=float(m_start[t]),
            identity_residual_rel=float(identity[t] / max(abs(m_end[t]), 1e-300)),
            negatives_floored=int(res["negatives"][:, t].sum()),
        )
        if scale:
            d["closure_residual_scheme_rel_emitted"] = float(eps[t] / scale)
            d["closure_residual_scheme_faces_rel_emitted"] = float(eps_faces[t] / scale)
            d["closure_residual_with_met_rel_emitted"] = float(
                (eps[t] + tot["reset"][t] + tot["jump"][t]) / scale
            )
            d["outflow_rel_emitted"] = float(outflow[t] / scale)
            d["domain_over_emitted_end"] = float((m_end[t] - m_start[t]) / scale)
        else:
            d["closure_residual_scheme_rel_initial_mass"] = float(eps[t] / m_start[t])
            d["closure_residual_with_met_rel_initial_mass"] = float(
                (eps[t] + tot["reset"][t] + tot["jump"][t]) / m_start[t]
            )
        out["tracers"][tn] = d
    s = res["uniform_stats"]
    out["uniform"] = dict(
        min_over_run=float(res["uniform_min"].min()),
        max_over_run=float(res["uniform_max"].max()),
        mean_min=float(s[:, 2].min()),
        mean_max=float(s[:, 2].max()),
        mass_over_air_min=float(s[:, 3].min()),
        mass_over_air_max=float(s[:, 3].max()),
        mass_over_air_end=float(s[-1, 3]),
    )
    out["nonfinite_total"] = int(res["nonfinite"].sum())
    out["nsub_max"] = [int(res["nsub"][:, 0].max()), int(res["nsub"][:, 1].max())]
    out["courant_max"] = [float(res["courant"][:, i].max()) for i in range(3)]
    out["restore_equivalence"] = res["restore_equivalence"]
    out["wall_s"] = res["wall_s"]
    out["records"] = res["nrec"]
    return out


def print_summary(s):
    u = s["uniform"]
    print(f"\n=== {s['name']}: {s['records']} records, {s['wall_s']:.0f} s ===")
    print(f"uniform tracer over the transported interior: min {u['min_over_run']:.8f}  "
          f"max {u['max_over_run']:.8f}  mean {u['mean_min']:.8f} .. {u['mean_max']:.8f}")  # fmt: skip
    print(f"  tracer mass / air mass: {u['mass_over_air_min']:.10f} .. {u['mass_over_air_max']:.10f} "
          f"(end {u['mass_over_air_end']:.10f})")  # fmt: skip
    for tn, d in s["tracers"].items():
        if "closure_residual_scheme_rel_emitted" in d:
            print(f"{tn:>9}: emitted {d['emitted']:.4e}, outflow/emitted {d['outflow_rel_emitted']:.4f}, "
                  f"domain/emitted {d['domain_over_emitted_end']:.4f}; closure residual / emitted: "
                  f"scheme {d['closure_residual_scheme_rel_emitted']:+.2e} "
                  f"(faces {d['closure_residual_scheme_faces_rel_emitted']:+.2e}), "
                  f"with met terms {d['closure_residual_with_met_rel_emitted']:+.2e}")  # fmt: skip
        else:
            print(f"{tn:>9}: closure residual / initial mass: scheme "
                  f"{d['closure_residual_scheme_rel_initial_mass']:+.2e}, with met terms "
                  f"{d['closure_residual_with_met_rel_initial_mass']:+.2e}")  # fmt: skip
        print(f"           (tf - tf_faces) / M_end {d['tf_minus_faces_rel']:+.1e}; negatives floored "
              f"{d['negatives_floored']}; accounting identity {d['identity_residual_rel']:.1e}")  # fmt: skip
    print(f"non-finite values {s['nonfinite_total']}; max nsub {s['nsub_max']}; max Courant "
          f"{s['courant_max'][0]:.2f}/{s['courant_max'][1]:.2f}/{s['courant_max'][2]:.2f}; "
          f"restore equivalence {s['restore_equivalence']:.1e}")  # fmt: skip


def make_figure(results, stem):
    import figstyle as fs

    fig = fs.figure(width=fs.FULL, height=62 * fs.MM)
    axes = fig.subplots(1, 3)
    cols = {"china": fs.BLUE, "us": fs.VERMILLION}
    names = {"china": "China", "us": "US"}
    for res in results:
        col = cols.get(res["name"], fs.GREEN)
        n = res["nrec"]
        t = (np.arange(n) + 1) / 48.0
        s = res["uniform_stats"]
        axes[0].plot(t, 1e6 * (s[:, 3] - 1.0), color=col, label=names.get(res["name"], res["name"]))
        axes[1].plot(
            t,
            1e4 * (res["uniform_max"] - 1.0),
            color=col,
            label=f"{names.get(res['name'], res['name'])} max",
        )
        axes[1].plot(
            t,
            1e4 * (res["uniform_min"] - 1.0),
            color=col,
            ls="--",
            label=f"{names.get(res['name'], res['name'])} min",
        )
        b = res["budget"]
        idx = {k: i for i, k in enumerate(BUDGET_ROWS)}
        for tr, ls in ((1, "-"), (2, ":")):
            eps = np.cumsum(
                b[:, idx["dM_advection"], tr] - b[:, idx["tf"], tr] - b[:, idx["held_xy"], tr]
            )
            emit = np.cumsum(b[:, idx["emitted"], tr])
            axes[2].plot(
                t,
                1e5 * eps / emit,
                color=col,
                ls=ls,
                label=f"{names.get(res['name'], res['name'])} {TRACERS[tr]}",
            )
    axes[0].set_ylabel("tracer mass / air mass $-$ 1 ($10^{-6}$)")
    axes[1].set_ylabel("uniform tracer $-$ 1, interior ($10^{-4}$)")
    axes[2].set_ylabel("closure residual / emitted mass ($10^{-5}$)")
    for k, (ax, nm) in enumerate(zip(axes, ("uniform tracer", "range", "budget"))):
        ax.set_xlabel("time (days)")
        fs.panel_label(ax, k, nm)
    axes[0].legend(loc="upper left")
    axes[1].legend(loc="upper left", ncol=2)
    axes[1].set_ylim(top=axes[1].get_ylim()[1] * 1.45)
    axes[2].legend(loc="lower left", ncol=2)
    axes[2].set_ylim(bottom=axes[2].get_ylim()[0] * 1.35)
    path = fs.save(fig, stem + ".png")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="1 day, China only")
    ap.add_argument("--start", default="2018-03-01")
    ap.add_argument("--end", default="2018-03-31", help="last day, inclusive")
    ap.add_argument("--domains", nargs="+", default=["china", "us"], choices=sorted(DOMAINS))
    ap.add_argument("--wrf-dir", nargs="*", default=[], help="NAME=PATH overrides")
    ap.add_argument("--hours", type=float, help="run only this many hours (smoke tests)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw from the saved .npz files")
    args = ap.parse_args()
    start = dt.date.fromisoformat(args.start)
    ndays = (dt.date.fromisoformat(args.end) - start).days + 1
    domains = args.domains
    if args.quick:
        ndays, domains = 1, ["china"]
    nrec = ndays * 48
    if args.hours:
        nrec = max(1, int(round(args.hours * 2)))
    dirs = {k: v["wrf_dir"] for k, v in DOMAINS.items()}
    dirs.update(dict(a.split("=", 1) for a in args.wrf_dir))
    from rewind import wrf

    for d in domains:
        for n in range(math.ceil(nrec / 48)):
            path = wrf.day_file(dirs[d], start + dt.timedelta(days=n))
            if not os.path.exists(path):
                raise SystemExit(f"missing WRF file {path}")
    tag = "_quick" if args.quick or args.hours else ""
    os.makedirs(OUT, exist_ok=True)

    if args.plot_only:
        results = []
        for d in domains:
            with np.load(os.path.join(OUT, f"real_met_month_{d}{tag}.npz")) as z:
                res = {k: z[k] for k in z.files}
            res["name"], res["nrec"] = d, len(res["uniform_min"])
            results.append(res)
        make_figure(results, os.path.join(OUT, f"real_met_month{tag}"))
        return

    results, summaries = [], []
    for d in domains:
        res = run_domain(d, dirs[d], start, nrec)
        s = summarise(res)
        print_summary(s)
        np.savez_compressed(
            os.path.join(OUT, f"real_met_month_{d}{tag}.npz"),
            **{k: v for k, v in res.items() if isinstance(v, np.ndarray)},
            budget_rows=np.array(BUDGET_ROWS),
            tracers=np.array(TRACERS),
        )
        results.append(res)
        summaries.append(s)
        with open(os.path.join(OUT, f"real_met_month{tag}.json"), "w") as fh:
            json.dump(dict(config=dict(start=args.start, ndays=ndays, nrec=nrec, topk=TOPK, dt=DT,
                                       courant_limit=COURANT_LIMIT, wrf_dirs=dirs),
                           domains=summaries), fh, indent=1)  # fmt: skip
    print(f"\nwrote {os.path.join(OUT, f'real_met_month{tag}.json')}")
    if not args.no_plot:
        make_figure(results, os.path.join(OUT, f"real_met_month{tag}"))


if __name__ == "__main__":
    main()
