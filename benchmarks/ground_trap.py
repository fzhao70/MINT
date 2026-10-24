"""The "ground trap": tracer lost at the surface under mass-inconsistent winds,
and ``adjust_winds`` removing it.

The transport conserves tracer against the air mass the winds imply (the
pressure pre-update's ``tpsz``), but each step starts again from the ``dp`` the
caller supplies. If ``wb`` is not consistent with ``u``, ``v`` and ``dp``, air
piles up in -- or drains from -- layers every step, and the next step discards
the difference together with the tracer it holds. Sinking air that is not
matched by horizontal outflow piles up in the surface layer, so tracer that
reaches the ground disappears.

Three runs of the same closed domain, a tracer layer released aloft:

* **consistent**   -- the non-divergent overturning cell of
  ``mass_conservation.py`` (exact answer: mass constant forever);
* **biased w**     -- the same flow plus a uniform extra subsidence that no
  horizontal divergence balances, standing in for a raw model ``w`` used
  directly;
* **adjusted**     -- the biased met passed through :func:`adjust_winds`, REAM's
  ``ADJUV``/``ADJW``, which ignores the incoming ``wb`` and rebuilds it from
  continuity.

Run:    python benchmarks/ground_trap.py [--days 10]
Output: benchmarks/output/ground_trap.png, ground_trap.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import jax
import jax.numpy as jnp
import mass_conservation as mc
import numpy as np
from jax import lax

import mint

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import figstyle as fs

BIAS = -2.0e-6  # s^-1, extra subsidence (sigma velocity; negative = downward)
OUT = mc.OUT


def mets():
    grid, met, dp = mc.build(False)
    adv = met.advection
    wb = np.asarray(adv.wb).copy()
    wb[1:-1, 1:-1, mc.TOPK + 1 :] += BIAS  # below the held layer's face
    biased = adv._replace(wb=jnp.asarray(wb))
    adjusted = mint.adjust_winds(biased, grid)
    return (
        grid,
        dp,
        {
            "consistent": met,
            "biased w": met._replace(advection=biased),
            "adjusted (adjust_winds)": met._replace(advection=adjusted),
        },
    )


def run(met, grid, dp, days):
    q = np.zeros((mc.NX, mc.NY, mc.NZ, 1))
    q[1:-1, 1:-1, 5, 0] = 1.0
    w = jnp.asarray(dp[mc.TOPK :])[None, None, :, None]

    def mass(q):
        return (q[1:-1, 1:-1, mc.TOPK :] * w).sum()

    def sfc(q):
        return (q[1:-1, 1:-1, -1] * dp[-1]).sum()

    @jax.jit
    def day(q):
        def one(q, _):
            return mint.mint(q, met, grid, mc.DT, topk=mc.TOPK)[0], None

        q, _ = lax.scan(one, q, None, length=mc.STEPS_PER_DAY)
        return q, mass(q), sfc(q)

    q = jnp.asarray(q)
    m0 = float(mass(q))
    hist = [(0.0, 1.0, 0.0)]
    for d in range(1, days + 1):
        q, m, s = day(q)
        hist.append((float(d), float(m) / m0, float(s) / float(m) if float(m) else 0.0))
    return np.array(hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    grid, dp, cases = mets()

    for name, m in cases.items():
        tps = mint.pressure_pre_update(m.advection, grid, mc.DT)[2][1:-1, 1:-1]
        err = float(jnp.abs(tps / m.advection.dp[1:-1, 1:-1] - 1).max())
        print(f"{name:>24}: max |tpsz/dp - 1| per step = {err:.1e}")

    res = {name: run(m, grid, dp, args.days) for name, m in cases.items()}
    rows = []
    print(
        f"\n{'case':>24} "
        + " ".join(
            f"{'day ' + str(int(d)):>9}" for d in res["consistent"][1 :: max(1, args.days // 5), 0]
        )
    )
    for name, h in res.items():
        print(f"{name:>24} " + " ".join(f"{v:9.6f}" for v in h[1 :: max(1, args.days // 5), 1]))
        for d, m, s in h:
            rows.append(dict(case=name, day=d, mass_rel=m, surface_share=s))
    with open(os.path.join(OUT, "ground_trap.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    plot(res)


def plot(res):
    colours = {
        "consistent": fs.BLUE,
        "biased w": fs.VERMILLION,
        "adjusted (adjust_winds)": fs.GREEN,
    }
    markers = {"consistent": "o", "biased w": "s", "adjusted (adjust_winds)": "^"}
    styles = {"consistent": "-", "biased w": "--", "adjusted (adjust_winds)": "-"}
    fig = fs.figure(width=fs.FULL, aspect=0.4)
    axes = fig.subplots(1, 2)
    for name, h in res.items():
        # consistent and adjusted coincide: draw the first wide, underneath
        wide = name == "consistent"
        kw = dict(
            color=colours[name],
            marker=markers[name],
            linestyle=styles[name],
            markersize=5 if wide else 3,
            linewidth=3.0 if wide else 1.0,
            markeredgecolor="white",
            markeredgewidth=0.4,
            markevery=max(1, len(h) // 10),
            label=name,
            zorder=1 if wide else 3,
        )
        axes[0].plot(h[:, 0], h[:, 1], **kw)
        axes[1].plot(h[:, 0], h[:, 2], **kw)
    axes[0].set_ylabel("tracer mass / initial mass (1)")
    axes[1].set_ylabel("share of tracer in the surface layer (1)")
    for k, ax in enumerate(axes):
        ax.set_xlabel("model time (days)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, res["consistent"][-1, 0])
        fs.panel_label(ax, k)
    axes[1].legend(loc="center right")
    path = fs.save(fig, os.path.join(OUT, "ground_trap.png"))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
