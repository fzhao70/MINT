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

import jax
import jax.numpy as jnp
import mass_conservation as mc
import numpy as np
from jax import lax

import mint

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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"consistent": "#2a78d6", "biased w": "#eb6834", "adjusted (adjust_winds)": "#1baf7a"}
    markers = {"consistent": "o", "biased w": "s", "adjusted (adjust_winds)": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    fig.patch.set_facecolor(mc.SURF)
    for name, h in res.items():
        # consistent and adjusted coincide: draw the first wide, underneath
        wide = name == "consistent"
        kw = dict(
            color=colors[name],
            marker=markers[name],
            markersize=8 if wide else 5,
            linewidth=5.0 if wide else 1.8,
            markeredgecolor=mc.SURF,
            markevery=max(1, len(h) // 10),
            label=name,
            zorder=1 if wide else 3,
        )
        axes[0].plot(h[:, 0], h[:, 1], **kw)
        axes[1].plot(h[:, 0], h[:, 2], **kw)
        axes[0].annotate(
            f"{h[-1, 1]:.3f}",
            (h[-1, 0], h[-1, 1]),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=mc.INK2,
        )
    axes[0].set_ylabel("tracer mass / initial", fontsize=9.5, color=mc.INK)
    axes[0].set_title(
        "(a) Domain tracer mass (closed domain: exact = 1)", fontsize=10, loc="left", color=mc.INK
    )
    axes[1].set_ylabel("share of tracer in the surface layer", fontsize=9.5, color=mc.INK)
    axes[1].set_title("(b) Tracer reaching the ground", fontsize=10, loc="left", color=mc.INK)
    for ax in axes:
        ax.set_xlabel("model time (days)", fontsize=9.5, color=mc.INK)
        ax.set_ylim(bottom=0)
        mc._style(ax)
    axes[0].set_xlim(0, res["consistent"][-1, 0] * 1.12)
    axes[1].legend(frameon=False, fontsize=8.5, loc="center right", labelcolor=mc.INK)
    axes[0].annotate(
        "consistent and adjusted coincide",
        (res["consistent"][-1, 0] * 0.5, 1.0),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color=mc.INK2,
    )
    fig.text(
        0.01,
        0.005,
        f"Biased w: consistent flow + {BIAS:g} s^-1 subsidence with no "
        "balancing horizontal divergence. Full mint step, default precision. "
        "benchmarks/ground_trap.py",
        fontsize=7.5,
        color=mc.INK2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = os.path.join(OUT, "ground_trap.png")
    fig.savefig(path, facecolor=mc.SURF)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
