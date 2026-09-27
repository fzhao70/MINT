"""Generate the Walcek reference corpus by driving reference/ref_walcek.

Writes cases.npz with, per case, the exact float32 inputs and the C++ kernel's
outputs (q_new, EM, flux). The JAX kernels are asserted against this.
Fixed seed: the corpus must be reproducible and diffable.
"""
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "ref_walcek")
DT, DX = 300.0, 36000.0


def run(mode, dt, u, dx0, ps0, ps1, xps, q):
    """One call into the C++ kernel. mode 0 = ADVECT1D, 1 = VADVCT."""
    n = len(q)
    toks = [f"{mode} {n} {dt!r}"]
    toks += [f"{v:.17g}" for a in (u, dx0, ps0, ps1, xps, q) for v in a]
    out = subprocess.run([EXE], input="\n".join(toks), capture_output=True,
                         text=True, check=True).stdout.split()
    v = np.array([float(x) for x in out], dtype=np.float64)
    return v[:n], v[n], v[n + 1:2 * n + 1]


def wind_fields(n, rng):
    """Wind profiles at faces 1..n+1, covering every cell class in the README's scheme summary."""
    half = np.arange(n + 1) < n // 2
    return {
        "uniform_pos": np.full(n + 1, 10.0),
        "uniform_neg": np.full(n + 1, -10.0),
        "zero": np.zeros(n + 1),
        "divergent": np.where(half, -12.0, 12.0),     # outflow both faces at centre
        "convergent": np.where(half, 12.0, -12.0),    # inflow both faces -> EM != 0
        "sheared": 12.0 * np.sin(np.arange(n + 1) * 0.55),
        "max_courant": np.full(n + 1, 0.5 * DX / DT),  # COURAN = 0.5
        "random": rng.uniform(-20.0, 20.0, n + 1),
    }


def tracer_fields(n, rng):
    """Concentration profiles: smooth, discontinuous, extremal, degenerate."""
    cone = np.zeros(n)
    cone[n // 3:n // 3 + 8] = np.cos(np.linspace(-np.pi / 2, np.pi / 2, 8)) ** 2
    step = np.where(np.arange(n) < n // 2, 1.0, 0.1)
    spike = np.full(n, 0.1)
    spike[n // 2] = 5.0                     # isolated local max -> IMXMN widening
    notch = np.full(n, 1.0)
    notch[n // 2] = 1e-9                    # isolated local min
    return {
        "cone": cone,
        "smooth": 1.0 + 0.5 * np.sin(np.arange(n) * 0.7),
        "step": step,
        "spike": spike,
        "notch": notch,
        "constant": np.full(n, 2.5),        # must be preserved exactly
        "zero": np.zeros(n),
        "sawtooth": np.abs(((np.arange(n) % 6) - 3) / 3.0) + 0.05,
        "random": rng.uniform(0.0, 3.0, n),
    }


def main():
    rng = np.random.default_rng(20260919)
    n = 32
    cases = {}
    for mode, tag in ((0, "h"), (1, "v")):
        for wname, u in wind_fields(n, rng).items():
            for qname, q in tracer_fields(n, rng).items():
                # Horizontal: DX0 = DX/XMSF, PS = layer pressure thickness (mb).
                # Vertical:   DZ0 = DP/PSB (dsigma), W = -WB already applied.
                if mode == 0:
                    dx0 = np.full(n, DX) / rng.uniform(0.95, 1.05, n)
                    ps0 = np.full(n, 20.0) * rng.uniform(0.98, 1.02, n)
                    uu = u
                else:
                    # Vertical: DZ0 is a sigma thickness and W a sigma-dot, so
                    # rescale the m/s wind profiles to give comparable Courant
                    # numbers. Bind to a NEW name -- rebinding ``u`` would
                    # rescale it again on every pass of this inner loop and
                    # quietly collapse the vertical winds to zero.
                    dx0 = np.full(n, 1.0 / n) * rng.uniform(0.9, 1.1, n)
                    ps0 = np.full(n, 20.0) * rng.uniform(0.98, 1.02, n)
                    # Scale by dz_min/DX so each profile lands on the SAME
                    # Courant number |w|dt/dz as its horizontal counterpart
                    # |u|dt/dx: uniform_pos -> 0.083, max_courant -> COURAN=0.5.
                    uu = u * dx0.min() / DX
                xps = ps0.copy()
                # "consistent": ps1 == ps0, what the pressure pre-update gives
                # for a non-divergent wind -- the only setting in which a
                # zero-wind no-op is meaningful. "perturbed": ps1 != ps0, which
                # exposes the limiter clipping the mass-conserving dilution
                # (the README explains why ALPHA is needed).
                for pname, ps1 in (("consistent", ps0.copy()),
                                   ("perturbed", ps0 * rng.uniform(0.999, 1.001, n))):
                    qn, em, flux = run(mode, DT, uu, dx0, ps0, ps1, xps, q)
                    key = f"{tag}__{wname}__{qname}__{pname}"
                    cases[key + "__in"] = np.stack(
                        [np.r_[uu[:n]], dx0, ps0, ps1, xps, q])
                    cases[key + "__u_full"] = uu
                    cases[key + "__out"] = np.r_[qn, em, flux]
    out = os.path.join(HERE, "cases.npz")
    np.savez_compressed(out, **cases)
    print(f"wrote {out} with {len(cases) // 3} cases")


if __name__ == "__main__":
    main()
