"""Generate the Kz-diffusion reference corpus by driving reference/ref_tdiffu.

Writes diffu_cases.npz with, per case, the float64 inputs and the C++
``TDIFFU_1D`` output. The JAX kernels are asserted against this.
Fixed seed: the corpus must be reproducible and diffable.

Layer ordering follows REAM: index 0 is the model TOP, index kdim-1 the
surface, because fields are flipped on read (``read_wrf.cpp``, ``KLIP``).
``kz[k]`` is the diffusivity at the interface between layers ``k`` and
``k+1``, so ``kz[kdim-1]`` is never read.
"""

import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "ref_tdiffu")
KDIM = 30
DT = 300.0  # REAM's transport step


def run(kdim, nstep, timetotal, layerh, kz, cinit):
    toks = [f"{kdim} {nstep} {timetotal!r}"]
    toks += [f"{v:.17g}" for a in (layerh, kz, cinit) for v in a]
    out = subprocess.run([EXE], input="\n".join(toks), capture_output=True,
                         text=True, check=True).stdout.split()
    return np.array([float(x) for x in out], dtype=np.float64)


def layer_thicknesses(kdim, rng):
    """REAM-like ``DZQ``: a thin surface layer growing to a thick top layer."""
    # geometric from ~1500 m at the top down to ~40 m at the surface
    h = np.geomspace(1500.0, 40.0, kdim)
    return h * rng.uniform(0.95, 1.05, kdim)


def kz_profiles(kdim, rng):
    """REAM-like ``XZB`` in m2/s: large in the PBL, small aloft."""
    k = np.arange(kdim)
    pbl = 120.0 / (1.0 + np.exp(-(k - (kdim - 6)) * 1.2))  # ramps up near surface
    return {
        "zero": np.zeros(kdim),
        "constant": np.full(kdim, 10.0),
        "pbl": pbl,
        "pbl_noisy": pbl * rng.uniform(0.5, 1.5, kdim),
        # one active interface only: isolates a single coupling coefficient
        "single_interface": np.where(k == kdim - 3, 50.0, 0.0),
        # far beyond explicit stability, which backward Euler must survive
        "extreme": np.full(kdim, 5.0e4),
        "random": rng.uniform(0.0, 80.0, kdim),
    }


def conc_profiles(kdim, rng):
    """Initial concentrations. The solve is linear in these, so the shapes
    matter and the absolute scale does not; one case carries a realistic
    molec/m3 magnitude anyway to check nothing overflows."""
    k = np.arange(kdim, dtype=np.float64)
    surface_spike = np.zeros(kdim)
    surface_spike[-1] = 1.0
    top_spike = np.zeros(kdim)
    top_spike[0] = 1.0
    return {
        "constant": np.ones(kdim),
        "zero": np.zeros(kdim),
        "surface_spike": surface_spike,
        "top_spike": top_spike,
        "linear": 1.0 + k / kdim,
        "step": np.where(k > kdim // 2, 1.0, 0.1),
        "sawtooth": np.abs(((k % 6) - 3) / 3.0) + 0.05,
        "random": rng.uniform(0.0, 3.0, kdim),
        "realistic_magnitude": 2.5e19 * (1.0 + k / kdim),
    }


def main():
    rng = np.random.default_rng(20260920)
    cases = {}
    for nstep in (1, 3, 10):  # 3 is REAM's TDIFFU_ZYZ value
        layerh = layer_thicknesses(KDIM, rng)
        for kname, kz in kz_profiles(KDIM, rng).items():
            for cname, cinit in conc_profiles(KDIM, rng).items():
                cfinal = run(KDIM, nstep, DT, layerh, kz, cinit)
                key = f"n{nstep}__{kname}__{cname}"
                cases[key + "__in"] = np.stack([layerh, kz, cinit])
                cases[key + "__out"] = cfinal
    out = os.path.join(HERE, "diffu_cases.npz")
    np.savez_compressed(out, **cases)
    print(f"wrote {out} with {len(cases) // 2} cases")


if __name__ == "__main__":
    main()
