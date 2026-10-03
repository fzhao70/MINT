"""The JAX Walcek kernels against the C++ reference corpus.

``reference/cases.npz`` is produced by ``reference/build.sh`` +
``reference/gen_cases.py``, which lift ``ADVECT1D`` and ``VADVCT`` verbatim out
of ``REAM/advection.cpp`` and drive them with 288 structured cases. See
the README's Validation section.

Tolerances, and why they are what they are
------------------------------------------
Bit-identical agreement is not achievable and is not the target. The C
evaluates parts of the face interpolation in double before rounding back into
``float`` variables (the literals ``1.``, ``1.5``, ``1.75`` promote the whole
expression), while these kernels stay in the input dtype throughout. So:

* ``q`` is compared with a relative tolerance of a few float32 eps. Measured
  worst case 2.8e-7 (~2.4 eps) on GPU, 1.7e-7 on CPU.
* ``flux`` is a **running sum** of mass-change increments, so its error scale
  is set by those increments -- ``max|q*ps*dx2|`` -- and *not* by
  ``max|flux_ref|``, which is meaningless in the cases where the reference
  cancels to near zero. The bound is one float32 ulp of the increment scale
  per scan step. Measured worst case 0.05 of that bound.
* ``em`` is the difference of two flux-scale quantities and is routinely 7-8
  orders of magnitude smaller than them, i.e. a catastrophic cancellation that
  float32 cannot resolve -- in REAM's own arithmetic just as much as here. It
  gets the same absolute bound as ``flux``, which is the meaningful statement:
  our ``em`` differs from REAM's only by what float32 cannot resolve at the
  flux scale. Measured worst case 0.07 of the bound, and exactly zero in 196
  of the 199 cases where the reference is exactly zero. Note ``EMX/EMY/EMZ``
  are function-local in REAM's ``ADVECT`` and never read, so this diagnostic
  is dead code there (the README's Deviations and Precision sections).

Both platforms are covered: the FMA contraction of the flux increment and the
1-ulp difference in GPU float32 division are described in the README's Precision section.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from mint import advect1d, vadvct

CASES = os.path.join(os.path.dirname(__file__), "..", "reference", "cases.npz")

EPS32 = float(np.finfo(np.float32).eps)
Q_RTOL = 1e-6  # ~8 float32 eps; measured worst case 2.8e-7 on GPU
FLUX_ULP_PER_STEP = 1.0  # measured worst case 0.07 of this bound


def _load():
    if not os.path.exists(CASES):
        return None
    return np.load(CASES)


_Z = _load()
_NAMES = sorted(k[: -len("__out")] for k in _Z.files if k.endswith("__out")) if _Z else []

pytestmark = pytest.mark.skipif(
    _Z is None,
    reason="reference corpus missing; run reference/build.sh then reference/gen_cases.py",
)


def _unpack(name):
    """Inputs exactly as the C saw them (float32), plus its outputs."""
    _, dx0, ps0, ps1, xps, q = np.asarray(_Z[name + "__in"], dtype=np.float32)
    u = np.asarray(_Z[name + "__u_full"], dtype=np.float32)
    out = np.asarray(_Z[name + "__out"], dtype=np.float64)
    n = q.shape[0]
    horizontal = name.startswith("h__")
    return {
        "n": n,
        "u": u,
        "dx0": dx0,
        "ps0": ps0,
        "ps1": ps1,
        "xps": xps,
        "q": q,
        "horizontal": horizontal,
        "q_ref": out[:n],
        "em_ref": out[n],
        "flux_ref": out[n + 1 : n + (n if not horizontal else n - 1) + 1],
    }


def _run(c):
    kernel = advect1d if c["horizontal"] else vadvct
    return kernel(c["q"], c["u"], c["dx0"], c["ps0"], c["ps1"], c["xps"], np.float32(300.0))


def _increment_scale(c):
    """Magnitude of the mass-change increments the flux is a running sum of.

    This is the right error scale for the flux and for ``em``: float32 can
    resolve a sum of ``n`` increments of this size to about
    ``n * eps32 * scale``, no better, regardless of how much the sum itself
    cancels. Horizontal fluxes carry the ``DX2`` area factor and the
    ``*100/9.81`` mass conversion; vertical fluxes are per unit area and
    unscaled (the README's Precision section).
    """
    inc = np.abs(c["q"].astype(np.float64) * c["ps0"].astype(np.float64))
    if c["horizontal"]:
        inc = inc * c["dx0"].astype(np.float64) ** 2 * 100.0 / 9.81
    return float(inc.max())


def _fail(label, got, ref, atol):
    j = int(np.argmax(np.abs(got - ref)))
    return (
        f"{label}: worst at index {j}: got {got.flat[j]!r} ref {ref.flat[j]!r} "
        f"(abs {abs(got.flat[j] - ref.flat[j]):.4e} > atol {atol:.4e})"
    )


def _still_ends_zeroed(c):
    """REAM's fluxes with the one deliberate difference applied: an end face
    whose wind is exactly zero carries exactly zero flux (README, Deviations
    item 5). REAM reports the forward recurrence's remainder there instead --
    round-off when the pressure is consistent with the winds, but the line's
    whole mass mismatch when it is not, which ``ALPHA`` then exports through
    a still face (in the vertical, through the ground). Every other face must
    still match REAM.
    """
    ref = c["flux_ref"].copy()
    u, n = c["u"], c["n"]
    last_face, last_idx = (n - 1, n - 2) if c["horizontal"] else (n, n - 1)
    if np.all(u[1] == 0):
        ref[0] = 0.0
    if np.all(u[last_face] == 0):
        ref[last_idx] = 0.0
    return ref


@pytest.mark.parametrize("name", _NAMES)
def test_kernel_matches_reference(name):
    c = _unpack(name)
    q_new, em, flux = _run(c)
    q_new = np.asarray(q_new, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    em = np.asarray(em, dtype=np.float64)

    assert flux.shape == c["flux_ref"].shape
    assert q_new.shape == c["q_ref"].shape

    # q: relative, with an absolute floor at the field's own scale.
    q_atol = Q_RTOL * max(float(np.abs(c["q_ref"]).max()), 1e-30)
    assert np.allclose(q_new, c["q_ref"], rtol=Q_RTOL, atol=q_atol), _fail(
        f"{name}: q", q_new, c["q_ref"], q_atol
    )

    # flux and em: one float32 ulp of the INCREMENT scale per scan step. An
    # all-zero field gives atol == 0, which correctly demands exactness.
    atol = FLUX_ULP_PER_STEP * c["n"] * EPS32 * _increment_scale(c)
    flux_ref = _still_ends_zeroed(c)
    assert np.allclose(flux, flux_ref, rtol=0.0, atol=atol), _fail(
        f"{name}: flux", flux, flux_ref, atol
    )
    assert abs(float(em) - c["em_ref"]) <= atol, (
        f"{name}: em {float(em)!r} vs ref {c['em_ref']!r} "
        f"(diff {abs(float(em) - c['em_ref']):.4e} > atol {atol:.4e})"
    )


@pytest.mark.parametrize("kind", ["h", "v"])
def test_constant_field_is_exactly_preserved(kind):
    """Zero wind, constant field, ``ps1 == ps0``: the update must be an exact
    no-op and every flux exactly zero.

    This is the test that caught XLA contracting the flux increment
    ``q*ps0 - qn*ps1`` into an FMA, which leaves the first product unrounded
    and turns an exact cancellation into a ~1 ulp-per-cell drift that the
    running sum then accumulates. See ``face_value.mass_change``.
    """
    c = _unpack(f"{kind}__zero__constant__consistent")
    assert np.array_equal(c["ps0"], c["ps1"]), "fixture must have consistent pressure"
    q_new, em, flux = _run(c)
    np.testing.assert_array_equal(np.asarray(q_new), c["q"])
    np.testing.assert_array_equal(np.asarray(flux), np.zeros_like(np.asarray(flux)))
    assert float(em) == 0.0


def test_boundary_cells_are_held_fixed():
    """The horizontal sweep touches neither boundary cell; the vertical holds
    only the top, because the production caller passes ``KE = KDX``
    (``advection.cpp:457,693``).
    """
    c = _unpack("h__random__random__consistent")
    q_new, _, _ = _run(c)
    assert float(q_new[0]) == float(c["q"][0])
    assert float(q_new[-1]) == float(c["q"][-1])

    c = _unpack("v__random__random__consistent")
    q_new, _, _ = _run(c)
    assert float(q_new[0]) == float(c["q"][0])
    assert float(q_new[-1]) != float(c["q"][-1]), "vertical must update the bottom cell"


def test_negative_wind_gradient_sign_is_the_corrected_one():
    """Pin the hand-applied sign fix at ``advection.cpp:121``/``:259``.

    The commented-out original copy-pasted the positive-wind gradient
    ``(Q0(I+1) - Q0(I-1))`` into the negative-wind branch; the live line uses
    ``(Q0(I-1) - Q0(I+1))``. Under a uniform negative wind on a monotone ramp
    the two differ, so a silent revert would fail here. See the README's Deviations section
    and the ``face_value`` module docstring.
    """
    c = _unpack("h__uniform_neg__step__consistent")
    q_new, _, _ = _run(c)
    # Reference agreement already covers the value; assert the sign convention
    # by construction: with the wrong sign the upwind/downwind roles swap and
    # the face value leaves the bracket of (q_c, q_downwind), which the limiter
    # would then clip differently. Compare against the C directly.
    np.testing.assert_allclose(
        np.asarray(q_new, dtype=np.float64),
        c["q_ref"],
        rtol=Q_RTOL,
        atol=Q_RTOL * float(np.abs(c["q_ref"]).max()),
    )


def test_batching_is_independent():
    """A stack of different lines must reproduce each line solved alone,
    bit for bit. This is the property the 3-D driver relies on.
    """
    names = [n for n in _NAMES if n.startswith("h__")][:5]
    singles = [_unpack(n) for n in names]
    ref = [_run(c) for c in singles]

    def stack(key):
        return np.stack([c[key] for c in singles], axis=-1)

    q_b, em_b, flux_b = advect1d(
        stack("q"),
        stack("u"),
        stack("dx0"),
        stack("ps0"),
        stack("ps1"),
        stack("xps"),
        np.float32(300.0),
    )
    for k, (q_s, em_s, flux_s) in enumerate(ref):
        np.testing.assert_array_equal(np.asarray(q_b[:, k]), np.asarray(q_s))
        np.testing.assert_array_equal(np.asarray(em_b[k]), np.asarray(em_s))
        np.testing.assert_array_equal(np.asarray(flux_b[:, k]), np.asarray(flux_s))


@pytest.mark.parametrize("kernel_name", ["h", "v"])
def test_jit_and_reverse_mode_work(kernel_name):
    """Gradients depend on these kernels being differentiable; check now, cheaply,
    that reverse mode goes through both scans and the optimization barrier.
    """
    import jax
    import jax.numpy as jnp

    c = _unpack(f"{kernel_name}__sheared__smooth__consistent")
    kernel = advect1d if c["horizontal"] else vadvct
    args = tuple(
        jnp.asarray(c[k], dtype=jnp.float64) for k in ("q", "u", "dx0", "ps0", "ps1", "xps")
    )

    jitted = jax.jit(lambda *a: kernel(*a, 300.0)[0])
    np.testing.assert_array_equal(np.asarray(jitted(*args)), np.asarray(kernel(*args, 300.0)[0]))

    def total_mass(q):
        qn, _, _ = kernel(q, *args[1:], 300.0)
        return jnp.sum(qn * args[4])

    g = np.asarray(jax.grad(total_mass)(args[0]))
    assert np.all(np.isfinite(g)), "gradient has non-finite entries"
    assert np.any(g != 0.0), "gradient is identically zero"
