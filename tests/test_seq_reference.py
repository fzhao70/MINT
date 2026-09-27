"""Keep ``reference/seq_reference.py`` honest against the C++ corpus.

The sequential numpy oracle shares the C's operation order, so it should match
the C++ far more tightly than the JAX kernels do -- it differs only where the C
promotes a subexpression to double. If this drifts, the oracle has stopped
being a usable debugging tool. See its module docstring.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

REFERENCE = os.path.join(os.path.dirname(__file__), "..", "reference")
CASES = os.path.join(REFERENCE, "cases.npz")
sys.path.insert(0, os.path.abspath(REFERENCE))

_Z = np.load(CASES) if os.path.exists(CASES) else None
_NAMES = sorted(k[: -len("__out")] for k in _Z.files if k.endswith("__out")) if _Z else []

pytestmark = pytest.mark.skipif(_Z is None, reason="reference corpus missing")


@pytest.mark.parametrize("name", _NAMES)
def test_seq_oracle_matches_cpp(name):
    from seq_reference import run_case

    _, geom, ps0, ps1, ups, q = np.asarray(_Z[name + "__in"], dtype=np.float32)
    u = np.asarray(_Z[name + "__u_full"], dtype=np.float32)
    out = np.asarray(_Z[name + "__out"], dtype=np.float64)
    n = q.shape[0]
    horizontal = name.startswith("h__")
    nf = n - 1 if horizontal else n

    q_out, em, flux = run_case(horizontal, 300.0, q, u, geom, ps0, ps1, ups)

    q_ref, em_ref, flux_ref = out[:n], out[n], out[n + 1 : n + 1 + nf]
    q_scale = max(float(np.abs(q_ref).max()), 1e-30)
    f_scale = max(float(np.abs(flux_ref).max()), 1e-30)

    # Same operation order as the C, so these are tight: only the C's
    # double-promoted subexpressions differ.
    np.testing.assert_allclose(
        np.asarray(q_out, dtype=np.float64), q_ref, rtol=1e-6, atol=1e-6 * q_scale
    )
    np.testing.assert_allclose(
        np.asarray(flux, dtype=np.float64), flux_ref, rtol=1e-6, atol=1e-6 * f_scale
    )
    assert abs(float(em) - em_ref) <= 1e-6 * f_scale
