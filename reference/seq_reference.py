"""Literal sequential transcription of REAM's Walcek kernels in numpy float32.

This is a **debugging oracle**, not part of the package. The authoritative
reference is the C++ in ``ref_walcek.cpp``, lifted verbatim from
``REAM/advection.cpp``; this module is the same algorithm written as plain
scalar Python loops, 1-based to match the Fortran-descended indexing, with
every intermediate rounded through ``np.float32`` at the same points the C
assigns to a ``float`` variable.

Why it exists: the JAX kernels are two batched ``lax.scan``s whose
correctness argument rests on a non-obvious decomposition of the C's control
flow (the README's scheme summary). When they disagree with the C, the useful question
is "is the decomposition wrong, or is this float32 noise?", and that needs an
implementation that shares the C's *operation order* while being steppable in
Python. This oracle is what isolated the XLA FMA contraction of the flux
increment (the README's Precision section): it reproduced the C's ``EM`` bit for bit,
which located the discrepancy in the JAX arithmetic rather than in the
index bookkeeping.

Keep it in step with ``ref_walcek.cpp``. ``tests/test_seq_reference.py``
asserts it against the same corpus, so drift shows up immediately.
"""

from __future__ import annotations

import numpy as np

f = np.float32

__all__ = ["advect1d_seq", "vadvct_seq"]


def _ones(a):
    """Prepend a dummy element so Python indices match the C's 1-based ones."""
    return np.concatenate([[f(0)], np.asarray(a, dtype=np.float32)]).astype(np.float32)


def advect1d_seq(dtin, q0, u, dx0, ps0, ps1, xps):
    """``ADVECT1D`` (``advection.cpp:3``). All arrays 1-based via :func:`_ones`.

    Returns ``(q, em, flux)`` with the same 1-based padding.
    """
    idx = len(q0) - 1
    idm, idp = idx - 1, idx + 1
    q0 = np.array(q0, dtype=np.float32)
    qn = np.zeros(idx + 2, np.float32)
    flux = np.zeros(idx + 2, np.float32)
    vcmax = np.zeros(idx + 2, np.float32)
    vcmin = np.zeros(idx + 2, np.float32)
    imxmn = np.zeros(idp + 2, bool)
    dx2 = np.zeros(idx + 2, np.float32)
    em = f(0.0)

    for i in range(1, idx + 1):
        dx2[i] = f(dx0[i] * dx0[i])

    for i in range(2, idm + 1):
        imxmn[i] = q0[i] >= max(q0[i - 1], q0[i + 1]) or q0[i] <= min(q0[i - 1], q0[i + 1])
        ck1 = ck2 = q0[i]
        if u[i + 1] < 0:
            ck1 = q0[i + 1]
        if u[i] >= 0:
            ck2 = q0[i - 1]
        vcmax[i] = max(q0[i], max(ck1, ck2))
        vcmin[i] = min(q0[i], min(ck1, ck2))

    if u[2] >= 0:
        flux[1] = f(q0[1] * u[2] * dtin * xps[1] * dx0[1])
    for i in range(2, idm + 1):
        if u[i + 1] < 0:
            continue
        if u[i] < 0:
            flux[i] = f(q0[i] * u[i + 1] * dtin * xps[i] * dx0[i])
        else:
            x1 = f(dtin * u[i + 1] / dx0[i])
            x1n = f((1.0 - x1) * (q0[i + 1] - q0[i - 1]) / 4)
            cf = f(q0[i] + x1n)
            if imxmn[i - 1]:
                cf = f(q0[i] + max(1.5, 1.2 + 0.6 * x1) * x1n)
            if imxmn[i + 1]:
                cf = f(q0[i] + (1.75 - 0.45 * x1) * x1n)
            cf1 = f(min(max(cf, min(q0[i], q0[i + 1])), max(q0[i], q0[i + 1])))
            qn[i] = f(
                max(
                    vcmin[i],
                    min(
                        vcmax[i],
                        f(f(q0[i] * ps0[i] - f(f(x1 * cf1) * xps[i])) / ps1[i])
                        + f(flux[i - 1] / f(ps1[i] * dx2[i])),
                    ),
                )
            )
            flux[i] = f(f(f(q0[i] * ps0[i] - qn[i] * ps1[i]) * dx2[i]) + flux[i - 1])

    if u[idx] < 0:
        flux[idm] = f(q0[idx] * u[idx] * dtin * xps[idx] * dx0[idx])
    for i in range(idm, 1, -1):
        if u[i] >= 0:
            if u[i + 1] < 0:  # convergence cell
                qn[i] = f(
                    max(
                        vcmin[i],
                        min(
                            vcmax[i],
                            f(
                                f(q0[i] * ps0[i] / ps1[i])
                                + f(f(-flux[i] + flux[i - 1]) / f(ps1[i] * dx2[i]))
                            ),
                        ),
                    )
                )
                ax = f(flux[i - 1] - flux[i])
                bx = f(f(qn[i] * ps1[i] - q0[i] * ps0[i]) * dx2[i])
                em = f(em + (bx - ax) * 100.0 / 9.81)
        else:
            x1 = f(dtin * abs(u[i]) / dx0[i])
            x1n = f((1.0 - x1) * (-q0[i + 1] + q0[i - 1]) / 4)
            cf = f(q0[i] + x1n)
            if imxmn[i + 1]:
                cf = f(q0[i] + max(1.5, 1.2 + 0.6 * x1) * x1n)
            if imxmn[i - 1]:
                cf = f(q0[i] + (1.75 - 0.45 * x1) * x1n)
            cf1 = f(min(max(cf, min(q0[i], q0[i - 1])), max(q0[i], q0[i - 1])))
            if u[i + 1] >= 0:
                cf1 = q0[i]  # outflow-only cell
            qn[i] = f(
                max(
                    vcmin[i],
                    min(
                        vcmax[i],
                        f(f(q0[i] * ps0[i] - f(f(x1 * cf1) * xps[i])) / ps1[i])
                        - f(flux[i] / f(ps1[i] * dx2[i])),
                    ),
                )
            )
            flux[i - 1] = f(f(f(qn[i] * ps1[i] - q0[i] * ps0[i]) * dx2[i]) + flux[i])

    for i in range(2, idm + 1):
        q0[i] = qn[i]
    for i in range(1, idm + 1):
        flux[i] = f(f(flux[i] * 100) / 9.81)
    return q0, em, flux


def vadvct_seq(dtin, q, w, dz0, ps0, ps1, zps, kbx=2):
    """``VADVCT`` (``advection.cpp:145``), with the production ``KE = KDX``.

    Note the differences from :func:`advect1d_seq`: no ``DX2`` factor, the flux
    term inside the division by ``PS1``, a fake zero layer at ``KDP``, the
    strict ``> 0`` on the upward seed, no downward seed, and no ``*100/9.81``.
    """
    kdx = len(q) - 1
    kdp, ke = kdx + 1, kdx  # production caller passes KE = KDX (advection.cpp:457)
    q = np.array(q, dtype=np.float32)
    q0 = np.zeros(kdp + 2, np.float32)
    qn = np.zeros(kdx + 2, np.float32)
    flux = np.zeros(kdx + 2, np.float32)
    vcmax = np.zeros(kdx + 2, np.float32)
    vcmin = np.zeros(kdx + 2, np.float32)
    imxmn = np.zeros(kdp + 2, bool)
    em = f(0.0)

    for i in range(1, kdx + 1):
        q0[i] = q[i]
    q0[kdp] = f(0.0)  # faked lower boundary layer

    for i in range(kbx, ke + 1):
        imxmn[i] = q0[i] >= max(q0[i - 1], q0[i + 1]) or q0[i] <= min(q0[i - 1], q0[i + 1])
        ck1 = ck2 = q0[i]
        if w[i + 1] < 0:
            ck1 = q0[i + 1]
        if w[i] >= 0:
            ck2 = q0[i - 1]
        vcmax[i] = max(q0[i], max(ck1, ck2))
        vcmin[i] = min(q0[i], min(ck1, ck2))

    if w[kbx] > 0:
        flux[kbx - 1] = f(q0[kbx - 1] * w[kbx] * dtin * zps[kbx - 1] / dz0[kbx - 1])
    for i in range(kbx, ke + 1):
        if w[i + 1] < 0:
            continue
        if w[i] < 0:
            flux[i] = f(q0[i] * w[i + 1] * dtin * zps[i] / dz0[i])
        else:
            x1 = f(dtin * w[i + 1] / dz0[i])
            x1n = f((1.0 - x1) * (q0[i + 1] - q0[i - 1]) / 4.0)
            cf = f(q0[i] + x1n)
            if imxmn[i - 1]:
                cf = f(q0[i] + max(1.5, 1.2 + 0.6 * x1) * x1n)
            if imxmn[i + 1]:
                cf = f(q0[i] + (1.75 - 0.45 * x1) * x1n)
            cf1 = f(min(max(cf, min(q0[i], q0[i + 1])), max(q0[i], q0[i + 1])))
            qn[i] = f(
                max(
                    vcmin[i],
                    min(
                        vcmax[i],
                        f(f(q0[i] * ps0[i] - f(f(x1 * cf1) * zps[i]) + flux[i - 1]) / ps1[i]),
                    ),
                )
            )
            flux[i] = f(f(q0[i] * ps0[i] - qn[i] * ps1[i]) + flux[i - 1])

    for i in range(ke, kbx - 1, -1):
        if w[i] >= 0:
            if w[i + 1] < 0:  # convergence cell
                qn[i] = f(
                    max(
                        vcmin[i],
                        min(vcmax[i], f(f(q0[i] * ps0[i] - flux[i] + flux[i - 1]) / ps1[i])),
                    )
                )
                ax = f(flux[i - 1] - flux[i])
                bx = f(qn[i] * ps1[i] - q0[i] * ps0[i])
                em = f(em + bx - ax)
        else:
            x1 = f(dtin * abs(w[i]) / dz0[i])
            x1n = f((1.0 - x1) * (-q0[i + 1] + q0[i - 1]) / 4)
            cf = f(q0[i] + x1n)
            if imxmn[i + 1]:
                cf = f(q0[i] + max(1.5, 1.2 + 0.6 * x1) * x1n)
            if imxmn[i - 1]:
                cf = f(q0[i] + (1.75 - 0.45 * x1) * x1n)
            cf1 = f(min(max(cf, min(q0[i], q0[i - 1])), max(q0[i], q0[i - 1])))
            if w[i + 1] >= 0:
                cf1 = q0[i]  # outflow-only cell
            qn[i] = f(
                max(
                    vcmin[i],
                    min(
                        vcmax[i], f(f(q0[i] * ps0[i] - flux[i] - f(f(x1 * cf1) * zps[i])) / ps1[i])
                    ),
                )
            )
            flux[i - 1] = f(f(qn[i] * ps1[i] - q0[i] * ps0[i]) + flux[i])

    for i in range(kbx, ke + 1):
        q[i] = qn[i]
    return q, em, flux


def run_case(horizontal, dtin, q, u, geom, ps0, ps1, ups):
    """Run one kernel on zero-based arrays, as the corpus stores them.

    ``geom`` is ``DX0`` horizontally and ``DZ0`` vertically; ``ups`` is
    ``XPSx``/``ZPS``. ``u`` carries ``n+1`` face values. Returns zero-based
    ``(q, em, flux)``, with ``flux`` of length ``n-1`` horizontally and ``n``
    vertically, matching the kernels in :mod:`mint.advection`.
    """
    n = len(q)
    kernel = advect1d_seq if horizontal else vadvct_seq
    q_out, em, flux = kernel(
        f(dtin), _ones(q), _ones(u), _ones(geom), _ones(ps0), _ones(ps1), _ones(ups)
    )
    nf = n - 1 if horizontal else n
    return q_out[1 : n + 1], em, flux[1 : nf + 1]
