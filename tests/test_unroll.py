"""``unroll`` (the ``lax.scan`` unroll factor of the sequential sweeps) against ``unroll=1``.

The 1-D sweeps are launch-bound on a GPU, so the GPU default ``unroll=9``
(``SCAN_UNROLL``; the 35-row tridiagonal solve is unrolled completely) cuts their kernel
launches: on the full 169x113x35 domain a dyn substep (249 tracers, chunk 32) goes from
1.15 s to 0.63 s, with bit-identical output (measured after 1 and 6 substeps, every species,
for 2, 3, 5, 6, 7, 9, 10, 12, 16 and the full tridiagonal unroll; 4, 8 and 24+ are not). On the
CPU backend the default is 1: nothing is launch-bound there, and XLA's CPU
backend contracts multiply-adds across unrolled iterations, which breaks the exact
constant-field preservation ``test_walcek_reference`` pins. The tests below pin that an
explicit ``unroll`` leaves every kernel's results unchanged to float64 ~1e-13 / float32 a few
eps (on the CPU, where the bit-identical GPU measurement does not carry over), at the
default factor and at ones that do not divide the line length.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_driver import case

import mint
from mint import advect1d, vadvct
from mint.advection import SCAN_UNROLL, default_unroll
from mint.diffusion import DiffusionMet, tri_solve, vertical_diffusion

DT = 300.0


def test_default_unroll_is_nine_on_accelerators_and_one_on_cpu():
    assert SCAN_UNROLL == 9
    assert default_unroll() == (1 if jax.default_backend() == "cpu" else 9)


def test_default_tridiag_unroll_is_the_whole_column_up_to_the_limit():
    from mint.advection import TRIDIAG_FULL_UNROLL_MAX, default_tridiag_unroll

    if jax.default_backend() == "cpu":
        assert default_tridiag_unroll(35) == default_tridiag_unroll(500) == 1
    else:
        assert default_tridiag_unroll(35) == 35
        assert default_tridiag_unroll(TRIDIAG_FULL_UNROLL_MAX) == TRIDIAG_FULL_UNROLL_MAX
        assert default_tridiag_unroll(TRIDIAG_FULL_UNROLL_MAX + 1) == SCAN_UNROLL


def _rel(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float((np.abs(x - y) / np.maximum(np.abs(y), 1e-30)).max())


def _line(rng, n, f, vertical):
    a, b, nt = 5, 4, 3
    q = jnp.asarray(rng.uniform(0.1, 2, (n, a, b, nt)), f)
    ps0 = jnp.asarray(rng.uniform(5, 50, (n, a, b, 1)), f)
    ps1 = ps0 * jnp.asarray(rng.uniform(0.97, 1.03, (n, a, b, 1)), f)
    xps = jnp.asarray(rng.uniform(5, 50, (n, a, b, 1)), f)
    if vertical:
        w = jnp.asarray(rng.normal(0, 0.05, (n + 1, a, b, 1)), f).at[n].set(0)
        return q, w, jnp.asarray(rng.uniform(0.02, 0.2, (n, a, b, 1)), f), ps0, ps1, xps
    u = jnp.asarray(rng.normal(0, 15, (n + 1, a, b, 1)), f)
    return q, u, jnp.asarray(rng.uniform(3e4, 4e4, (n, a, 1, 1)), f), ps0, ps1, xps


@pytest.mark.parametrize("unroll", [2, 3, 7, 9])
@pytest.mark.parametrize("return_flux", [True, False])
@pytest.mark.parametrize("kind", ["h", "v"])
def test_kernels_unrolled_equal_unrolled_once(kind, return_flux, unroll):
    rng = np.random.default_rng(4)
    fn = advect1d if kind == "h" else vadvct
    for f in (jnp.float32, jnp.float64):
        args = _line(rng, 15, f, kind == "v") + (f(300.0),)
        ref = jax.jit(lambda *a: fn(*a, return_flux=return_flux, unroll=1))(*args)
        new = jax.jit(lambda *a: fn(*a, return_flux=return_flux, unroll=unroll))(*args)
        tol = 1e-13 if f == jnp.float64 else 3e-6
        assert _rel(new[0], ref[0]) < tol  # updated field
        # the fluxes ALPHA reads are running sums that can cancel to ~0 at a face: bound the
        # difference by the largest flux on the line
        fr = np.stack([np.asarray(x) for x in jax.tree_util.tree_leaves(ref[2])])
        fn_ = np.stack([np.asarray(x) for x in jax.tree_util.tree_leaves(new[2])])
        assert float(np.abs(fr - fn_).max()) <= tol * float(np.abs(fr).max())


@pytest.mark.parametrize("unroll", [2, 5, 13])
def test_tridiagonal_solve_and_vertical_diffusion_unrolled_equal(unroll):
    rng = np.random.default_rng(6)
    n = 13
    above = jnp.asarray(-rng.uniform(0, 1, (n - 1, 4, 3, 1)))
    below = jnp.asarray(-rng.uniform(0, 1, (n - 1, 4, 3, 1)))
    diag = jnp.asarray(rng.uniform(2, 4, (n, 4, 3, 1)))
    rhs = jnp.asarray(rng.uniform(0, 1, (n, 4, 3, 5)))
    a = jax.jit(lambda *x: tri_solve(*x, unroll=1))(above, below, diag, rhs)
    b = jax.jit(lambda *x: tri_solve(*x, unroll=unroll))(above, below, diag, rhs)
    assert _rel(b, a) < 1e-13

    nx, ny, nz, nt = 5, 4, 12, 3
    q = jnp.asarray(rng.uniform(1e-9, 1e-7, (nx, ny, nz, nt)))
    met = DiffusionMet(
        dzq=jnp.asarray(rng.uniform(50, 800, (nx, ny, nz))),
        xzb=jnp.asarray(rng.uniform(0, 80, (nx, ny, nz))),
        den=jnp.asarray(rng.uniform(1e24, 2.5e25, (nx, ny, nz))),
    )

    def f(u):
        return jax.jit(
            lambda qq: vertical_diffusion(
                qq, met, DT, tendency_dtype=jnp.float64, keep_from=3, unroll=u
            )
        )(q)

    (t1, m1), (t2, m2) = f(1), f(unroll)
    # the tendency is a difference of nearly equal mixing ratios, so bound it in absolute
    # terms: its change over the step relative to the mixing ratio itself (float32 solve)
    assert float(jnp.abs(t2 - t1).max()) * DT <= 5e-6 * float(jnp.abs(q).max())
    assert float(jnp.abs(m2 - m1).max()) <= 1e-6


@pytest.mark.parametrize("unroll", [2, 4])
def test_whole_step_unrolled_equal(unroll):
    grid, met, q, topk = case()

    def run(u):
        return jax.jit(lambda qq: mint.mint(qq, met, grid, DT, topk=topk, unroll=u))(q)

    a, _ = run(1)
    b, _ = run(unroll)
    assert _rel(b, a) < 5e-6
    # mass is conserved to the same level either way
    assert abs(float(jnp.sum(b)) - float(jnp.sum(a))) <= 1e-9 * abs(float(jnp.sum(a)))
