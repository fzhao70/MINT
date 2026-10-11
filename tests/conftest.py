"""``pytest tests --extremum-width 0.25`` runs the whole suite with the gradual near-extremum
rule (``extremum_width``) as the kernels' default, to see which properties hold under it. The
tests that pin REAM's own numbers (the reference and oracle files, the coefficient precedence)
are expected to fail then; everything that states a property should pass.

The compiled code of a test module is dropped when the module is done. XLA's CPU backend keeps
the machine code of every compiled function in one region of the process, and a full run of
this suite fills it: past about 790 tests the next large compile fails with ``LLVM compilation
error: Cannot allocate memory`` (``Failed to materialize symbols``) at 5 GB of resident
memory, and the process aborts a few compiles later.
"""

import gc

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def _free_compiled_code():
    yield
    jax.clear_caches()
    gc.collect()


def pytest_addoption(parser):
    parser.addoption(
        "--extremum-width",
        type=float,
        default=None,
        help="run with the gradual near-extremum rule of this width as the default",
    )


@pytest.fixture(autouse=True, scope="session")
def _default_extremum_width(request):
    width = request.config.getoption("--extremum-width")
    if width is None:
        yield
        return
    from mint.advection import face_value, walcek_h, walcek_v

    def flags(q, first, last, w=None):
        return face_value.extremum_flags(q, first, last, width if w is None else w)

    saved = walcek_h.extremum_flags, walcek_v.extremum_flags
    walcek_h.extremum_flags = walcek_v.extremum_flags = flags
    yield
    walcek_h.extremum_flags, walcek_v.extremum_flags = saved
