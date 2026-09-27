#!/bin/bash
# Build the standalone Walcek reference from the REAM C++ source.
#
# ADVECT1D and VADVCT take every input as an explicit argument and touch no
# model globals except the pow2 macro (ream.h:68), and seam.h includes nothing
# but the standard library -- so both kernels lift verbatim into one TU.
#
# Built with -ffp-contract=off for a well-defined IEEE-ordered reference.
# REAM production uses -O3 -march=native, which permits FMA contraction, so
# bit-identical agreement with XLA is not achievable either way; the
# acceptance threshold is float32 round-off (~1e-6 rel).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REAM="${REAM_SRC:-$HERE/../../REAM}"

[ -f "$REAM/advection.cpp" ] || { echo "REAM source not found at $REAM" >&2; exit 1; }

# Line ranges as of the REAM commit surveyed 2026-09-19. Verify before trusting.
sed -n '3,143p'   "$REAM/advection.cpp" | sed 's/_REAM:://' > "$HERE/body_advect1d.inc"
sed -n '145,279p' "$REAM/advection.cpp" | sed 's/_REAM:://' > "$HERE/body_vadvct.inc"
grep -q '^void ADVECT1D' "$HERE/body_advect1d.inc" || { echo "ADVECT1D extraction drifted" >&2; exit 1; }
grep -q '^void VADVCT'   "$HERE/body_vadvct.inc"   || { echo "VADVCT extraction drifted"   >&2; exit 1; }
cp "$REAM/seam.h" "$HERE/seam.h"

g++ -O2 -ffp-contract=off -std=gnu++0x -Wno-unused-result \
    -I"$HERE" -o "$HERE/ref_walcek" "$HERE/ref_walcek.cpp"
echo "built $HERE/ref_walcek"

# --- T4: implicit Kz diffusion. TDIFFU_1D calls TRI_SOLVER; both are
# argument-only, so the pair lifts the same way.
sed -n '324,361p' "$REAM/emissions.cpp" | sed 's/_REAM:://' > "$HERE/body_tri_solver.inc"
sed -n  '55,150p' "$REAM/mint.cpp"      | sed 's/_REAM:://' > "$HERE/body_tdiffu1d.inc"
grep -q '^void TRI_SOLVER' "$HERE/body_tri_solver.inc" || { echo "TRI_SOLVER extraction drifted" >&2; exit 1; }
grep -q '^void TDIFFU_1D'  "$HERE/body_tdiffu1d.inc"   || { echo "TDIFFU_1D extraction drifted"  >&2; exit 1; }

g++ -O2 -ffp-contract=off -std=gnu++0x -Wno-unused-result \
    -I"$HERE" -o "$HERE/ref_tdiffu" "$HERE/ref_tdiffu.cpp"
echo "built $HERE/ref_tdiffu"
