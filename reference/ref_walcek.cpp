// Standalone reference driver for REAM's Walcek (2000) 1-D advection kernels.
// The two kernels are lifted verbatim from REAM/advection.cpp (ADVECT1D lines
// 3-143, VADVCT lines 145-279) with the _REAM:: qualifier stripped; seam.h is
// header-only, so nothing else from the model is needed.
#include <cmath>
#include <cstdio>
#include <algorithm>
#include "seam.h"

#define pow2(x) ((x)*(x))   // as in ream.h:68

#include "body_advect1d.inc"
#include "body_vadvct.inc"

// stdin  : mode(0=horizontal,1=vertical) n dt  then arrays, one number per token
// stdout : "%.9e" for q(1..n), then EM, then flux
int main() {
    long int mode, n;
    float dt;
    if (scanf("%ld %ld %g", &mode, &n, &dt) != 3) return 1;

    const long int IDX = n, IDM = n - 1, IDP = n + 1;
    fvec1 U(IDP), DX0(IDX), PS0(IDX), PS1(IDX), XPS(IDX), Q(IDX), FLUX(IDX);
    float EM = 0.0;

    for (long int i = 1; i <= IDP; i++) { double v; scanf("%lf", &v); U(i)   = (float)v; }
    for (long int i = 1; i <= IDX; i++) { double v; scanf("%lf", &v); DX0(i) = (float)v; }
    for (long int i = 1; i <= IDX; i++) { double v; scanf("%lf", &v); PS0(i) = (float)v; }
    for (long int i = 1; i <= IDX; i++) { double v; scanf("%lf", &v); PS1(i) = (float)v; }
    for (long int i = 1; i <= IDX; i++) { double v; scanf("%lf", &v); XPS(i) = (float)v; }
    for (long int i = 1; i <= IDX; i++) { double v; scanf("%lf", &v); Q(i)   = (float)v; }

    if (mode == 0) {
        ADVECT1D(dt, IDM, IDX, IDP, U, DX0, PS0, PS1, XPS, Q, EM, FLUX);
    } else {
        // ADVECT calls VADVCT(dt, KB1=2, KE=KX, KM, KX, KP, ...) with KE = KX
        // (advection.cpp:457,693), i.e. KE == KDX: the sweep covers every layer
        // down to the surface and uses the fake zero-concentration layer at
        // KDP as the lower boundary.
        VADVCT(dt, 2, IDX, IDM, IDX, IDP, U, DX0, PS0, PS1, XPS, Q, EM, FLUX);
    }

    for (long int i = 1; i <= IDX; i++) printf("%.9e\n", (double)Q(i));
    printf("%.9e\n", (double)EM);
    for (long int i = 1; i <= IDX; i++) printf("%.9e\n", (double)FLUX(i));
    return 0;
}
