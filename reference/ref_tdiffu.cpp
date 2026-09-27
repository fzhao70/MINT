// Standalone reference driver for REAM's implicit Kz vertical diffusion.
// TRI_SOLVER (emissions.cpp:324-361) and TDIFFU_1D (mint.cpp:55-150) are
// lifted verbatim with the _REAM:: qualifier stripped; both take every input
// as an explicit argument and seam.h is header-only, so nothing else from the
// model is needed. Everything here is double, as in REAM (dvec1).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include "seam.h"

#include "body_tri_solver.inc"
#include "body_tdiffu1d.inc"

// stdin  : kdim nstep timetotal   then layerh[kdim], kz1d[kdim], cinit[kdim]
// stdout : cfinal(1..kdim), one "%.17g" per line
int main() {
    long int kdim, nstep;
    double timetotal;
    if (scanf("%ld %ld %lf", &kdim, &nstep, &timetotal) != 3) return 1;

    dvec1 layerh(kdim), kz1d(kdim), cinit(kdim), cfinal(kdim);
    for (long int k = 1; k <= kdim; k++) { double v; if (scanf("%lf", &v) != 1) return 1; layerh(k) = v; }
    for (long int k = 1; k <= kdim; k++) { double v; if (scanf("%lf", &v) != 1) return 1; kz1d(k)   = v; }
    for (long int k = 1; k <= kdim; k++) { double v; if (scanf("%lf", &v) != 1) return 1; cinit(k)  = v; }

    TDIFFU_1D(timetotal, nstep, kdim, layerh, kz1d, cinit, cfinal, 1, 1);

    for (long int k = 1; k <= kdim; k++) printf("%.17g\n", cfinal(k));
    return 0;
}
