/*
 * N-phase mesoscale reaction kMC for Ba-Ti-O (generalises rxca.c). Phases are ordered by x = Ba/(Ba+Ti):
 * index 0 = BaO (x=1), index P-1 = TiO2 (x=0), intermediates in between. Per-cation energies E[p] (MLIP) and volumes.
 * Reaction rule: two touching voxels of phases a, b (x_a > x_b) can form any phase r with x_b < x_r < x_a; the driving
 * force per cation is dg = E[r] - lever(E[a], E[b]; x_r), converted to per atom with atoms_per_cation[r].
 * Events per voxel c (phase a), for each touching voxel of phase b != a with candidates r:
 *   nucleation of r in c (only if c is not adjacent to r already): J0 exp(-dG*_r(a,b)/kT) * A_face,
 *        dG* = 16 pi gamma_r^3 / (3 dg_v^2), dg_v = -dg / V_cation[r];
 *   growth of r into c (if c touches a voxel of phase r and r lies between a and the far reservoir):
 *        D_r / (ell dx) * (1 - exp(dg_atom / kT)), ell = product thickness in the row.
 * mode 1 (thermodynamics only, ReactCA-like): c becomes the candidate with the most negative dg per atom at rate k_u.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PMAX 8
#define EMAX 48
static uint64_t s0, s1;
static inline uint64_t rn(void) { uint64_t a = s0, b = s1, r = a + b; b ^= a; s0 = ((a << 24) | (a >> 40)) ^ b ^ (b << 16); s1 = (b << 37) | (b >> 27); return r; }
static inline double ru(void) { return ((rn() >> 11) + 0.5) * 0x1.0p-53; }

static int NX, NY, N, P, mode;
static int8_t *ph; static double *rate, *fw, *er; static int8_t *ep; static int *rowprod;
static double X[PMAX], E[PMAX], V[PMAX], APC[PMAX], G[PMAX], D[PMAX], kT, dx, J0, A, ku;
static long max_ev = 3000000;       /* event cap per call (guards against endless phase flipping) */
void set_max_events(long m) { max_ev = m; }
static double *ba_left;            /* mode 2: Ba remaining in each source (index 0) voxel, starts at 1 */
static inline double ba_per_ti(double x) { return x / (1 - x); }
static void fwa(int i, double v) { for (i++; i <= N; i += i & -i) fw[i] += v; }
static double fwt(void) { double s = 0; for (int i = N; i > 0; i -= i & -i) s += fw[i]; return s; }
static int fwf(double u) { int p = 0, st = 1; while (st * 2 <= N) st *= 2; for (; st; st >>= 1) if (p + st <= N && fw[p + st] < u) { p += st; u -= fw[p]; } return p; }
static inline int nbr(int c, int q) { int x = c % NX, y = c / NX; if (q == 0) return y * NX + (x + 1) % NX; if (q == 1) return y * NX + (x - 1 + NX) % NX; if (q == 2) return ((y + 1) % NY) * NX + x; return ((y - 1 + NY) % NY) * NX + x; }
static inline double ell(int c) { int n = rowprod[c / NX]; return (n < 1 ? 1 : n) * dx; }
static inline int is_product(int p) { return p != 0 && p != P - 1 && p < P; }
/* driving force per atom for forming r from a and b (x_a != x_b, r strictly between) */
static inline double dg_atom(int a, int b, int r) {
    double xa = X[a], xb = X[b], xr = X[r], w = (xr - xb) / (xa - xb);
    return (E[r] - (w * E[a] + (1 - w) * E[b])) / APC[r];
}
static inline int between(int a, int b, int r) { double lo = X[a] < X[b] ? X[a] : X[b], hi = X[a] < X[b] ? X[b] : X[a]; return X[r] > lo + 1e-9 && X[r] < hi - 1e-9; }

static void voxel(int c) {
    double *r = er + EMAX * c; int8_t *p = ep + EMAX * c; int ne = 0; double tot = 0;
    int a = ph[c], touch[PMAX] = {0};
    for (int q = 0; q < 4; q++) touch[ph[nbr(c, q)]]++;
    if (a == P) { fwa(c, -rate[c]); rate[c] = 0; for (int k = 0; k < EMAX; k++) { r[k] = 0; p[k] = -1; } return; }
    if (mode == 2) {
        /* asymmetric Ba transport: only the Ti-richer side receives Ba; rate ~ 1 / (Ba needed per Ti) */
        if (a != 0) for (int b = 0; b < P; b++) {
            if (!touch[b] || X[b] <= X[a] + 1e-9) continue;
            for (int rr = 0; rr < P && ne < EMAX - 1; rr++) {
                if (!between(a, b, rr)) continue;
                double g = dg_atom(a, b, rr); if (g >= 0) continue;
                double need = ba_per_ti(X[rr]) - ba_per_ti(X[a]); if (need <= 0) continue;
                double re;
                if (touch[rr]) re = D[rr] / (ell(c) * dx) * (1 - exp(g / kT)) * touch[rr] / need;
                else { double dgv = -g * APC[rr] * 1.602176634e-19 / V[rr]; double dGs = 16 * M_PI * G[rr] * G[rr] * G[rr] / (3 * dgv * dgv) / 1.602176634e-19;
                       re = J0 * exp(-dGs / kT) * A * touch[b] / need; }
                r[ne] = re; p[ne++] = rr; tot += re;
            }
        }
    } else if (mode == 1) {
        double best = 0; int bp = -1;
        for (int b = 0; b < P; b++) if (touch[b] && b != a) for (int rr = 0; rr < P; rr++) if (between(a, b, rr)) { double g = dg_atom(a, b, rr); if (g < best) { best = g; bp = rr; } }
        if (bp >= 0) { r[ne] = ku; p[ne++] = bp; tot += ku; }
    } else {
        for (int b = 0; b < P; b++) {
            if (!touch[b] || b == a) continue;
            for (int rr = 0; rr < P && ne < EMAX - 1; rr++) {
                if (!between(a, b, rr)) continue;
                double g = dg_atom(a, b, rr); if (g >= 0) continue;
                double rate_e;
                if (touch[rr]) rate_e = D[rr] / (ell(c) * dx) * (1 - exp(g / kT)) * touch[rr];          /* growth of an adjacent product */
                else { double dgv = -g * APC[rr] * 1.602176634e-19 / V[rr]; double dGs = 16 * M_PI * G[rr] * G[rr] * G[rr] / (3 * dgv * dgv) / 1.602176634e-19;
                       rate_e = J0 * exp(-dGs / kT) * A * touch[b]; }                                       /* nucleation */
                r[ne] = rate_e; p[ne++] = rr; tot += rate_e;
            }
        }
    }
    for (int k = ne; k < EMAX; k++) { r[k] = 0; p[k] = -1; }
    fwa(c, tot - rate[c]); rate[c] = tot;
}
static void rows(int y) { for (int d = -1; d <= 1; d++) { int yy = (y + d + NY) % NY; for (int x = 0; x < NX; x++) voxel(yy * NX + x); } }

int run_rxca2(int NX_, int NY_, int P_, int mode_, double T, double dx_, double J0_, double A_, double ku_, const double *X_, const double *E_,
              const double *V_, const double *APC_, const double *G_, const double *D_, double t_end, uint64_t seed, int8_t *state, double *out) {
    NX = NX_; NY = NY_; N = NX * NY; P = P_; mode = mode_; kT = 8.617333262e-5 * T; dx = dx_; J0 = J0_; A = A_; ku = ku_;
    memcpy(X, X_, P * 8); memcpy(E, E_, P * 8); memcpy(V, V_, P * 8); memcpy(APC, APC_, P * 8); memcpy(G, G_, P * 8); memcpy(D, D_, P * 8);
    ph = state; rate = calloc(N, 8); fw = calloc(N + 1, 8); er = calloc((size_t)EMAX * N, 8); ep = malloc((size_t)EMAX * N); rowprod = calloc(NY, sizeof(int));
    s0 = seed * 0x9E3779B97F4A7C15ULL + 5; s1 = (seed + 3) * 0xD1B54A32D192ED03ULL; for (int k = 0; k < 16; k++) rn();
    ba_left = malloc(N * 8); for (int c = 0; c < N; c++) ba_left[c] = 1.0;
    for (int c = 0; c < N; c++) if (is_product(ph[c])) rowprod[c / NX]++;
    for (int c = 0; c < N; c++) voxel(c);
    double t = 0; long nev = 0, nrej = 0;
    while (t < t_end && nev + nrej < max_ev) {   /* rejected attempts count toward the cap too */
        double R = fwt(); if (R <= 0) break;
        double dt = -log(ru()) / R; if (t + dt > t_end) break; t += dt;
        int c = fwf(ru() * R); if (c >= N) c = N - 1;
        double *r = er + EMAX * c, s = 0; for (int k = 0; k < EMAX; k++) s += r[k];
        double u = ru() * s; int k = 0; for (; k < EMAX - 1; k++) { if (u < r[k]) break; u -= r[k]; }
        int np = ep[EMAX * c + k]; if (np < 0) { voxel(c); continue; }
        if (mode == 2) {                 /* draw the Ba from the nearest source voxels (BFS rings up to radius 6) */
            double need = ba_per_ti(X[np]) - ba_per_ti(X[ph[c]]);
            int cx = c % NX, cy = c / NX;
            for (int rad = 1; rad <= 6 && need > 1e-12; rad++)
                for (int dy = -rad; dy <= rad && need > 1e-12; dy++) for (int dxx = -rad; dxx <= rad && need > 1e-12; dxx++) {
                    if (abs(dy) != rad && abs(dxx) != rad) continue;
                    int s2 = ((cy + dy + NY) % NY) * NX + (cx + dxx + NX) % NX;
                    if (ph[s2] != 0) continue;
                    double take = ba_left[s2] < need ? ba_left[s2] : need; ba_left[s2] -= take; need -= take;
                    if (ba_left[s2] <= 1e-12) { ph[s2] = P; rows(s2 / NX); }
                }
            if (need > 1e-12) { nrej++; voxel(c); continue; }   /* no Ba within reach: event cannot complete */
        }
        if (!is_product(ph[c])) rowprod[c / NX]++;
        ph[c] = np; nev++; rows(c / NX);
    }
    out[0] = nev + nrej; out[1] = t;  /* t < t_end means the cap was hit */
    free(rate); free(fw); free(er); free(ep); free(rowprod); free(ba_left);
    return 0;
}
