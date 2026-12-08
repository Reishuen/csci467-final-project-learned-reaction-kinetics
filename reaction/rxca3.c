/*
 * Composition-conserving reaction kMC for Ba-Ti-O powders (used by the synthesis twin, reaction/twin/).
 * Each voxel holds one phase and the same number of cations; X[p] = Ba/(Ba+Ti). Events live on bonds (u, v), stored once per
 * voxel (right and down neighbours):
 *   reaction  (a, b) -> (r, s) with X[r] + X[s] = X[a] + X[b] (Ba conserved), dE = E[r] + E[s] - E[a] - E[b] < 0 per cation pair.
 *             The Ba-richer product goes to the Ba-richer reactant's voxel.
 *             If every new product phase already touches the pair: growth, rate D/dx^2 (1 - exp(dg/kT)), dg = dE per product atom.
 *             Otherwise nucleation, rate J A exp(-max dG* / kT), dG*_p = 16 pi gamma_p^3 / (3 dg_v^2) for each new product p.
 *   swap      transport through product layers: unlike neighbours exchange phases at rate D/dx^2 if either is a product
 *             (neither BaCO3 nor TiO2). Energy-neutral, conserves composition.
 * Rejection-free BKL on a Fenwick tree over 2N bond slots; local updates (5x5 voxel box around the changed pair).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PMAX 8
#define RMAX 64
static uint64_t s0, s1;
static inline uint64_t rn(void) { uint64_t a = s0, b = s1, r = a + b; b ^= a; s0 = ((a << 24) | (a >> 40)) ^ b ^ (b << 16); s1 = (b << 37) | (b >> 27); return r; }
static inline double ru(void) { return ((rn() >> 11) + 0.5) * 0x1.0p-53; }

static int NX, NY, N, P;
static int8_t *ph;
static double *rate, *fw;
static double X[PMAX], E[PMAX], V[PMAX], APC[PMAX], G[PMAX], kT, dx, J, A, D;
static int nrx, rx_a[RMAX], rx_b[RMAX], rx_r[RMAX], rx_s[RMAX];   /* ordered reactant pairs -> (product on a's voxel, on b's) */
static double rx_dg[RMAX];

static void fwa(int i, double v) { for (i++; i <= 2 * N; i += i & -i) fw[i] += v; }
static double fwt(void) { double s = 0; for (int i = 2 * N; i > 0; i -= i & -i) s += fw[i]; return s; }
static int fwf(double u) { int p = 0, st = 1; while (st * 2 <= 2 * N) st *= 2; for (; st; st >>= 1) if (p + st <= 2 * N && fw[p + st] < u) { p += st; u -= fw[p]; } return p; }
static inline int nb(int c, int q) { int x = c % NX, y = c / NX; if (q == 0) return y * NX + (x + 1) % NX; if (q == 1) return y * NX + (x - 1 + NX) % NX; if (q == 2) return ((y + 1) % NY) * NX + x; return ((y - 1 + NY) % NY) * NX + x; }
static inline int is_prod(int p) { return p > 0 && p < P - 1; }

static void build_table(void) {
    nrx = 0;
    for (int a = 0; a < P; a++) for (int b = 0; b < P; b++) {
        if (a == b) continue;
        for (int r = 0; r < P; r++) for (int s = 0; s < P; s++) {
            if (fabs(X[r] + X[s] - X[a] - X[b]) > 1e-6) continue;
            if ((r == a && s == b) || (r == b && s == a)) continue;
            if ((X[a] >= X[b]) != (X[r] >= X[s]) && X[r] != X[s]) continue;     /* Ba-richer product on Ba-richer reactant */
            double dE = E[r] + E[s] - E[a] - E[b];          /* uphill entries are kept in the table but never fire */
            if (nrx < RMAX) { rx_a[nrx] = a; rx_b[nrx] = b; rx_r[nrx] = r; rx_s[nrx] = s; rx_dg[nrx] = dE / (APC[r] + APC[s]); nrx++; }
        }
    }
}

/* does phase p touch the pair (u, v), excluding u and v themselves */
static int touches(int u, int v, int p) {
    for (int q = 0; q < 4; q++) { int w = nb(u, q); if (w != v && ph[w] == p) return 1; w = nb(v, q); if (w != u && ph[w] == p) return 1; }
    return 0;
}
static double dGstar(int p, double dg) {
    double dgv = -dg * APC[p] * 1.602176634e-19 / V[p];
    return 16 * M_PI * G[p] * G[p] * G[p] / (3 * dgv * dgv) / 1.602176634e-19;
}
/* rates of all events on bond (u, v); if pick >= 0, return the index of the event selected by u in [0, total) */
static double bond_events(int u, int v, double pick, int *kind, int *k_out) {
    int a = ph[u], b = ph[v]; double tot = 0;
    if (a == b) return 0;
    double kD = D / (dx * dx);
    if (is_prod(a) || is_prod(b)) { tot += kD; if (pick >= 0 && pick < tot) { *kind = 0; return tot; } }
    for (int k = 0; k < nrx; k++) {
        if (rx_a[k] != a || rx_b[k] != b) continue;
        double g = rx_dg[k]; if (g >= 0) continue;
        int r = rx_r[k], s = rx_s[k]; double re;
        int need_r = (r != a && r != b && !touches(u, v, r)), need_s = (s != a && s != b && s != r && !touches(u, v, s));
        if (!need_r && !need_s) re = kD * (1 - exp(g / kT));
        else { double gs = 0; if (need_r) gs = dGstar(r, g); if (need_s) { double t = dGstar(s, g); if (t > gs) gs = t; } re = J * A * exp(-gs / kT); }
        tot += re;
        if (pick >= 0 && pick < tot) { *kind = 1; *k_out = k; return tot; }
    }
    return tot;
}
static void upd_slot(int c, int q) {      /* slot 2c + (q == 2) : bond to right (q=0) or down (q=2) */
    int sl = 2 * c + (q == 2), v = nb(c, q), kind, k;
    double r = bond_events(c, v, -1, &kind, &k);
    fwa(sl, r - rate[sl]); rate[sl] = r;
}
static void upd_box(int c) {
    int cx = c % NX, cy = c / NX;
    for (int dy = -2; dy <= 2; dy++) for (int dxx = -2; dxx <= 2; dxx++) {
        int w = ((cy + dy + NY) % NY) * NX + (cx + dxx + NX) % NX;
        upd_slot(w, 0); upd_slot(w, 2);
    }
}

static long max_ev = 400000;
void set_max_events3(long m) { max_ev = m; }
int n_reactions(void) { return nrx; }

int run_rxca3(int NX_, int NY_, int P_, double T, double dx_, double J_, double A_, double D_, const double *X_, const double *E_,
              const double *V_, const double *APC_, const double *G_, double t_end, uint64_t seed, int8_t *state, double *out) {
    NX = NX_; NY = NY_; N = NX * NY; P = P_; kT = 8.617333262e-5 * T; dx = dx_; J = J_; A = A_; D = D_;
    memcpy(X, X_, P * 8); memcpy(E, E_, P * 8); memcpy(V, V_, P * 8); memcpy(APC, APC_, P * 8); memcpy(G, G_, P * 8);
    build_table();
    ph = state; rate = calloc(2 * N, 8); fw = calloc(2 * N + 1, 8);
    s0 = seed * 0x9E3779B97F4A7C15ULL + 7; s1 = (seed + 11) * 0xD1B54A32D192ED03ULL; for (int k = 0; k < 16; k++) rn();
    for (int c = 0; c < N; c++) { upd_slot(c, 0); upd_slot(c, 2); }
    double t = 0; long nev = 0, nsw = 0;
    while (t < t_end && nev < max_ev) {
        double R = fwt(); if (R <= 0) break;
        double dt = -log(ru()) / R; if (t + dt > t_end) break; t += dt;
        int sl = fwf(ru() * R); if (sl >= 2 * N) sl = 2 * N - 1;
        int u = sl / 2, v = nb(u, (sl & 1) ? 2 : 0), kind = -1, k = -1;
        double tot = bond_events(u, v, -1, &kind, &k);
        if (tot <= 0) { upd_slot(u, (sl & 1) ? 2 : 0); continue; }
        bond_events(u, v, ru() * tot, &kind, &k);
        if (kind == 0) { int8_t t8 = ph[u]; ph[u] = ph[v]; ph[v] = t8; nsw++; }
        else if (kind == 1) { ph[u] = rx_r[k]; ph[v] = rx_s[k]; }
        else continue;
        nev++; upd_box(u); upd_box(v);
    }
    out[0] = nev; out[1] = t; out[2] = nsw;
    free(rate); free(fw);
    return 0;
}
