"""Twin v2 forward model: forward.py plus (i) phase-specific interface energies for BaTiO3 and BaTi2O5 (v1 fixes them at
C.GAMMA = 0.15) and (ii) an XRD-invisible Ba reservoir: after each step, every remaining BaCO3 voxel becomes an inert
amorphous voxel (index len(ORDER), never reacts in rxca3.c, excluded from the XRD fractions) with probability
1 - exp(-k_H(T) * step), k_H(T) = 10**log10_kH1200 * exp(-E_H/k (1/T - 1/1200)). Ba is conserved in total."""
import numpy as np
import forward as F

C = F.C
DEFAULTS = dict(g_bt=C.GAMMA, g_bt2=C.GAMMA, log10_kH=-np.inf, E_H=2.6)


def simulate(p, T_K, step_s, seed=0, ba_share=0.5, return_hidden=False):
    """p: dict with q_nuc, q_d, g_b2t and optional g_bt, g_bt2, log10_kH, E_H. Returns voxel fractions of visible phases."""
    q = dict(DEFAULTS, **p)
    rng = np.random.default_rng(seed)
    P = len(F.ORDER)
    state = np.full(F.NXY * F.NXY, P - 1, np.int8)
    state[rng.permutation(F.NXY * F.NXY)[:int(round(F.NXY * F.NXY * ba_share))]] = 0
    G = np.full(P, C.GAMMA); G[1] = q["g_b2t"]; G[2] = q["g_bt"]; G[3] = q["g_bt2"]
    out, hid = [], []
    for i, T in enumerate(T_K):
        kT, E, X, V, APC = F._consts(T)
        J = F.N_S * F.NU * np.exp(-q["q_nuc"] / kT)
        D = F.D0 * np.exp(-q["q_d"] / kT)
        gate = 1 - np.exp(-F.R.NU * np.exp(-F.R.EA / kT) * step_s)
        flat = np.ascontiguousarray(state.ravel()); o = np.zeros(3)
        F.lib.set_max_events3(F.CAP_PER_STEP)
        F.lib.run_rxca3(F.NXY, F.NXY, P, float(T), C.DXP, J * gate, C.DXP ** 2, D * gate, X, E, V, APC, G, float(step_s),
                        seed * 1000 + i, flat, o)
        if np.isfinite(q["log10_kH"]):
            kH = 10 ** q["log10_kH"] * np.exp(-q["E_H"] / C.KB * (1 / T - 1 / 1200.0))
            idx = np.flatnonzero(flat == 0)
            flat[idx[rng.random(len(idx)) < 1 - np.exp(-kH * step_s)]] = P
        state = flat
        cnt = np.bincount(state, minlength=P + 1)
        out.append(cnt[:P] / max(cnt[:P].sum(), 1)); hid.append(cnt[P] / state.size)
    return (np.array(out), np.array(hid)) if return_hidden else np.array(out)
