"""Forward model for the BaTiO3 synthesis twin: isothermal anneal of a 1:1 BaCO3 + TiO2 powder in the composition-conserving
reaction kMC (reaction/rxca3.c), with the explicit-BaCO3 thermodynamics and CO2 gate of compare_reactca3.py.
Parameters theta = (q_nuc, q_d, g_b2t):
  q_nuc  nucleation (attachment) barrier, eV.  J = N_s nu exp(-q_nuc/kT), N_s and nu as in j0_first_principles.py
  q_d    product-layer transport barrier, eV.  D = D0 exp(-q_d/kT), D0 = a^2 nu / 6
  g_b2t  Ba2TiO4 interface energy, J/m^2 (all other products keep 0.15)
simulate(theta, T_K list, step_s) runs a stepwise temperature programme; anneal(theta, T_C, hours) is the isothermal case.
Fractions are voxel (cation) shares in ORDER; to_mole() converts them to the formula-unit mole fractions XRD reports."""
import sys
from pathlib import Path
import ctypes
import subprocess
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_reactca2 as C  # noqa: E402
import compare_reactca3 as R  # noqa: E402

ORDER = R.ORDER                       # BaCO3, Ba2TiO4, BaTiO3, BaTi2O5, BaTi4O9, TiO2
NXY, CAP_PER_STEP = 32, 400_000
NU, A_LAT = 1e13, 4.0e-10
D0 = A_LAT ** 2 * NU / 6
N_S = float(np.mean([C.PH[p]["V_cation"] ** (-2 / 3) for p in ORDER[1:-1]]))
HERE = Path(__file__).resolve().parents[1]
SRC, LIB = HERE / "rxca3.c", HERE / "librxca3.so"
if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(LIB), str(SRC), "-lm"], check=True)
lib = ctypes.CDLL(str(LIB))
_D = np.ctypeslib.ndpointer(np.float64, flags="C")
lib.run_rxca3.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] * 5 + [_D] * 5 + [ctypes.c_double, ctypes.c_uint64,
                          np.ctypeslib.ndpointer(np.int8, flags="C"), _D]
lib.set_max_events3.argtypes = [ctypes.c_long]


def _consts(T):
    kT = C.KB * T
    src = lambda p: "BaO" if p == "BaCO3" else p
    dgdec = R.DH - T * R.DS + kT * np.log(R.PCO2)
    E = np.ascontiguousarray([C.PH[src(p)]["E_cation"] - (dgdec if p == "BaCO3" else 0) for p in ORDER], float)
    X = np.ascontiguousarray([C.PH[src(p)]["x"] for p in ORDER], float)
    V = np.ascontiguousarray([C.PH[src(p)]["V_cation"] for p in ORDER], float)
    APC = np.ascontiguousarray([5.0 if p == "BaCO3" else C.PH[p]["atoms_per_cation"] for p in ORDER], float)
    return kT, E, X, V, APC


def simulate(theta, T_K, step_s, seed=0, return_state=False, ba_share=0.5):
    """Hold at each temperature in T_K (K) for step_s seconds in turn; fractions (voxel = cation share) after each step."""
    q_nuc, q_d, g_b2t = theta[:3]
    rng = np.random.default_rng(seed)
    state = np.full(NXY * NXY, len(ORDER) - 1, np.int8); state[rng.permutation(NXY * NXY)[:int(round(NXY * NXY * ba_share))]] = 0   # 1:1 by default
    G = np.full(len(ORDER), C.GAMMA); G[1] = g_b2t
    out, capped = [], 0
    for i, T in enumerate(T_K):
        kT, E, X, V, APC = _consts(T)
        J = N_S * NU * np.exp(-q_nuc / kT)
        D = D0 * np.exp(-q_d / kT)
        gate = 1 - np.exp(-R.NU * np.exp(-R.EA / kT) * step_s)                 # CO2 release within the step
        flat = np.ascontiguousarray(state.ravel()); o = np.zeros(3)
        lib.set_max_events3(CAP_PER_STEP)
        lib.run_rxca3(NXY, NXY, len(ORDER), float(T), C.DXP, J * gate, C.DXP ** 2, D * gate, X, E, V, APC, G, float(step_s),
                      seed * 1000 + i, flat, o)
        capped += int(o[1] < step_s * 0.999 and o[0] >= CAP_PER_STEP)
        state = flat.reshape(NXY, NXY)
        cnt = np.bincount(state.ravel(), minlength=len(ORDER) + 1)[:len(ORDER)]
        out.append(cnt / max(cnt.sum(), 1))
    out = np.array(out)
    return (out, capped, state) if return_state else (out, capped)


def anneal(theta, T_C, hours=6, seed=0, return_state=False, ba_share=0.5):
    """Isothermal anneal at T_C (deg C); fractions after each whole hour."""
    return simulate(theta, [T_C + 273.15] * hours, 3600.0, seed, return_state, ba_share)


# cations per formula unit, to convert voxel (cation) fractions to the mole fractions XRD reports
CATIONS = np.array([1, 3, 2, 3, 5, 1], float)


def to_mole(frac):
    m = np.asarray(frac) / CATIONS
    return m / m.sum(-1, keepdims=True)


if __name__ == "__main__":
    import time
    for th in ((4.81, 2.5, 0.15), (4.81, 2.5, 0.4), (4.5, 2.2, 0.15)):
        for TC in (800, 900, 1000, 1100):
            t0 = time.perf_counter(); fr, cap = anneal(th, TC, 8, 0)
            print(th, TC, f"{time.perf_counter()-t0:.2f}s cap={cap}", "1h", fr[0].round(2), "8h", fr[-1].round(2))
