"""Recipe I with BaCO3 modelled explicitly (no fitted J0). BaCO3 is the Ba end member with per-cation energy
E(BaO) - dG_dec(T) (lower than BaO while the carbonate is stable; sign fixed 2026-10-23, was +dG_dec); dG_dec = dH - T dS + kT ln(pCO2), dH = 2.79 eV, dS = 1.66e-3 eV/K (literature-scale, ASSUMED),
pCO2 = 4e-4 bar (air) -> thermodynamic decomposition ~1,200 K. CO2 release gates every event involving BaCO3: rates are
scaled by f = 1 - exp(-k_dec(T) * hold), k_dec = nu exp(-Ea/kT), Ea = 2.6 eV (reported apparent range 2.3-3.1 eV),
nu = 1e8 s^-1 (ASSUMED: places decomposition in its literature range, ~1,100-1,250 K; not tuned to this XRD dataset).
J0 = 1e26 (unfitted default). Everything else as compare_reactca2.py. Output: reaction/compare_reactca3.json, rx3_*.png"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import compare_reactca2 as C  # noqa: E402

DH, DS, PCO2, EA, NU, J0_UNFIT = 2.79, 1.66e-3, 4e-4, 2.6, 1e8, 1e26
CAP, SEEDS = 300_000, 3                                   # event cap per step (stops phase flipping); seeds per variant
C.lib.set_max_events.argtypes = [C.ctypes.c_long]
ORDER = ["BaCO3", "Ba2TiO4", "BaTiO3", "BaTi2O5", "BaTi4O9", "TiO2"]


def run(seed, mode=0):
    rng = np.random.default_rng(seed)
    state = np.where(rng.random((C.NXY, C.NXY)) < 0.5, 0, len(ORDER) - 1).astype(np.int8)
    traj, capped = [], []
    for i, T in enumerate(C.T_STEPS):
        kT = C.KB * T
        dgdec = DH - T * DS + kT * np.log(PCO2)
        src = lambda p: "BaO" if p == "BaCO3" else p
        E = np.ascontiguousarray([C.PH[src(p)]["E_cation"] - (dgdec if p == "BaCO3" else 0) for p in ORDER], float)
        X = np.ascontiguousarray([C.PH[src(p)]["x"] for p in ORDER], float)
        V = np.ascontiguousarray([C.PH[src(p)]["V_cation"] for p in ORDER], float)
        APC = np.ascontiguousarray([5.0 if p == "BaCO3" else C.PH[p]["atoms_per_cation"] for p in ORDER], float)
        G = np.full(len(ORDER), C.GAMMA)
        f = np.exp(-C.Q / C.KB * (1 / T - 1 / 1273.0))
        fJ = f if C.Q_NUC is None else np.exp(-C.Q_NUC / C.KB * (1 / T - 1 / 1273.0))
        gate = 1 - np.exp(-NU * np.exp(-EA / kT) * C.HOLD)            # CO2 release within a step
        Dv = np.full(len(ORDER), C.D1273 * f * gate)
        out = np.zeros(2); flat = np.ascontiguousarray(state.ravel())
        C.lib.set_max_events(CAP)
        C.lib.run_rxca2(C.NXY, C.NXY, len(ORDER), mode, float(T), C.DXP, J0_UNFIT * fJ * gate, C.DXP ** 2, C.D1273 * f * gate / C.DXP ** 2,
                        X, E, V, APC, G, Dv, C.HOLD, seed * 1000 + i, flat, out)
        capped.append(bool(out[1] < C.HOLD * 0.999 and out[0] >= CAP))
        state = flat.reshape(C.NXY, C.NXY)
        cnt = np.bincount(state.ravel(), minlength=len(ORDER) + 1)[:len(ORDER)]   # voids (index P) excluded
        traj.append(cnt / max(cnt.sum(), 1))
    return np.array(traj), capped


VARIANTS = ((0, "fix1_BaCO3_symmetric"), (2, "coupled_BaCO3_asym"), (1, "thermo_only_BaCO3"))


def job(a):
    mode, s = a
    tr, cap = run(s, mode)
    print(f"mode {mode} seed {s} done; capped steps {sum(cap)}/{len(cap)}", flush=True)
    return tr, cap


def main():
    from multiprocessing import Pool
    C.style()
    out = {}
    with Pool(8) as pool:
        res = pool.map(job, [(m, s) for m, _ in VARIANTS for s in range(SEEDS)])
    for vi, (mode, name) in enumerate(VARIANTS):
        rs = res[vi * SEEDS:(vi + 1) * SEEDS]
        tr = np.mean([r[0] for r in rs], 0)
        out[name] = dict(traj=tr.tolist(), final=dict(zip(ORDER, tr[-1].round(4).tolist())), capped_steps=int(sum(sum(r[1]) for r in rs)))
        on = next((C.T_STEPS[i] for i in range(len(tr)) if tr[i, 1:-1].sum() > 0.01), None)
        out[name]["onset_K"] = on
    prev = json.load(open(C.HERE / "compare_reactca2.json"))
    json.dump(out, open(C.HERE / "compare_reactca3.json", "w"), indent=1, default=float)
    fig, axes = C.plt.subplots(1, 5, figsize=(23, 3.9), sharey=True)
    xs = C.T_STEPS
    dig = prev["digitised"]["experiment"]
    for k, c in dig.items():
        if len(c["x"]) > 2:
            axes[0].plot(np.array(c["x"]) * (1300 - 420) + 420, c["y"], "o-", ms=3, color=C.COLORS.get(k, C.COLORS["BaO"]), label=k)
    axes[0].set(title="Experiment (digitised, x approx. mapped to T)")
    for a, (name, ttl) in zip(axes[1:], (("coupled", "Before: BaO start, symmetric, J0 fitted"), ("fix1_BaCO3_symmetric", "Fix 1: BaCO3 + CO2 gate, J0 unfitted"),
                                       ("coupled_BaCO3_asym", "Fix 1+2: + asymmetric Ba transport"), ("thermo_only_BaCO3", "Thermo only, with BaCO3"))):
        tr = np.array(prev[name]["traj"] if name == "coupled" else out[name]["traj"])
        order = C.ORDER if name == "coupled" else ORDER
        for j, p in enumerate(order):
            if tr[:, j].max() > 0.005:
                a.plot(xs, tr[:, j], "o-", ms=3, color=C.COLORS.get(p, C.COLORS["BaO"]), label=p)
        a.set(title=ttl)
    for a in axes:
        a.set_xlabel("temperature (K)"); a.legend(fontsize=7); a.axvline(1130, color="#888", ls=":", lw=1)
    axes[0].set_ylabel("fraction")
    fig.tight_layout(); fig.savefig(C.ROOT / "results/figures/rx3_baco3.png", bbox_inches="tight")
    for k, v in out.items():
        print(k, "onset", v["onset_K"], "capped", v["capped_steps"], {a: round(b, 3) for a, b in v["final"].items()})


if __name__ == "__main__":
    main()
