"""Re-run the ReactCA Recipe I comparison with the full Ba-Ti-O phase set (Ba2TiO4, BaTiO3, BaTi2O5, BaTi4O9), using
MACE-MP-0 energies and volumes for every phase (reaction/phases.json). NOTHING REFITTED: J0 = 1e10 (calibrated earlier
on onset), 10 min per temperature step, Q = 3 eV, effective D = 3.5e-17 m^2/s at 1273 K for every product (assumed),
gamma = 0.15 J/m^2 for every product (the earlier 'ratio 1' setting). Also digitises ReactCA's published curves and the
experiment (Gallant et al. 2024, Fig. 4a/b) by marker colour for plotting. Outputs: reaction/compare_reactca2.json,
results/figures/rx2_*.png"""
import ctypes
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nucleation_no.plotting import SERIES, plt, style  # noqa: E402

HERE = ROOT / "reaction"
SRC, LIB = HERE / "rxca2.c", HERE / "librxca2.so"
if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(LIB), str(SRC), "-lm"], check=True)
lib = ctypes.CDLL(str(LIB))
D_ = np.ctypeslib.ndpointer(np.float64, flags="C")
lib.run_rxca2.argtypes = [ctypes.c_int] * 4 + [ctypes.c_double] * 5 + [D_] * 6 + [ctypes.c_double, ctypes.c_uint64,
                          np.ctypeslib.ndpointer(np.int8, flags="C"), D_]
KB = 8.617333262e-5
ORDER = ["BaO", "Ba2TiO4", "BaTiO3", "BaTi2O5", "BaTi4O9", "TiO2"]
PH = json.load(open(HERE / "phases.json"))
T_STEPS = np.linspace(420, 1300, 17)
HOLD, Q, J0, D1273, GAMMA, NXY, DXP = 600.0, 3.0, 1e10, 3.5e-17, 0.15, 64, 100e-9
Q_NUC = None   # optional separate nucleation (attachment) barrier; None = use Q for both J0 and D
COLORS = {"BaO": "#9aa3ad", "TiO2": SERIES[0], "Ba2TiO4": SERIES[6], "BaTiO3": SERIES[2], "BaTi2O5": SERIES[4], "BaTi4O9": SERIES[7]}


def run(seed, mode=0, record=False):
    rng = np.random.default_rng(seed)
    state = np.where(rng.random((NXY, NXY)) < 0.5, 0, len(ORDER) - 1).astype(np.int8)
    arr = lambda k: np.ascontiguousarray([PH[p][k] for p in ORDER], float)
    X, E, V, APC = arr("x"), arr("E_cation"), arr("V_cation"), arr("atoms_per_cation")
    G = np.full(len(ORDER), GAMMA)
    traj, maps = [], []
    for i, T in enumerate(T_STEPS):
        f = np.exp(-Q / KB * (1 / T - 1 / 1273.0))
        Dv = np.full(len(ORDER), D1273 * f)
        fJ = f if Q_NUC is None else np.exp(-Q_NUC / KB * (1 / T - 1 / 1273.0))
        out = np.zeros(2)
        flat = np.ascontiguousarray(state.ravel())
        lib.run_rxca2(NXY, NXY, len(ORDER), mode, float(T), DXP, J0 * fJ, DXP * DXP, D1273 * f / DXP ** 2, X, E, V, APC, G, Dv, HOLD,
                      seed * 1000 + i, flat, out)
        state = flat.reshape(NXY, NXY)
        traj.append(np.bincount(state.ravel(), minlength=len(ORDER)) / state.size)
        if record:
            maps.append(state.copy())
    return np.array(traj), maps


def digitise():
    """Marker-colour digitisation of Fig. 4a (ReactCA) and 4b (experiment): median y of each colour per x bin."""
    from skimage import io
    im = io.imread("/private/tmp/claude-501/reactca/fig4.jpg")[..., :3].astype(int)
    y0px, y1px = 168, 20                                      # mole fraction 0 and 1
    pal = {"TiO2": (84, 150, 204), "BaCO3": (204, 72, 168), "BaTiO3": (72, 160, 72), "BaTi2O5": (210, 120, 165),
           "Ba2TiO4": (120, 80, 204), "BaTi4O9": (192, 48, 48)}
    res = {}
    for panel, (x0, x1) in {"reactca": (52, 330), "experiment": (400, 645)}.items():
        sub = im[y1px:y0px, x0:x1]
        d = {k: np.abs(sub - np.array(v)).sum(-1) for k, v in pal.items()}
        stack = np.stack(list(d.values()))
        cls, dmin = stack.argmin(0), stack.min(0)
        sat = sub.max(-1) - sub.min(-1)
        curves = {}
        for ki, k in enumerate(pal):
            m = (cls == ki) & (dmin < 70) & (sat > 60)
            if k in ("BaTi2O5", "BaTi4O9"):            # minor phases: ignore labels, shading and the red heating line above them
                ymax = 0.30 if k == "BaTi2O5" else 0.08
                m[: int((1 - ymax) * (y0px - y1px))] = False
            xs, ys = [], []
            for b in range(0, x1 - x0, 6):
                yy = np.nonzero(m[:, b:b + 6])[0]
                if len(yy) >= 3:
                    xs.append((b + 3) / (x1 - x0)); ys.append(1 - (np.median(yy)) / (y0px - y1px))
            if len(ys) >= 5:                               # rolling median (window 7) removes label/shading artefacts
                yy = np.array(ys); ys = [float(np.median(yy[max(0, i - 3):i + 4])) for i in range(len(yy))]
            curves[k] = dict(x=xs, y=ys)
        res[panel] = curves
    return res


def main():
    style()
    out = {"settings": dict(J0=J0, hold_s=HOLD, Q=Q, D1273=D1273, gamma=GAMMA, refitted="nothing")}
    for mode, name in ((0, "coupled"), (1, "thermo_only")):
        tr = np.mean([run(s, mode)[0] for s in range(5)], 0)
        out[name] = dict(traj=tr.tolist(), final=dict(zip(ORDER, tr[-1].round(4).tolist())))
    _, maps = run(0, 0, record=True)
    dig = digitise()
    out["digitised"] = dig
    json.dump(out, open(HERE / "compare_reactca2.json", "w"), indent=1, default=float)
    # trajectories: ReactCA / experiment / ours
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), sharey=True)
    lab = {"BaCO3": "BaCO3 (BaO here)", "BaO": "BaO (from BaCO3)"}
    for a, panel, ttl in ((axes[0], "experiment", "Experiment (in-situ XRD), digitised*"), (axes[1], "reactca", "McDermott et al. ReactCA, digitised*")):
        for k, c in dig[panel].items():
            col = COLORS.get(k, COLORS["BaO"] if k == "BaCO3" else "#555")
            if len(c["x"]) > 2:
                a.plot(c["x"], c["y"], "o-", ms=3, lw=1.5, color=col, label=lab.get(k, k))
        a.set(title=ttl, xlabel="reaction coordinate (heating programme)"); a.legend(fontsize=7)
    xs = np.linspace(0, 1, len(T_STEPS))
    for a, name, ttl in ((axes[2], "coupled", "Ours: MLIP + kinetics (no refit)"), (axes[3], "thermo_only", "Ours: thermodynamics only")):
        tr = np.array(out[name]["traj"])
        for i, p in enumerate(ORDER):
            if tr[:, i].max() > 0.005:
                a.plot(xs, tr[:, i], "o-", ms=3, lw=1.5, color=COLORS[p], label=p)
        a.set(title=ttl, xlabel="reaction coordinate (17 steps, 420→1300 K)"); a.legend(fontsize=7)
    axes[0].set_ylabel("fraction")
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/rx2_trajectories.png", bbox_inches="tight"); plt.close(fig)
    # microstructure snapshots of our coupled model
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([COLORS[p] for p in ORDER])
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
    for a, i in zip(axes, (10, 12, 13, 14, 16)):
        a.imshow(maps[i], cmap=cmap, vmin=0, vmax=len(ORDER) - 1, interpolation="nearest")
        a.set_title(f"{T_STEPS[i]:.0f} K", fontsize=10); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for p in ORDER:
        axes[-1].plot([], [], "s", color=COLORS[p], label=p, ms=8)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.suptitle("Our coupled model: 1:1 BaO/TiO2 powder (6.4 × 6.4 µm, 100 nm voxels) during the heating programme", fontsize=11)
    fig.savefig(ROOT / "results/figures/rx2_maps.png", bbox_inches="tight"); plt.close(fig)
    print(json.dumps({k: out[k]["final"] for k in ("coupled", "thermo_only")}, indent=1))
    print({p: {k: (round(v["y"][-1], 2) if v["y"] else None) for k, v in dig[p].items()} for p in dig})


if __name__ == "__main__":
    main()
