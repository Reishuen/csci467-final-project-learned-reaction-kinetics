import numpy as np, digitise_xrd as X, twin as W
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
T, O = X.load(); s = np.arange(1, 17)
v1 = np.load("out/replay_v1_2048_0.npz")["mean"][16]; hid = np.load("out/replay_v1_2048_0_hideB2T.npz")["mean"][16]
C = {"BaCO3": "#7f7f7f", "Ba2TiO4": "#d62728", "BaTiO3": "#2ca02c", "BaTi2O5": "#9467bd", "TiO2": "#1f77b4"}
lab = {"BaCO3": r"BaCO$_3$", "Ba2TiO4": r"Ba$_2$TiO$_4$", "BaTiO3": r"BaTiO$_3$", "BaTi2O5": r"BaTi$_2$O$_5$", "TiO2": r"TiO$_2$"}
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw=dict(width_ratios=[1.5, 1]))
for j, p in enumerate(W.PHASES):
    if p == "BaTi4O9": continue
    ax[0].plot(s[10:], O[10:, j], "o", color=C[p], ms=4, label=lab[p])
    ax[0].plot(s[10:], v1[10:, j], "-", color=C[p], lw=2.2 if p == "Ba2TiO4" else 1.2, zorder=5 if p == "Ba2TiO4" else 2)
    if p != "Ba2TiO4": ax[0].plot(s[10:], hid[10:, j], "--", color=C[p], lw=1.2)
ax[0].set(xlabel="XRD scan", ylabel="mole fraction", xticks=range(11, 17))
leg = ax[0].legend(fontsize=6.5, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
ax[0].set_ylim(-0.02, 0.56)
ob = [W.ba_ti_balance(O[i]) for i in range(16)]
vis = v1.copy(); vis[:, 1] = 0; vis /= vis.sum(1, keepdims=True)
tw = [W.ba_ti_balance(v1[i]) for i in range(16)]; tv = [W.ba_ti_balance(vis[i]) for i in range(16)]
ax[1].plot(s, ob, "ko", ms=4, label="XRD")
ax[1].plot(s, tw, "-", color="#1f77b4", label="twin, all phases")
ax[1].plot(s, tv, "--", color="#d62728", label="twin without Ba$_2$TiO$_4$")
ax[1].set(xlabel="XRD scan", ylabel="Ba share of crystalline phases", ylim=(0.40, 0.52), xlim=(8.5, 16.5)); ax[1].legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0))
fig.tight_layout(); fig.savefig("out/fig_phantom.pdf"); fig.savefig("out/fig_phantom.png", dpi=140)
