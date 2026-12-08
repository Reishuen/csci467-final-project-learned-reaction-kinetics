"""Rebuild the paper figures from the repo's data and results (run from paper/).
fig_data.pdf (Figure 2) and fig_forecast.pdf (Figure 3) are made here; fig1_overview.pdf by fig1.py;
fig_phantom.pdf by reaction/twin/fig_phantom.py (needs the replay .npz files that final_replay.py writes)."""
import csv, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
T_DIR = "../reaction/twin"

rows = list(csv.DictReader(open(f"{T_DIR}/recipeI_xrd.csv")))
s = [int(r["scan"]) for r in rows]; T = [float(r["T_K"]) for r in rows]
C = {"BaCO3": "#7f7f7f", "TiO2": "#1f77b4", "BaTiO3": "#2ca02c", "BaTi2O5": "#9467bd", "Ba2TiO4": "#d62728"}
L = {"BaCO3": r"BaCO$_3$", "TiO2": r"TiO$_2$", "BaTiO3": r"BaTiO$_3$", "BaTi2O5": r"BaTi$_2$O$_5$", "Ba2TiO4": r"Ba$_2$TiO$_4$ (never seen)"}
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for p in C:
    ax.plot(s, [float(r[p]) for r in rows], "o-", ms=3, lw=1, color=C[p], label=L[p])
ax.axvspan(12.5, 16.5, color="#f2e6c9", zorder=0); ax.text(14.5, 0.62, "reaction", ha="center", fontsize=7)
ax.set(xlabel="XRD scan", ylabel="mole fraction", ylim=(-0.02, 0.7), xlim=(0.5, 16.5))
ax2 = ax.twiny(); ax2.set_xlim(ax.get_xlim()); ax2.set_xticks([1, 6, 11, 16])
ax2.set_xticklabels([f"{T[i-1]:.0f} K" for i in [1, 6, 11, 16]], fontsize=7)
ax.legend(fontsize=6, frameon=False, ncol=2, loc="center left", bbox_to_anchor=(0.0, 0.27))
fig.tight_layout(); fig.savefig("fig_data.pdf")

S = json.load(open(f"{T_DIR}/out/summary.json")); R = json.load(open(f"{T_DIR}/out/reactca_baseline.json"))
ks = [str(k) for k in range(3, 16)]; x = list(range(3, 16))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
ax[0].plot(x, [R["stages"][k]["mae"] for k in ks], "x--", color="#b03030", ms=4, label="ReactCA")
for name, lab, c, ls in [("Prior", "Physics prior", "#999999", ":"), ("Twin v1", "Twin", "#1f77b4", "-"), ("Twin+gamma", "Twin+$\\gamma$", "#2ca02c", "--"),
                         ("Hybrid(+gamma)", "Hybrid+$\\gamma$", "#7a5aa0", "-"), ("GP", "Black-box GP", "#d62728", "-")]:
    ax[0].plot(x, [S[name][k]["mae"] for k in ks], ls, color=c, marker="o", ms=3, label=lab)
    ax[1].plot(x, [S[name][k]["cov"] for k in ks], ls, color=c, marker="o", ms=3, label=lab)
for a in ax:
    a.axvspan(12.5, 15.5, color="#f2e6c9", zorder=0); a.set_xlabel("scans seen"); a.set_xticks([3, 6, 9, 12, 15])
ax[0].set_ylabel("error on unseen scans"); ax[1].set_ylabel("90% band coverage"); ax[1].set_ylim(0, 1.05)
ax[1].axhline(0.9, color="k", lw=0.6, ls=":"); ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax[1].set_ylabel("coverage of 90% band"); ax[0].legend(fontsize=6.3, frameon=False, ncol=2, loc="upper left"); ax[0].set_ylim(0, 0.2)
fig.tight_layout(); fig.savefig("fig_forecast.pdf")
