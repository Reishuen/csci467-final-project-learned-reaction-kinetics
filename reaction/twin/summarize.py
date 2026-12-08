import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = {k: json.load(open(f"out/hybrid_replay_{t}.json"))[f"out/replay_{t}"] for k, t in
     [("v1", "v1_2048_0"), ("gamma", "gamma_2048_0_r8"), ("hidden", "hidden_2048_0_r8"), ("v2", "v2_2048_0_r8")]}
cols = [("Prior", "v1", "prior"), ("Twin v1", "v1", "twin"), ("GP", "v1", "gp"), ("Twin+gamma", "gamma", "twin"),
        ("Twin+hiddenBa", "hidden", "twin"), ("Twin v2", "v2", "twin"), ("Hybrid(v1)", "v1", "hybrid"), ("Hybrid(+gamma)", "gamma", "hybrid")]
S = {}
for name, mk, m in cols:
    st = H[mk]["stages"][m]
    S[name] = {k: dict(mae=st[k]["mae"], cov=st[k]["cov"], width=st[k]["width"]) for k in st}
    nr = [st[k]["mae_near"] for k in st]; fr = [st[k]["mae_far"] for k in st if st[k]["mae_far"] is not None]
    cn = [st[k]["cov_near"] for k in st]; cf = [st[k]["cov_far"] for k in st if st[k]["cov_far"] is not None]
    S[name]["near_far"] = dict(mae_near=np.mean(nr), cov_near=np.mean(cn), mae_far=np.mean(fr), cov_far=np.mean(cf),
                                mae_all=np.mean([st[k]["mae"] for k in st]), cov_all=np.mean([st[k]["cov"] for k in st]),
                                width_all=np.mean([st[k]["width"] for k in st]))
    S[name]["r2"] = H[mk]["r2"][m]
S["selection"] = {k: H[k]["selection"]["chosen_lmin"] for k in H}
for k, t in [("v1", "v1_2048_0"), ("gamma", "gamma_2048_0_r8"), ("hidden", "hidden_2048_0_r8"), ("v2", "v2_2048_0_r8")]:
    d = json.load(open(f"out/replay_{t}.json"))
    S["replay_" + k] = [{a: r.get(a) for a in ("seen", "ess", "max_abs_z", "worst_phase", "ba_fraction", "misfit_p", "theta_mean", "theta_sd")} for r in d["stages"] if r["seen"] >= 12] + [dict(n_kmc_runs=d["n_kmc_runs"])]
json.dump(S, open("out/summary.json", "w"), indent=1, default=float)
ks = [str(k) for k in range(3, 16)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for name, c, ls in [("Prior", "#999999", ":"), ("Twin v1", "#1f77b4", "-"), ("GP", "#d62728", "-"), ("Twin+gamma", "#2ca02c", "--"), ("Hybrid(+gamma)", "#9467bd", "-")]:
    ax[0].plot([int(k) for k in ks], [S[name][k]["mae"] for k in ks], ls, color=c, marker="o", ms=3, label=name)
    ax[1].plot([int(k) for k in ks], [S[name][k]["cov"] for k in ks], ls, color=c, marker="o", ms=3, label=name)
ax[0].set(xlabel="scans seen", ylabel="MAE on unseen scans (mole frac.)"); ax[1].set(xlabel="scans seen", ylabel="90% interval coverage", ylim=(0, 1.05))
ax[1].axhline(0.9, color="k", lw=0.6, ls=":"); ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("out/fig_forecast.pdf"); fig.savefig("out/fig_forecast.png", dpi=150)
for n in S:
    if "near_far" in S[n]: print(n, {a: round(b, 3) for a, b in S[n]["near_far"].items()}, {a: (round(b, 2) if b is not None else None) for a, b in S[n]["r2"].items()} if S[n]["r2"] else "")
for k in ("3", "6", "9", "12", "13", "14", "15"):
    print(k, " ".join(f"{S[n][k]['mae']:.3f}/{S[n][k]['cov']:.2f}" for n, _, _ in cols))
print(S["selection"])
