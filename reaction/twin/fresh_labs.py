"""Pre-registered test of the flag rules on 24 FRESH simulated labs (new truth draws and seeds; rules frozen beforehand):
  rule A (set in advance at the midterm): single experiment with max |z| > 4
  rule B (chosen after the midterm campaigns): twin.persistent_flag, |z| > 2.5 on the same phase in two consecutive experiments
Same campaign protocol as campaign.py, RNG base 2026 instead of 1. Phases: python3 fresh_labs.py prior|post|run"""
import json, sys
from pathlib import Path
import numpy as np
import twin as W, campaign as CP

RNG = 2026; OUT = Path("out")
rng = np.random.default_rng(RNG)
post = np.load("posterior_recipeI.npz"); pth, pw = post["theta"], post["w"]
th_prior = W.prior_sample(CP.M, rng)
th_post, _ = W.mixture_proposal(pth, pw, CP.M, rng, defensive=0.0, shrink=0.3)
th_truth, _ = W.mixture_proposal(pth, pw, CP.N_TRUTH, rng, defensive=0.0, shrink=0.3)

if __name__ == "__main__":
    pool = W.pool(); ph = sys.argv[1]
    if ph.split(":")[0] in ("prior", "post"):
        ph, c = ph.split(":"); c = int(c); sl = slice(64 * c, 64 * (c + 1))
        th = (th_prior if ph == "prior" else th_post)[sl]
        np.save(OUT / f"flag_pred_{ph}_{c}.npy", W.run_anneals(th, CP.T_GRID, 12, RNG * 10 ** 6 + (0 if ph == "prior" else 10 ** 5) + 1000 * 64 * c, pool).astype(np.float32))
        print("saved", ph, c)
    else:
        pred_prior, pred_post = (np.concatenate([np.load(OUT / f"flag_pred_{p}_{c}.npy") for c in range(8)]) for p in ("prior", "post"))
        labs = []
        for t in range(CP.N_TRUTH):
            mis = t >= CP.N_TRUTH - CP.N_MIS
            jobs = [(th_truth[t], float(T), 12, RNG * 10 ** 5 + 1000 * t + 10 * s + k, 0.46 if mis else 0.5) for s in range(2) for k, T in enumerate(CP.T_GRID)]
            res = np.array(pool.map(CP._truth_job, jobs)).reshape(2, len(CP.T_GRID), 12, -1)
            feas = [CP.T_GRID[i] for i in range(len(CP.T_GRID)) if res[..., 2].mean(0)[i].max() >= CP.TARGET]
            labs.append(dict(mis=mis, t_min=int(feas[0]) if feas else None, obs=np.clip(res[0] + rng.normal(0, CP.SIG_LAB, res[0].shape), 0, 1)))
        rows = []
        for t, lab in enumerate(labs):
            r = dict(mis=lab["mis"], t_min=lab["t_min"])
            for name, (th, pr) in (("twin_prior", (th_prior, pred_prior)), ("twin_insitu", (th_post, pred_post))):
                hist, _ = CP.run_twin(th, pr, lab["obs"], np.random.default_rng(RNG + 100 + t))
                r[name] = dict(success=CP.first_success(hist, lab["t_min"]),
                               flagA=next((n for n, x in enumerate(hist, 1) if x["max_z"] > CP.Z_FLAG), None),
                               flagB=W.persistent_flag(hist))
            h = CP.run_gp(lab["obs"], np.random.default_rng(RNG + 200 + t)); r["gp_bo"] = dict(success=CP.first_success(h, lab["t_min"]))
            h = CP.run_sweep(lab["obs"]); r["sweep"] = dict(success=CP.first_success(h, lab["t_min"]))
            rows.append(r); print(t, r, flush=True)
        json.dump(rows, open(OUT / "fresh_labs.json", "w"), indent=1, default=int)
