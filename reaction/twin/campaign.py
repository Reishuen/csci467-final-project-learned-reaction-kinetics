"""Closed-loop synthesis campaigns on simulated labs: goal = BaTiO3 mole fraction >= 0.95 at the lowest temperature.
Each lab is a hidden truth theta* (drawn from the twin's posterior after the real Recipe I XRD, then run as fresh kMC with
its own seed) plus lab XRD noise (0.02). One experiment = one isothermal anneal (T, hours), read by XRD at the end.
Methods (same decision rule: Thompson sampling, then the lowest T and shortest time predicted to hit the target):
  twin_prior   physics twin starting from the MLIP prior only
  twin_insitu  physics twin starting from the prior updated on the real in-situ XRD (posterior_recipeI.npz)
  gp_bo        black-box GP on (T, log hours) -> purity, no physics
  sweep        trial and error: 12 h anneals from 800 C upward in 50 C steps
Success = a measured purity >= 0.95 at T <= T*_min + 50 C, T*_min = lowest grid temperature where the truth (mean of 2
seeds) reaches 0.95 within 12 h. Misspecified labs: the powder has 8 % less Ba than weighed (Ba share 0.46), which no
twin parameter can represent; the twin should flag it. Output: reaction/twin/campaign.json"""
import json
import os
import sys
import time
import warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import twin as W  # noqa: E402
import forward as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# TWIN_FORWARD=pnet runs the campaigns on the particle-contact network, from its posterior
PNET = os.environ.get("TWIN_FORWARD") == "pnet"
if PNET:
    sys.path.insert(0, str(ROOT / "reaction/pnet"))
    import pnet_forward as F
    W.F = F
    W.PRIOR_N["q_d"] = (W.PRIOR_N["q_d"][0], 0.5); W.PRIOR_SCALE[1] = 0.5
    W.use_het()
    W.SIGMA_OBS, W.NU_T = 0.06, 4.0
CACHE = ROOT / ("data/processed/twin_campaign_cache_pnet.npz" if PNET else "data/processed/twin_campaign_cache.npz")
T_GRID = np.arange(800, 1351, 50)
H_OPTS = np.array([1, 2, 4, 8, 12])
TARGET, SIG_LAB, MAX_EXP, M = 0.95, 0.02, 10, int(os.environ.get("TWIN_M", 512))
N_TRUTH, N_MIS, Z_FLAG = 24, 6, 4.0


def grid_conditions():
    return [(i, h) for i in range(len(T_GRID)) for h in H_OPTS]          # (T index, hours)


def choose(pur, rng, sample_idx):
    """pur (n_T, 12) purity for one posterior draw; lowest T then shortest time predicted >= target, else the best."""
    ok = [(i, h) for i, h in grid_conditions() if pur[i, h - 1] >= TARGET]
    if ok:
        return min(ok, key=lambda c: (T_GRID[c[0]], c[1]))
    return max(grid_conditions(), key=lambda c: pur[c[0], c[1] - 1])


def run_twin(start_th, start_pred, truth_obs, rng):
    """start_pred (M, nT, 12, 6). Returns list of experiments with flags."""
    logw = np.zeros(len(start_th)); hist = []
    for e in range(MAX_EXP):
        w = W.normalise(logw)
        j = rng.choice(len(w), p=w)
        i, h = choose(start_pred[j, :, :, 2], rng, j)
        y = truth_obs[i, h - 1]
        p = start_pred[:, i, h - 1]
        z = W.ppc_z(p, w, y)
        mu = (w[:, None] * p).sum(0)
        hist.append(dict(T=int(T_GRID[i]), h=int(h), purity=float(y[2]), pred=float(mu[2]),
                         max_z=float(np.abs(z).max()), worst=W.PHASES[int(np.abs(z).argmax())], ess=float(W.ess(w))))
        logw = logw + W.loglik(p[:, None, :], y[None, :])
    w = W.normalise(logw)
    return hist, w


def run_gp(truth_obs, rng):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    conds = grid_conditions()
    Xg = np.array([[(T_GRID[i] - 1075) / 275, np.log(h) / np.log(12)] for i, h in conds])
    X, Y, hist = [], [], []
    for e in range(MAX_EXP):
        if not X:
            c = (int(np.argmin(np.abs(T_GRID - 1075))), 4)
        else:
            k = ConstantKernel(0.1) * Matern([0.5, 0.5], (0.05, 5), nu=2.5) + WhiteKernel(SIG_LAB ** 2, (1e-5, 1e-1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(np.array(X), np.array(Y))
                s = g.sample_y(Xg, 1, random_state=int(rng.integers(1 << 30)))[:, 0]
            pur = np.full((len(T_GRID), 12), -1.0)
            for (i, h), v in zip(conds, s):
                pur[i, h - 1] = v
            c = choose(pur, rng, None)
        i, h = c
        y = truth_obs[i, h - 1]
        X.append([(T_GRID[i] - 1075) / 275, np.log(h) / np.log(12)]); Y.append(y[2])
        hist.append(dict(T=int(T_GRID[i]), h=int(h), purity=float(y[2])))
    return hist


def run_sweep(truth_obs):
    hist = []
    for i in range(len(T_GRID)):
        y = truth_obs[i, 11]
        hist.append(dict(T=int(T_GRID[i]), h=12, purity=float(y[2])))
        if y[2] >= TARGET or len(hist) >= MAX_EXP:
            break
    return hist


def first_success(hist, t_min):
    for n, r in enumerate(hist, 1):
        if r["purity"] >= TARGET and t_min is not None and r["T"] <= t_min + 50:
            return n
    return None


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(1)
    pool = W.pool()
    post = np.load(Path(__file__).parent / ("posterior_recipeI_pnet4.npz" if PNET else "posterior_recipeI.npz"))
    pth, pw = post["theta"], post["w"]
    # particle sets: prior draws, and posterior draws (resampled with a small jitter)
    th_prior = W.prior_sample(M, rng)
    th_post, _ = W.mixture_proposal(pth, pw, M, rng, defensive=0.0, shrink=0.3)
    # truths: fresh draws from the posterior, never identical to a particle
    th_truth, _ = W.mixture_proposal(pth, pw, N_TRUTH, rng, defensive=0.0, shrink=0.3)
    if CACHE.exists():
        c = np.load(CACHE); pred_prior, pred_post = c["pred_prior"], c["pred_post"]
        assert np.allclose(c["th_prior"], th_prior) and np.allclose(c["th_post"], th_post)
    else:
        pred_prior = W.run_anneals(th_prior, T_GRID, 12, 0, pool)
        pred_post = W.run_anneals(th_post, T_GRID, 12, 10 ** 6, pool)
        np.savez(CACHE, pred_prior=pred_prior, pred_post=pred_post, th_prior=th_prior, th_post=th_post)
    print(f"particles ready {time.perf_counter()-t0:.0f} s", flush=True)
    # truth responses: 2 seeds; seed A is what the lab measures (plus noise), mean of A and B defines T*_min
    labs = []
    for t in range(N_TRUTH):
        mis = t >= N_TRUTH - N_MIS
        share = 0.46 if mis else 0.5
        jobs = [(th_truth[t], float(T), 12, 5 * 10 ** 7 + 1000 * t + 10 * s + k, share) for s in range(2) for k, T in enumerate(T_GRID)]
        res = np.array(pool.map(_truth_job, jobs)).reshape(2, len(T_GRID), 12, -1)
        mean_pur = res[..., 2].mean(0)
        feas = [T_GRID[i] for i in range(len(T_GRID)) if mean_pur[i].max() >= TARGET]
        obs = np.clip(res[0] + rng.normal(0, SIG_LAB, res[0].shape), 0, 1)
        labs.append(dict(theta=th_truth[t].round(3).tolist(), misspecified=bool(mis), t_min=int(feas[0]) if feas else None, obs=obs))
    print(f"labs ready {time.perf_counter()-t0:.0f} s", flush=True)
    results = []
    for t, lab in enumerate(labs):
        r = dict(lab={k: v for k, v in lab.items() if k != "obs"})
        for name, (th, pr) in (("twin_prior", (th_prior, pred_prior)), ("twin_insitu", (th_post, pred_post))):
            hist, w = run_twin(th, pr, lab["obs"], np.random.default_rng(100 + t))
            mean = (w[:, None] * th).sum(0); sd = np.sqrt((w[:, None] * (th - mean) ** 2).sum(0))
            flag_at = next((n for n, x in enumerate(hist, 1) if x["max_z"] > Z_FLAG), None)
            r[name] = dict(hist=hist, success_at=first_success(hist, lab["t_min"]), flag_at=flag_at,
                           theta_mean=mean.round(3).tolist(), theta_sd=sd.round(3).tolist())
        h = run_gp(lab["obs"], np.random.default_rng(200 + t)); r["gp_bo"] = dict(hist=h, success_at=first_success(h, lab["t_min"]))
        h = run_sweep(lab["obs"]); r["sweep"] = dict(hist=h, success_at=first_success(h, lab["t_min"]))
        results.append(r)
        print(t, "mis" if lab["misspecified"] else "   ", "T*min", lab["t_min"],
              {k: (r[k]["success_at"], r[k].get("flag_at")) for k in ("twin_prior", "twin_insitu", "gp_bo", "sweep")}, flush=True)
    json.dump(dict(T_grid=T_GRID.tolist(), hours=H_OPTS.tolist(), target=TARGET, sigma_lab=SIG_LAB, max_exp=MAX_EXP,
                   z_flag=Z_FLAG, M=M, results=results, wall_s=round(time.perf_counter() - t0, 1)),
              open(Path(__file__).parent / ("campaign_pnet.json" if PNET else "campaign.json"), "w"), indent=1, default=float)


def _truth_job(a):
    th, T, hours, seed, share = a
    return F.to_mole(F.anneal(th, T, hours, seed, ba_share=share)[0])


if __name__ == "__main__":
    main()
