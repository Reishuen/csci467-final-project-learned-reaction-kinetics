"""The twin against real data: the Recipe I in-situ XRD (reaction/twin/recipeI_xrd.csv) is revealed one scan at a time.
After each scan the twin (1) checks the scan against its prediction (posterior predictive z-score, and a model-free Ba/Ti
balance check), (2) updates the barriers (population Monte Carlo over exact kMC runs), and (3) forecasts the scans it has
not seen yet. Baselines on the same forecasts: the MLIP prior with no updating, and a black-box Gaussian process per phase
over temperature. At the end it recommends an isothermal anneal for phase-pure BaTiO3 from the final posterior.
Output: reaction/twin/realdata.json"""
import json
import os
import sys
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.stats import chi2
sys.path.insert(0, str(Path(__file__).parent))
import digitise_xrd as X  # noqa: E402
import twin as W  # noqa: E402

# TWIN_FORWARD=pnet swaps in the particle-contact network; TWIN_QD_SD widens the q_d prior; TWIN_TAG names the outputs
TAG = os.environ.get("TWIN_TAG", "")
if os.environ.get("TWIN_FORWARD") == "pnet":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pnet"))
    import pnet_forward
    W.F = pnet_forward
if os.environ.get("TWIN_QD_SD"):
    W.PRIOR_N["q_d"] = (W.PRIOR_N["q_d"][0], float(os.environ["TWIN_QD_SD"]))
    W.PRIOR_SCALE[1] = W.PRIOR_N["q_d"][1]

if os.environ.get("TWIN_HET"):
    W.use_het()
if os.environ.get("TWIN_SIGMA"):
    W.SIGMA_OBS = float(os.environ["TWIN_SIGMA"])       # measurement noise + structural model error
if os.environ.get("TWIN_NU"):
    W.NU_T = float(os.environ["TWIN_NU"])
ROUNDS = int(os.environ.get("TWIN_ROUNDS", 3))

N, SEED = int(os.environ.get("TWIN_N", 2048)), int(os.environ.get("TWIN_SEED", 0))
T_GRID_C = np.arange(800, 1351, 50)
HOURS, TARGET = 12, 0.95


def gp_forecast(T, obs, k, T_all):
    """Black box: independent GP per phase on scaled temperature, trained on scans < k (0-based k = number seen)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    x = (T[:k] - 900) / 300; xa = (T_all - 900) / 300
    mu, sd = np.zeros((len(T_all), obs.shape[1])), np.zeros((len(T_all), obs.shape[1]))
    for p in range(obs.shape[1]):
        kern = ConstantKernel(0.1) * RBF(0.5, (0.05, 5)) + WhiteKernel(W.SIGMA_OBS ** 2, (1e-5, 1e-1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(x[:, None], obs[:k, p])
        m, s = g.predict(xa[:, None], return_std=True)
        mu[:, p] = m; sd[:, p] = s
    return mu, sd


def scores(pred_draws, obs, sl):
    """MAE of the predictive mean and coverage of central 90 % intervals on the scans in slice sl."""
    if sl.start >= len(obs):
        return None, None
    m = pred_draws[:, sl].mean(0)
    lo, hi = np.quantile(pred_draws[:, sl], [0.05, 0.95], 0)
    o = obs[sl]
    return float(np.abs(m - o).mean()), float(((o >= lo - 1e-9) & (o <= hi + 1e-9)).mean())


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    T, obs = X.load()
    n_scan = len(T)
    pool = W.pool()
    th = W.prior_sample(N, rng)
    lq = W.prior_logpdf(th)
    pred = W.run_ramp(th, T, 0, pool)                                     # (N, scans, 6)
    prior_pred, prior_w = pred.copy(), np.full(N, 1 / N)
    stages, seed_ctr, n_sims = [], N, N
    logw = W.prior_logpdf(th) - lq                                        # = 0: prior draws
    w = W.normalise(logw)
    for k in range(n_scan + 1):                                          # k = number of scans seen
        rec = dict(seen=k)
        if k > 0:
            o = obs[k - 1]
            z = W.ppc_z(pred[:, k - 1], w, o)
            bal = W.ba_ti_balance(o)
            rec.update(z=z.round(2).tolist(), max_abs_z=float(np.abs(z).max()), worst_phase=W.PHASES[int(np.abs(z).argmax())],
                       ba_fraction=round(bal, 3))
            # update with scan k (exact likelihood on all scans seen), rejuvenate if the population degenerates
            logw = W.prior_logpdf(th) + W.loglik(pred[:, :k], obs[:k]) - lq
            w = W.normalise(logw)
            for _ in range(ROUNDS):                                       # rejuvenation rounds per scan
                if W.ess(w) >= N / 3:
                    break
                th, lq = W.mixture_proposal(th, w, N, rng)
                pred = W.run_ramp(th, T, seed_ctr, pool); seed_ctr += N; n_sims += N
                logw = W.prior_logpdf(th) + W.loglik(pred[:, :k], obs[:k]) - lq
                w = W.normalise(logw)
            rec["rejuvenated_ess"] = round(float(W.ess(w)), 1)
            chi_min = float(-2 * W.loglik(pred[:, :k], obs[:k]).max())
            dof = max(6 * k - 4, 1)
            rec.update(chi2_min=round(chi_min, 1), dof=dof, misfit_p=float(chi2.sf(chi_min, dof)))
        rec["ess"] = round(float(W.ess(w)), 1)
        mean = (w[:, None] * th).sum(0); sd = np.sqrt((w[:, None] * (th - mean) ** 2).sum(0))
        rec["theta_mean"] = dict(zip(W.NAMES, mean.round(3).tolist())); rec["theta_sd"] = dict(zip(W.NAMES, sd.round(3).tolist()))
        draws = W.predictive(pred, w, rng)
        rec["pred_mean"] = draws.mean(0).round(4).tolist()
        rec["pred_lo"] = np.quantile(draws, 0.05, 0).round(4).tolist(); rec["pred_hi"] = np.quantile(draws, 0.95, 0).round(4).tolist()
        fut = slice(k, n_scan)
        rec["twin_mae"], rec["twin_cov"] = scores(draws, obs, fut)
        rec["prior_mae"], rec["prior_cov"] = scores(W.predictive(prior_pred, prior_w, rng), obs, fut)
        if k >= 3 and k < n_scan:
            mu, sd_ = gp_forecast(T, obs, k, T)
            gd = np.clip(mu[None] + sd_[None] * rng.standard_normal((2000,) + mu.shape), 0, 1)
            rec["gp_mae"], rec["gp_cov"] = scores(gd, obs, fut)
            rec["gp_mean"] = mu.round(4).tolist()
        stages.append(rec)
        print(f"seen {k:2d}  ess {rec['ess']:7.1f}  z {rec.get('max_abs_z', 0):5.1f} {rec.get('worst_phase', ''):8s} "
              f"Ba {rec.get('ba_fraction', '-')}  misfit p {rec.get('misfit_p', '-')}  "
              f"forecast MAE twin {rec['twin_mae']} prior {rec['prior_mae']} gp {rec.get('gp_mae')}  "
              f"q_nuc {mean[0]:.2f}±{sd[0]:.2f} q_d {mean[1]:.2f}±{sd[1]:.2f} g {mean[2]:.2f} step {10**mean[3]/60:.0f} min", flush=True)
    # recommendation from the final posterior: isothermal anneals, purity = BaTiO3 mole fraction
    idx = rng.choice(N, 256, p=w)
    n_ann = 0 if os.environ.get("TWIN_SKIP_ANNEAL") else 256
    ann = W.run_anneals(th[idx[:n_ann or 1]], T_GRID_C, HOURS, 10 ** 7, pool); n_sims += n_ann * len(T_GRID_C)
    purity = ann[..., 2]                                                  # (256, nT, hours)
    p_hit = (purity >= TARGET).mean(0)
    rec = dict(T_C=T_GRID_C.tolist(), hours=list(range(1, HOURS + 1)), p_hit=p_hit.round(3).tolist(),
               purity_mean=purity.mean(0).round(3).tolist(), purity_lo=np.quantile(purity, 0.05, 0).round(3).tolist(),
               purity_hi=np.quantile(purity, 0.95, 0).round(3).tolist(),
               other_mean=ann.mean(0).round(3).tolist())
    ok = [(T_GRID_C[i], h + 1) for i in range(len(T_GRID_C)) for h in range(HOURS) if p_hit[i, h] >= 0.5]
    rec["recommend"] = dict(T_C=int(ok[0][0]), hours=int(ok[0][1])) if ok else None
    out = dict(T_K=T.tolist(), obs=obs.tolist(), phases=W.PHASES, N=N, sigma_obs=W.SIGMA_OBS, n_kmc_runs=n_sims,
               prior=dict(normal=W.PRIOR_N, uniform=W.PRIOR_U), stages=stages, anneal=rec,
               posterior_samples=th[idx].round(4).tolist(), wall_s=round(time.perf_counter() - t0, 1))
    json.dump(out, open(Path(__file__).parent / f"realdata{TAG}.json", "w"), indent=1)
    np.savez(Path(__file__).parent / f"posterior_recipeI{TAG}.npz", theta=th, w=w)
    print("recommendation", rec["recommend"], f"wall {out['wall_s']} s, kMC runs {n_sims}")


if __name__ == "__main__":
    main()
