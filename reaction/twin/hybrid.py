"""Hybrid = twin posterior predictive + zero-mean GP discrepancy per phase, fit to the residuals of the scans seen so far
(modular calibration: theta first, then delta). Scored with the same rolling-origin protocol as realdata.py.
Usage: python3 hybrid.py out/replay_v1_2048_0 [out/replay_v2_2048_0 ...]  -> out/hybrid_results.json"""
import json, sys, warnings
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
import digitise_xrd as X, realdata as RD

T, OBS = X.load(); n = len(T); x = (T - 900) / 300
PH = ["BaCO3", "Ba2TiO4", "BaTiO3", "BaTi2O5", "BaTi4O9", "TiO2"]
LMIN = [0.02, 0.05, 0.1, 0.2, 0.5]
STAGES, DEV = range(3, n), range(3, 9)


def gp_fit_predict(y, k, lmin, sigma=0.035):
    mu, sd = np.zeros((n, 6)), np.zeros((n, 6))
    for p in range(6):
        kern = ConstantKernel(0.01, (1e-5, 1)) * RBF(max(0.5, lmin), (lmin, 5)) + WhiteKernel(sigma ** 2, (1e-5, 1e-1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(x[:k, None], y[:k, p])
        m, s = g.predict(x[:, None], return_std=True)
        noise = g.kernel_.k2.noise_level
        mu[:, p] = m; sd[:, p] = np.sqrt(np.maximum(s ** 2 - noise, 0))
    return mu, sd


def metrics(d, k):
    """d: (draws, 16, 6). Future scans k..15: MAE, coverage, width; and split near (h<=3) / far (h>=4)."""
    m = d.mean(0); lo, hi = np.quantile(d, [0.05, 0.95], 0)
    err = np.abs(m - OBS); cov = (OBS >= lo - 1e-9) & (OBS <= hi + 1e-9); wid = hi - lo
    fut = np.arange(k, n); near = fut[fut < k + 3]; far = fut[fut >= k + 3]
    f = lambda a, idx: float(a[idx].mean()) if len(idx) else None
    return dict(mae=f(err, fut), cov=f(cov, fut), width=f(wid, fut), mae_near=f(err, near), cov_near=f(cov, near),
                mae_far=f(err, far), cov_far=f(cov, far), onestep=m[k].tolist())


def evaluate(tag, rng):
    z = np.load(tag + ".npz"); draws, mean = z["draws"].astype(float), z["mean"]
    res = {"prior": {}, "twin": {}, "gp": {}}
    res.update({f"hybrid_l{l}": {} for l in LMIN})
    for k in STAGES:
        res["twin"][k] = metrics(draws[k], k)
        res["prior"][k] = metrics(draws[0], k)
        mu, sd = RD.gp_forecast(T, OBS, k, T)
        res["gp"][k] = metrics(np.clip(mu[None] + sd[None] * rng.standard_normal((2000,) + mu.shape), 0, 1), k)
        for l in LMIN:
            dmu, dsd = gp_fit_predict(OBS - mean[k], k, l)
            h = np.clip(draws[k] + dmu[None] + dsd[None] * rng.standard_normal(draws[k].shape), 0, 1)
            res[f"hybrid_l{l}"][k] = metrics(h, k)
    dev = {l: np.mean([res[f"hybrid_l{l}"][k]["mae"] for k in DEV]) for l in LMIN}
    best = min(dev, key=dev.get)
    res["hybrid"] = res[f"hybrid_l{best}"]
    return res, dict(dev_mae=dev, chosen_lmin=best)


def r2_onestep(stage_res):
    yp = np.array([stage_res[k]["onestep"] for k in STAGES]); yo = OBS[list(STAGES)]
    out = {}
    for p in range(6):
        ss = ((yo[:, p] - yo[:, p].mean()) ** 2).sum()
        out[PH[p]] = None if ss < 1e-9 else float(1 - ((yo[:, p] - yp[:, p]) ** 2).sum() / ss)
    out["pooled"] = float(1 - ((yo - yp) ** 2).sum() / ((yo - yo.mean()) ** 2).sum())
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0); allres = {}
    for tag in sys.argv[1:]:
        res, sel = evaluate(tag, rng)
        allres[tag] = dict(selection=sel, stages={m: {str(k): v for k, v in r.items()} for m, r in res.items()},
                           r2={m: r2_onestep(res[m]) for m in ("prior", "twin", "gp", "hybrid")})
        print(tag, sel)
        print(f"{'k':>3} " + " ".join(f"{m:>16}" for m in ("prior", "twin", "gp", "hybrid")))
        for k in STAGES:
            print(f"{k:3d} " + " ".join(f"{res[m][k]['mae']:.3f}/{res[m][k]['cov']:.2f}/{res[m][k]['width']:.2f}" for m in ("prior", "twin", "gp", "hybrid")))
        for m in ("twin", "gp", "hybrid"):
            nr = [res[m][k]["mae_near"] for k in STAGES]; fr = [res[m][k]["mae_far"] for k in STAGES if res[m][k]["mae_far"] is not None]
            cn = [res[m][k]["cov_near"] for k in STAGES]; cf = [res[m][k]["cov_far"] for k in STAGES if res[m][k]["cov_far"] is not None]
            print(m, "near mae %.3f cov %.2f | far mae %.3f cov %.2f" % (np.mean(nr), np.mean(cn), np.mean(fr), np.mean(cf)))
        print("R2", {m: {a: (round(b, 2) if b is not None else None) for a, b in v.items()} for m, v in allres[tag]["r2"].items()})
    json.dump(allres, open("out/hybrid_" + sys.argv[1].split("/")[-1] + ".json", "w"), indent=1)
