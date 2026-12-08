"""Rolling-origin replay of the Recipe I in-situ XRD for any twin model in model2.MODELS (same algorithm as realdata.py:
population Monte Carlo over exact kMC runs, rejuvenation while ESS < N/3). Also saves, at every stage, the posterior
predictive draws needed by the hybrid. Usage: python3 final_replay.py MODEL [N] [SEED]  -> out/replay_MODEL_N_SEED.{json,npz}"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import chi2
sys.path.insert(0, str(Path(__file__).parent))
import forward as F, forward2 as F2, digitise_xrd as X, twin as W, realdata as RD  # noqa: E401
from model2 import Model

M = Model(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 2048; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
import os
ROUNDS, NDRAW = int(os.environ.get("ROUNDS", 3)), 2000
T, OBS = X.load()


def job(a):
    th, seed = a
    p = M.params(th)
    m = F.to_mole(F2.simulate(p, T, 10 ** p["log10_step_s"], seed))
    if os.environ.get("HIDE_B2T"):                    # observation operator: Ba2TiO4 is XRD-invisible
        m[:, 1] = 0; m = m / np.maximum(m.sum(1, keepdims=True), 1e-12)
    return m


def run(thetas, seed0, pool):
    return np.array(pool.map(job, [(th, seed0 + i) for i, th in enumerate(thetas)], chunksize=16))


def proposal(th, w, n, rng, defensive=0.1, shrink=0.5):
    floor = np.diag((0.02 * M.scale) ** 2)
    cov = (np.cov(th.T, aweights=w) * shrink ** 2 if W.ess(w) >= 10 else np.diag((0.1 * M.scale) ** 2)) + floor
    L = np.linalg.cholesky(cov)
    n_def = rng.binomial(n, defensive)
    idx = rng.choice(len(th), n - n_def, p=w)
    draws = np.vstack([th[idx] + rng.standard_normal((n - n_def, th.shape[1])) @ L.T, M.sample(n_def, rng)])
    inv = np.linalg.inv(cov); logdet = np.linalg.slogdet(cov)[1]; d = th.shape[1]
    lq_kde = np.empty(len(draws))
    for s in range(0, len(draws), 512):
        diff = draws[s:s + 512, None, :] - th[None, :, :]
        m = -0.5 * np.einsum("nkd,de,nke->nk", diff, inv, diff) - 0.5 * (logdet + d * np.log(2 * np.pi))
        lk = np.log(np.maximum(w, 1e-300))[None, :] + m
        mx = lk.max(1, keepdims=True); lq_kde[s:s + 512] = mx[:, 0] + np.log(np.exp(lk - mx).sum(1))
    lq = np.logaddexp(np.log(1 - defensive) + lq_kde, np.log(defensive) + M.logpdf(draws))
    return draws, lq


def main():
    import pickle
    t0 = time.perf_counter(); pool = Pool(4)
    n = len(T); BUDGET = float(os.environ.get("BUDGET", 1e9))
    ck = Path(f"out/ckpt_{M.key}_{N}_{SEED}_r{ROUNDS}{'_hide' if os.environ.get('HIDE_B2T') else ''}.pkl")
    mid = None
    if ck.exists():
        S = pickle.load(open(ck, "rb")); rng = S["rng"]
        th, lq, pred, w, seed_ctr, n_sims, stages, draws_all, mean_all, k0, mid = (S[a] for a in
            ("th", "lq", "pred", "w", "seed_ctr", "n_sims", "stages", "draws_all", "mean_all", "k0", "mid"))
    else:
        rng = np.random.default_rng(SEED)
        th = M.sample(N, rng); lq = M.logpdf(th)
        pred = run(th, SEED * 10 ** 7, pool); seed_ctr, n_sims = SEED * 10 ** 7 + N, N
        w = np.full(N, 1 / N)
        stages, draws_all, mean_all, k0 = [], [], [], 0

    def save(k, mid):
        pickle.dump(dict(rng=rng, th=th, lq=lq, pred=pred, w=w, seed_ctr=seed_ctr, n_sims=n_sims, stages=stages,
                         draws_all=draws_all, mean_all=mean_all, k0=k, mid=mid), open(ck, "wb"))
        print("checkpoint at stage", k, "mid" if mid else "", flush=True)

    for k in range(k0, n + 1):
        if mid is not None:
            rec, done = mid["rec"], mid["done"]; mid = None
        else:
            if time.perf_counter() - t0 > BUDGET:
                save(k, None); return
            rec, done = dict(seen=k), 0
            if k > 0:
                o = OBS[k - 1]
                z = W.ppc_z(pred[:, k - 1], w, o)
                rec.update(z=z.round(2).tolist(), max_abs_z=float(np.abs(z).max()), worst_phase=W.PHASES[int(np.abs(z).argmax())],
                           ba_fraction=round(W.ba_ti_balance(o), 3))
                w = W.normalise(M.logpdf(th) + W.loglik(pred[:, :k], OBS[:k]) - lq)
        if k > 0:
            while done < ROUNDS and W.ess(w) < N / 3:
                if time.perf_counter() - t0 > BUDGET:
                    save(k, dict(rec=rec, done=done)); return
                th, lq = proposal(th, w, N, rng)
                pred = run(th, seed_ctr, pool); seed_ctr += N; n_sims += N
                w = W.normalise(M.logpdf(th) + W.loglik(pred[:, :k], OBS[:k]) - lq)
                done += 1
            rec["rounds"] = done
            chi_min = float(-2 * W.loglik(pred[:, :k], OBS[:k]).max()); dof = max(6 * k - len(M.names), 1)
            rec.update(chi2_min=round(chi_min, 1), dof=dof, misfit_p=float(chi2.sf(chi_min, dof)))
        rec["ess"] = round(float(W.ess(w)), 1)
        mean = (w[:, None] * th).sum(0); sd = np.sqrt((w[:, None] * (th - mean) ** 2).sum(0))
        rec["theta_mean"] = dict(zip(M.names, mean.round(3).tolist())); rec["theta_sd"] = dict(zip(M.names, sd.round(3).tolist()))
        d = W.predictive(pred, w, rng, NDRAW)
        draws_all.append(d.astype(np.float32)); mean_all.append(np.einsum("n,n...->...", w, pred))
        rec["twin_mae"], rec["twin_cov"] = RD.scores(d, OBS, slice(k, n))
        stages.append(rec)
        print(f"{M.key} seen {k:2d} ess {rec['ess']:7.1f} z {rec.get('max_abs_z', 0):4.1f} {rec.get('worst_phase', ''):8s} "
              f"mae {rec['twin_mae']} cov {rec['twin_cov']} " + " ".join(f"{a}={b:.2f}" for a, b in zip(M.names, mean)), flush=True)
    idx = rng.choice(N, 256, p=w)
    out = dict(model=M.key, names=M.names, N=N, seed=SEED, n_kmc_runs=n_sims, stages=stages,
               posterior_samples=th[idx].round(4).tolist(), wall_s=round(time.perf_counter() - t0, 1))
    Path("out").mkdir(exist_ok=True)
    tag = f"out/replay_{M.key}_{N}_{SEED}" + (f"_r{ROUNDS}" if ROUNDS != 3 else "") + ("_hideB2T" if os.environ.get("HIDE_B2T") else "")
    json.dump(out, open(tag + ".json", "w"), indent=1)
    np.savez_compressed(tag + ".npz", draws=np.array(draws_all), mean=np.array(mean_all), theta=th, w=w)
    ck.unlink(missing_ok=True)
    print("done", out["wall_s"], "s", n_sims, "runs")


if __name__ == "__main__":
    main()
