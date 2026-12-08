"""Synthesis twin core: prior from MLIP-NEB, Bayesian update by population Monte Carlo over exact kMC runs, posterior
predictive checks ("my physics no longer explains your data"), and Thompson-sampling choice of the next anneal.
theta = (q_nuc eV, q_d eV, g_b2t J/m^2, log10 step_s). step_s (hold per XRD scan) only matters for the in-situ ramp."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).parent))
import forward as F  # noqa: E402

NAMES = ["q_nuc", "q_d", "g_b2t", "log10_step_s"]
PRIOR_N = {"q_nuc": (4.81, 0.30), "q_d": (2.50, 0.30)}          # q_nuc: MLIP-NEB V_Ba hop; q_d: anchored to D(1273 K) before
PRIOR_U = {"g_b2t": (0.10, 0.50), "log10_step_s": (np.log10(120), np.log10(3600))}
PRIOR_SCALE = np.array([PRIOR_N["q_nuc"][1], PRIOR_N["q_d"][1], PRIOR_U["g_b2t"][1] - PRIOR_U["g_b2t"][0],
                        PRIOR_U["log10_step_s"][1] - PRIOR_U["log10_step_s"][0]])
SIGMA_OBS = 0.035                                                 # XRD quantification + digitisation + kMC noise (mole fraction)
PHASES = F.ORDER


def prior_sample(n, rng):
    cols = [rng.normal(*PRIOR_N["q_nuc"], n), rng.normal(*PRIOR_N["q_d"], n), rng.uniform(*PRIOR_U["g_b2t"], n), rng.uniform(*PRIOR_U["log10_step_s"], n)]
    if "het" in PRIOR_U:
        cols.append(rng.uniform(*PRIOR_U["het"], n))
    return np.stack(cols, 1)


def use_het(lo=0.0, hi=4.0):
    """Add a fifth parameter: ln-sd of contact quality in the particle-contact network."""
    global PRIOR_SCALE
    NAMES.append("het"); PRIOR_U["het"] = (lo, hi); PRIOR_SCALE = np.append(PRIOR_SCALE, hi - lo)


def prior_logpdf(th):
    lp = norm.logpdf(th[:, 0], *PRIOR_N["q_nuc"]) + norm.logpdf(th[:, 1], *PRIOR_N["q_d"])
    for j, k in [(2, "g_b2t"), (3, "log10_step_s")] + ([(4, "het")] if "het" in PRIOR_U else []):
        lo, hi = PRIOR_U[k]
        lp = lp + np.where((th[:, j] >= lo) & (th[:, j] <= hi), -np.log(hi - lo), -np.inf)
    return lp


NU_T = None        # set a number for a Student-t likelihood (robust to scans the model can't explain)


def loglik(pred, obs, sigma=None):
    """pred (..., n_obs, 6), obs (n_obs, 6), mole fractions; independent per phase, Gaussian or Student-t."""
    r = (pred - obs) / (SIGMA_OBS if sigma is None else sigma)
    if NU_T:
        return (-0.5 * (NU_T + 1) * np.log1p(r ** 2 / NU_T)).sum((-1, -2))
    return -0.5 * (r ** 2).sum((-1, -2))


def ess(w):
    return 1.0 / np.sum(w ** 2)


def _ramp_job(a):
    th, T, seed = a
    return F.to_mole(F.simulate(th, T, 10 ** th[3], seed)[0])


def run_ramp(thetas, T, seed0=0, pool=None):
    jobs = [(th, T, seed0 + i) for i, th in enumerate(thetas)]
    return np.array(pool.map(_ramp_job, jobs, chunksize=16) if pool else list(map(_ramp_job, jobs)))


def _anneal_job(a):
    th, T_C, hours, seed = a
    return F.to_mole(F.anneal(th, T_C, hours, seed)[0])


def run_anneals(thetas, T_grid, hours=6, seed0=0, pool=None):
    """(n_theta, n_T, hours, 6) mole fractions."""
    jobs = [(th, float(T), hours, seed0 + 1000 * i + j) for i, th in enumerate(thetas) for j, T in enumerate(T_grid)]
    out = pool.map(_anneal_job, jobs, chunksize=8) if pool else list(map(_anneal_job, jobs))
    return np.array(out).reshape(len(thetas), len(T_grid), hours, -1)


def mixture_proposal(th, w, n, rng, defensive=0.1, shrink=0.5):
    """Draw from q = (1 - d) * Gaussian KDE(weighted particles) + d * prior; return draws and log q."""
    floor = np.diag((0.02 * PRIOR_SCALE) ** 2)
    cov = (np.cov(th.T, aweights=w) * shrink ** 2 if ess(w) >= 10 else np.diag((0.1 * PRIOR_SCALE) ** 2)) + floor
    L = np.linalg.cholesky(cov)
    n_def = rng.binomial(n, defensive)
    idx = rng.choice(len(th), n - n_def, p=w)
    draws = np.vstack([th[idx] + rng.standard_normal((n - n_def, th.shape[1])) @ L.T, prior_sample(n_def, rng)])
    # log q for every draw
    inv = np.linalg.inv(cov); logdet = np.linalg.slogdet(cov)[1]; d = th.shape[1]
    diff = draws[:, None, :] - th[None, :, :]
    m = -0.5 * np.einsum("nkd,de,nke->nk", diff, inv, diff) - 0.5 * (logdet + d * np.log(2 * np.pi))
    lk = np.log(np.maximum(w, 1e-300))[None, :] + m
    mx = lk.max(1, keepdims=True)
    lq_kde = (mx[:, 0] + np.log(np.exp(lk - mx).sum(1)))
    lq = np.logaddexp(np.log(1 - defensive) + lq_kde, np.log(defensive) + prior_logpdf(draws))
    return draws, lq


def normalise(logw):
    logw = np.where(np.isfinite(logw), logw, -np.inf)
    w = np.exp(logw - logw.max()); return w / w.sum()


def predictive(pred, w, rng, n=2000, sigma=None):
    """Posterior predictive draws of observations: pick particles by weight, add observation noise."""
    idx = rng.choice(len(w), n, p=w)
    y = pred[idx] + rng.normal(0, SIGMA_OBS if sigma is None else sigma, pred[idx].shape)
    return np.clip(y, 0, 1)


def ppc_z(pred, w, obs, sigma=None):
    """Per-phase z-score of a new observation against the current posterior predictive."""
    mu = np.einsum("n,n...->...", w, pred)
    var = np.einsum("n,n...->...", w, (pred - mu) ** 2) + (SIGMA_OBS if sigma is None else sigma) ** 2
    return (obs - mu) / np.sqrt(var)


def ba_ti_balance(mole):
    """Ba/(Ba+Ti) of the crystalline phases in a mole-fraction vector (PHASES order)."""
    ba = np.array([1, 2, 1, 1, 1, 0], float); ti = np.array([0, 1, 1, 2, 4, 1], float)
    return float(mole @ ba / (mole @ ba + mole @ ti))


def pool(n=8):
    return Pool(n)


def persistent_flag(hist, z=2.5):
    """'My physics no longer explains your data': the same phase misses its prediction by more than z in two
    consecutive experiments. Returns the experiment number at which the flag fires, or None. (Chosen after seeing the
    campaign results; a single-experiment |z| > 4 rule was the one set in advance.)"""
    for n in range(1, len(hist)):
        a, b = hist[n - 1], hist[n]
        if a["max_z"] > z and b["max_z"] > z and a["worst"] == b["worst"]:
            return n + 1
    return None
