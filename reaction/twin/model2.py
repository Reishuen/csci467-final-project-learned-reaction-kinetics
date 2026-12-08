"""Configurable priors for the twin. Each model is a list of (name, kind, a, b): kind 'n' = Normal(a, b), 'u' = Uniform(a, b)."""
import numpy as np
from scipy.stats import norm

BASE = [("q_nuc", "n", 4.81, 0.30), ("q_d", "n", 2.50, 0.30), ("g_b2t", "u", 0.10, 0.50),
        ("log10_step_s", "u", np.log10(120), np.log10(3600))]
GAMMA = [("g_bt", "u", 0.10, 0.50), ("g_bt2", "u", 0.10, 0.50)]
HIDDEN = [("log10_kH", "u", -7.0, -2.0), ("E_H", "n", 2.6, 0.5)]
MODELS = {"v1": BASE, "gamma": BASE + GAMMA, "hidden": BASE + HIDDEN, "v2": BASE + GAMMA + HIDDEN}


class Model:
    def __init__(self, key):
        self.key, self.spec = key, MODELS[key]
        self.names = [s[0] for s in self.spec]
        self.scale = np.array([s[3] if s[1] == "n" else s[3] - s[2] for s in self.spec])

    def sample(self, n, rng):
        return np.stack([rng.normal(a, b, n) if k == "n" else rng.uniform(a, b, n) for _, k, a, b in self.spec], 1)

    def logpdf(self, th):
        lp = np.zeros(len(th))
        for j, (_, k, a, b) in enumerate(self.spec):
            lp = lp + (norm.logpdf(th[:, j], a, b) if k == "n" else np.where((th[:, j] >= a) & (th[:, j] <= b), -np.log(b - a), -np.inf))
        return lp

    def params(self, th):
        return dict(zip(self.names, th))
