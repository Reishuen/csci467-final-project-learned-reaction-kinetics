"""ReactCA baseline: published ReactCA curves for Recipe I (digitised in reaction/compare_reactca2.json) read at the 16 XRD
scans and scored like the other methods (ReactCA does not learn, so its forecast of unseen scans is its curve).
The x axis is aligned to the scans by fitting a linear map on the experiment panel, which shares the axis (fit MAE 0.027).
Raw fractions are used (they sum to ~0.5 after onset: the rest is in phases ReactCA predicts but XRD does not show).
Usage (from reaction/twin): python3 reactca_baseline.py -> out/reactca_baseline.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import digitise_xrd as X
T, O = X.load(); n = len(T)
d = json.load(open(Path(__file__).resolve().parents[1] / "compare_reactca2.json"))["digitised"]
ph = ["BaCO3", "Ba2TiO4", "BaTiO3", "BaTi2O5", "BaTi4O9", "TiO2"]
def at(src, p, xq):
    c = src.get(p)
    if not c or len(c["x"]) < 2: return np.zeros(len(xq))
    x, y = np.array(c["x"]), np.array(c["y"]); o = np.argsort(x); return np.interp(xq, x[o], y[o])
best = min(((np.abs(np.stack([at(d["experiment"], p, a + b * np.arange(n)) for p in ph], 1) - O).mean(), a, b)
            for a in np.linspace(0, 0.3, 61) for b in np.linspace(0.03, 0.08, 51)))
xq = best[1] + best[2] * np.arange(n); R = np.stack([at(d["reactca"], p, xq) for p in ph], 1)
st = {}
for k in range(3, n):
    fut = np.arange(k, n); e = np.abs(R - O); near, far = fut[fut < k + 3], fut[fut >= k + 3]
    st[k] = dict(mae=float(e[fut].mean()), mae_near=float(e[near].mean()), mae_far=float(e[far].mean()) if len(far) else None)
yo, yp = O[3:16], R[3:16]
out = dict(align_mae=float(best[0]), pred=R.round(4).tolist(), stages=st,
           mae_near=float(np.mean([v["mae_near"] for v in st.values()])), mae_far=float(np.mean([v["mae_far"] for v in st.values() if v["mae_far"] is not None])),
           mae_all=float(np.mean([v["mae"] for v in st.values()])), r2_pooled=float(1 - ((yo - yp) ** 2).sum() / ((yo - yo.mean()) ** 2).sum()))
json.dump(out, open(Path(__file__).parent / "out/reactca_baseline.json", "w"), indent=1)
print({k: (round(v, 3) if isinstance(v, float) else None) for k, v in out.items() if k not in ("pred", "stages")})
