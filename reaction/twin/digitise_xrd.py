"""Digitise the in-situ XRD of Recipe I (BaCO3 + TiO2; Gallant et al., Chem. Mater. 2024, Fig. 4b, experiment from
McDermott et al.) into one row per XRD scan (the 16 markers). Axis calibration from the panel itself:
mole fraction 0 at y = 166.7 px and 1 at y = 39 px; temperature (right axis) 400 K at y = 166 px, 26.6 px per 200 K.
Temperature at each scan is read from the red dashed programme line (column medians, monotone interpolation).
Source image: data/raw/reactca/fig4.jpg (700 px wide). Uncertainty: about +/-0.02 in fraction, +/-15 K.
Output: reaction/twin/recipeI_xrd.csv"""
import csv
from pathlib import Path
import numpy as np
from skimage import io

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data/raw/reactca/fig4.jpg"
OUT = Path(__file__).parent / "recipeI_xrd.csv"
Y0, Y1 = 166.7, 39.0                      # mole fraction 0 and 1 (px)
T_Y400, PX_PER_200K = 166.0, 26.6
X_SCANS = 385 + 16.97 * np.arange(16)     # marker columns (px)
PHASES = ["BaCO3", "TiO2", "BaTiO3", "BaTi2O5", "Ba2TiO4", "BaTi4O9"]


# Phase fractions read by eye at each scan marker from a 5x render of panel b with the calibrated 0.05 grid drawn on
# (main(grid=True) writes it). Automatic colour matching was tried and rejected: labels and overlapping lines corrupt
# scans 7 and 14-16. Each scan sums to 1.00 +/- 0.02.
#          BaCO3  TiO2   BaTiO3 BaTi2O5
READ = [(0.472, 0.520, 0.010, 0.000)] * 9 + [
         (0.472, 0.520, 0.034, 0.000),     # scan 10
         (0.472, 0.520, 0.018, 0.000),     # 11
         (0.470, 0.500, 0.050, 0.000),     # 12
         (0.334, 0.347, 0.079, 0.240),     # 13
         (0.366, 0.358, 0.123, 0.170),     # 14
         (0.327, 0.295, 0.209, 0.170),     # 15
         (0.287, 0.256, 0.245, 0.209)]     # 16


def temperatures(im):
    """Red dashed programme line: median pixel row in 4-px columns, monotone interpolation to the scan columns."""
    sub = im[30:170, 380:650]
    red = (sub[..., 0] > 200) & (sub[..., 1] < 80) & (sub[..., 2] < 90)
    ys, xs = np.nonzero(red); ys = ys + 30; xs = xs + 380
    keep = (xs > 386) & (xs < 642)
    xb, tb = [], []
    for b in range(386, 642, 4):
        yy = ys[keep & (xs >= b) & (xs < b + 4)]
        if len(yy):
            xb.append(b + 2); tb.append(400 + (T_Y400 - np.median(yy)) / PX_PER_200K * 200)
    tb = np.maximum.accumulate(np.array(tb))            # heating programme is monotone
    return np.interp(X_SCANS, xb, tb)


def grid(im, path):
    from PIL import Image, ImageDraw
    x0, x1, y0, y1, S = 375, 655, 30, 175, 5
    crop = Image.fromarray(im[y0:y1, x0:x1].astype(np.uint8)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.NEAREST)
    d = ImageDraw.Draw(crop)
    for f in np.arange(0, 1.001, 0.05):
        y = (Y0 - f * (Y0 - Y1) - y0) * S
        d.line([(0, y), (crop.width, y)], fill=(0, 0, 0) if round(f * 20) % 2 == 0 else (170, 170, 170))
    for i, xc in enumerate(X_SCANS):
        x = (xc - x0) * S; d.line([(x, 0), (x, crop.height)], fill=(255, 140, 0)); d.text((x + 2, 2), str(i + 1), fill=(255, 100, 0))
    crop.save(path)


def main(grid_png=None):
    im = io.imread(IMG)[..., :3].astype(int)
    if grid_png:
        grid(im, grid_png)
    T = temperatures(im)
    rows = [dict(scan=i + 1, T_K=round(float(T[i])), BaCO3=r[0], TiO2=r[1], BaTiO3=r[2], BaTi2O5=r[3], Ba2TiO4=0.0, BaTi4O9=0.0)
            for i, r in enumerate(READ)]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scan", "T_K"] + PHASES)
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r, "sum", round(sum(r[p] for p in PHASES), 3))


MODEL_ORDER = ["BaCO3", "Ba2TiO4", "BaTiO3", "BaTi2O5", "BaTi4O9", "TiO2"]     # forward.ORDER


def load(path=OUT, order=MODEL_ORDER):
    """Observations as (T_K array, mole fractions in the model's phase order). Any CSV with these columns works;
    a phase missing from the CSV is read as 0, and any other column is ignored."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["T_K"]) for r in rows]), np.array([[float(r.get(p) or 0) for p in order] for r in rows])


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
