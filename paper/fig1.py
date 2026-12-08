"""Figure 1: overview (a) what in-situ XRD measures, (b) the method loop, (c) error vs calibration, (d) remaining error."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, Rectangle, Arc, Circle
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig = plt.figure(figsize=(6.9, 4.5))
PH = {"BaCO3": "#7f7f7f", "TiO2": "#1f77b4", "BaTiO3": "#2ca02c", "BaTi2O5": "#9467bd"}

# ---------- (a) in-situ XRD
a = fig.add_axes([0.0, 0.52, 0.46, 0.46]); a.set_xlim(0, 10); a.set_ylim(0, 10); a.axis("off")
a.text(0.0, 9.6, "(a) What in-situ XRD measures", fontsize=7.5, weight="bold")
a.add_patch(FancyBboxPatch((0.1, 4.55), 1.5, 1.3, boxstyle="round,pad=0.05,rounding_size=0.2", fc="#e8eef7", ec="#444", lw=0.8))
a.text(0.85, 5.2, "X-ray\nsource", ha="center", va="center", fontsize=6.2)
fx, fy, fw, fh = 2.4, 3.7, 1.9, 3.0
a.add_patch(Rectangle((fx, fy), fw, fh, fc="#fbe3d6", ec="#b5532a", lw=0.9))
for k in range(5):
    y = fy + 0.4 + k * 0.55
    a.plot([fx + 0.1, fx + 0.35], [y, y], color="#d0602c", lw=1.4); a.plot([fx + fw - 0.35, fx + fw - 0.1], [y, y], color="#d0602c", lw=1.4)
sx, sy = fx + fw / 2, fy + fh / 2
a.add_patch(Rectangle((sx - 0.3, sy - 0.3), 0.6, 0.6, fc="#bdbdbd", ec="#555", lw=0.7))
a.annotate("", xy=(sx - 0.3, sy), xytext=(1.6, sy), arrowprops=dict(arrowstyle="-|>", color="#e08a00", lw=1.5))
a.text(sx, fy - 0.35, "furnace heats the powder\nfrom 460 to 1,310 K", ha="center", va="top", fontsize=5.9)
R = 2.0
for ang in (15, 30, 45):
    t = np.radians(ang); a.plot([sx, sx + R * np.cos(t)], [sy, sy + R * np.sin(t)], color="#e08a00", lw=0.8)
a.add_patch(Arc((sx, sy), 2 * R, 2 * R, theta1=5, theta2=55, color="#333", lw=3.0))
a.text(sx + 1.95, sy + 2.05, "detector", fontsize=5.9, ha="left")
a.annotate("", xy=(6.25, 6.0), xytext=(sx + R + 0.15, sy + 0.6), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.8))
a.text(8.15, 1.6, "peak areas $\\rightarrow$ phase fractions", fontsize=5.9, ha="center", color="#2a7a2a")
ia = fig.add_axes([0.295, 0.645, 0.155, 0.27])
x = np.linspace(20, 50, 600); g = lambda c, w=0.35: np.exp(-0.5 * ((x - c) / w) ** 2)
pats = [("600 K: no reaction", {"BaCO3": 0.5, "TiO2": 0.5}), ("1,180 K: reacting", {"BaCO3": 0.3, "TiO2": 0.35, "BaTiO3": 0.1, "BaTi2O5": 0.25}),
        ("1,310 K", {"BaCO3": 0.25, "TiO2": 0.25, "BaTiO3": 0.3, "BaTi2O5": 0.2})]
peaks = {"BaCO3": [24, 34], "TiO2": [25.5, 38], "BaTiO3": [31.5, 45], "BaTi2O5": [28.5, 41.5]}
for i, (lab, fr) in enumerate(pats):
    off = 2.2 - i * 1.1
    ia.plot([20, 50], [off, off], color="#999", lw=0.4)
    for p, cs in peaks.items():
        for cc in cs:
            ia.fill_between(x, off, off + fr.get(p, 0) * 1.15 * g(cc), color=PH[p], lw=0)
    ia.text(20.3, off + 1.02, lab, fontsize=5.2, va="top")
ia.set_xlim(20, 50); ia.set_ylim(-0.05, 3.25); ia.set_yticks([]); ia.set_xticks([])
ia.set_xlabel("diffraction angle", fontsize=5.5, labelpad=1)
for sp in ("top", "right", "left"): ia.spines[sp].set_visible(False)
ia.set_title("one pattern per scan (schematic)", fontsize=5.6, pad=2)

# ---------- (b) method loop
b = fig.add_axes([0.48, 0.52, 0.52, 0.46]); b.set_xlim(0, 14); b.set_ylim(0, 7); b.axis("off")
W, H = 3.6, 1.6
X0, X1, X2 = 0.05, 5.2, 10.35; YT, YB = 4.2, 1.2
def box(x, y, txt, fc, ec="#444", ls="-", fs=6.0, tc="black"):
    b.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.05,rounding_size=0.2", fc=fc, ec=ec, lw=0.8, ls=ls))
    b.text(x + W / 2, y + H / 2, txt, ha="center", va="center", fontsize=fs, color=tc)
def arr(p, q, label=None, lx=0.0, ly=0.0):
    b.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#333", lw=1.0, shrinkA=0, shrinkB=0))
    if label: b.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=5.8, ha="center", va="center", color="#555", style="italic")
b.text(0.0, 6.6, "(b) Learning the kinetics, one scan at a time", fontsize=7.5, weight="bold")
box(X0, YT, "MLIP barriers\n(prior)", "#e8eef7")
box(X1, YT, "physics twin\n(kMC)", "#e8eef7")
box(X2, YT, "hybrid forecast\n(twin + GP)\nwith 90% band", "#efe6f6")
box(X2, YB, "run the next\nanneal; measure\nXRD", "#fbefd5")
box(X1, YB, "update barriers;\nfit GP to the\ntwin's errors", "#e3f1e3")
box(X0, YB, "ReactCA baseline:\nhand-set rule,\nno learning", "#fbeaea", ec="#b03030", ls="--", tc="#8a2020")
gp = 0.15
arr((X0 + W + gp, YT + H / 2), (X1 - gp, YT + H / 2))
arr((X1 + W + gp, YT + H / 2), (X2 - gp, YT + H / 2))
arr((X2 + W / 2, YT - gp), (X2 + W / 2, YB + H + gp), "choose", lx=0.8)
arr((X2 - gp, YB + H / 2), (X1 + W + gp, YB + H / 2))
arr((X1 + W / 2, YB + H + gp), (X1 + W / 2, YT - gp), "refit", lx=0.6)
b.text((X1 + X2 + W) / 2, (YT + YB + H) / 2, "one loop\nper scan", ha="center", va="center", fontsize=6.0, color="#2a7a2a", style="italic")

# ---------- (c) error vs calibration
c = fig.add_axes([0.075, 0.08, 0.40, 0.37])
pts = [("ReactCA", 0.134, None, "#b03030"), ("Physics prior", 0.100, 0.92, "#999999"), ("Twin", 0.078, 0.86, "#1f77b4"),
       ("Twin+$\\gamma$", 0.069, 0.90, "#2ca02c"), ("Hybrid+$\\gamma$", 0.067, 0.95, "#7a5aa0"), ("Black-box GP", 0.059, 0.62, "#d62728")]
c.axhspan(0.85, 0.95, color="#e3f1e3", zorder=0); c.axhline(0.90, color="#2a7a2a", lw=0.6, ls=":")
c.text(0.148, 0.965, "well calibrated (target 90%)", fontsize=5.8, color="#2a7a2a", ha="left")
for name, e, cv, col in pts:
    if cv is None:
        c.scatter(e, 0.30, s=26, marker="x", color=col, zorder=3); c.text(e, 0.36, "ReactCA\n(no band)", fontsize=5.8, ha="center", color=col)
    else:
        c.scatter(e, cv, s=22, color=col, zorder=3)
pos = {"Physics prior": (0.1035, 0.80, "left"), "Twin": (0.079, 0.75, "center"), "Twin+$\\gamma$": (0.0655, 0.82, "left"),
       "Hybrid+$\\gamma$": (0.0655, 1.005, "left"), "Black-box GP": (0.059, 0.53, "center")}
for name, e, cv, col in pts[1:]:
    xx, yy, ha = pos[name]; c.text(xx, yy, name, fontsize=5.8, color=col, ha=ha)
c.annotate("", xy=(0.0705, 0.93), xytext=(0.128, 0.42), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.8, connectionstyle="arc3,rad=-0.25"))
c.set_xlim(0.15, 0.05); c.set_ylim(0.2, 1.06); c.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
c.set_xlabel("average forecast error (lower is better) $\\rightarrow$", fontsize=6.3); c.set_ylabel("coverage of 90% band", fontsize=6.3)
c.tick_params(labelsize=5.8); c.set_title("(c) Error and calibration against ReactCA", fontsize=7.5, weight="bold", loc="left", x=-0.12)

# ---------- (d) remaining error
d = fig.add_axes([0.62, 0.08, 0.33, 0.37])
d.bar(["XRD", "ReactCA", "Twin"], [0.0, 0.115, 0.119], color=["#444", "#b03030", "#1f77b4"], width=0.55)
d.text(0, 0.006, "0", ha="center", fontsize=6)
d.set_ylim(0, 0.16); d.set_yticks([0, 0.05, 0.10, 0.15]); d.set_ylabel("Ba$_2$TiO$_4$ at last scan", fontsize=6.3); d.tick_params(labelsize=5.8)
d.set_title("(d) The error that remains", fontsize=7.5, weight="bold", loc="left", x=-0.2)
d.text(1.0, 0.142, "predicted by both models,\nnever seen by XRD", ha="center", fontsize=5.8, style="italic")
fig.savefig("fig1_overview.pdf"); fig.savefig("fig1_overview.png", dpi=170)
