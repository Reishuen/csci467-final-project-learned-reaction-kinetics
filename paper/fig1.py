import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig = plt.figure(figsize=(6.9, 2.45))
# ---------- (a) method loop
a = fig.add_axes([0.0, 0.0, 0.44, 1.0]); a.set_xlim(0, 10); a.set_ylim(0, 7); a.axis("off")
W, H = 2.7, 1.5
X0, X1, X2 = 0.15, 3.65, 7.15; YT, YB = 4.5, 1.6
def box(x, y, txt, fc, ec="#444", ls="-", fs=6.6, tc="black"):
    a.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.05,rounding_size=0.18", fc=fc, ec=ec, lw=0.8, ls=ls))
    a.text(x + W / 2, y + H / 2, txt, ha="center", va="center", fontsize=fs, color=tc)
def arr(p, q, label=None, lx=0, ly=0, c="#333"):
    a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=c, lw=1.0, shrinkA=0, shrinkB=0))
    if label: a.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=5.9, ha="center", va="center", color="#555", style="italic")
a.text(0.1, 6.65, "(a) Learning the kinetics, one scan at a time", fontsize=7.5, weight="bold")
box(X0, YT, "MLIP barriers\n(prior)", "#e8eef7")
box(X1, YT, "physics twin\n(kMC simulator)", "#e8eef7")
box(X2, YT, "hybrid forecast\n(twin + GP)\nwith 90% band", "#efe6f6", fs=6.2)
box(X2, YB, "run the next\nanneal and\nmeasure XRD", "#fbefd5", fs=6.2)
box(X1, YB, "update barriers;\nfit GP to the\ntwin's errors", "#e3f1e3", fs=6.2)
box(X0, YB, "ReactCA baseline:\nhand-set rule,\nno learning", "#fbeaea", ec="#b03030", ls="--", tc="#8a2020", fs=6.2)
g = 0.12
arr((X0 + W + g, YT + H / 2), (X1 - g, YT + H / 2))
arr((X1 + W + g, YT + H / 2), (X2 - g, YT + H / 2))
arr((X2 + W / 2, YT - g), (X2 + W / 2, YB + H + g), "choose", lx=0.62)
arr((X2 - g, YB + H / 2), (X1 + W + g, YB + H / 2))
arr((X1 + W / 2, YB + H + g), (X1 + W / 2, YT - g), "refit", lx=0.5)
a.text((X1 + X2 + W) / 2, (YT + YB + H) / 2, "one loop\nper scan", ha="center", va="center", fontsize=6.2, color="#2a7a2a", style="italic")
# ---------- (b) error vs calibration
b = fig.add_axes([0.505, 0.17, 0.25, 0.68])
pts = [("ReactCA", 0.134, None, "#b03030"), ("Physics prior", 0.100, 0.92, "#999999"), ("Twin", 0.078, 0.86, "#1f77b4"),
       ("Twin+$\\gamma$", 0.069, 0.90, "#2ca02c"), ("Hybrid+$\\gamma$", 0.067, 0.95, "#7a5aa0"), ("Black-box GP", 0.059, 0.62, "#d62728")]
b.axhspan(0.85, 0.95, color="#e3f1e3", zorder=0); b.text(0.148, 0.965, "well calibrated", fontsize=5.6, color="#2a7a2a", ha="left")
for name, e, c, col in pts:
    if c is None:
        b.scatter(e, 0.30, s=26, marker="x", color=col, zorder=3); b.text(e, 0.36, "ReactCA\n(no band)", fontsize=5.8, ha="center", color=col)
    else:
        b.scatter(e, c, s=22, color=col, zorder=3)
pos = {"Physics prior": (0.1035, 0.80, "left"), "Twin": (0.079, 0.74, "center"), "Twin+$\\gamma$": (0.0655, 0.82, "left"), "Hybrid+$\\gamma$": (0.0655, 1.00, "left"), "Black-box GP": (0.059, 0.53, "center")}
for name, e, c, col in pts[1:]:
    x, y, ha = pos[name]; b.text(x, y, name, fontsize=5.8, color=col, ha=ha)
b.annotate("", xy=(0.0705, 0.93), xytext=(0.128, 0.42), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.8, connectionstyle="arc3,rad=-0.25"))
b.set_xlim(0.15, 0.05); b.set_ylim(0.2, 1.05)
b.set_xlabel("forecast error (lower is better) $\\rightarrow$", fontsize=6.3); b.set_ylabel("90% band coverage", fontsize=6.3)
b.tick_params(labelsize=5.8); b.set_title("(b) Error and calibration vs ReactCA", fontsize=7.5, weight="bold", loc="left", x=-0.28)
# ---------- (c) what is still wrong
c = fig.add_axes([0.845, 0.17, 0.145, 0.68])
labs = ["XRD", "ReactCA", "Twin"]; vals = [0.0, 0.115, 0.119]
c.bar(labs, vals, color=["#444", "#b03030", "#1f77b4"], width=0.6)
c.text(0, 0.006, "0", ha="center", fontsize=6)
c.set_ylim(0, 0.16); c.set_yticks([0, 0.05, 0.10, 0.15]); c.set_ylabel("Ba$_2$TiO$_4$ at last scan", fontsize=6.3); c.tick_params(labelsize=5.8)
c.set_title("(c) Shared misfit", fontsize=7.5, weight="bold", loc="left", x=-0.45)
c.text(1.0, 0.142, "a selection problem,\nnot a rate problem", ha="center", fontsize=5.8, style="italic")
fig.savefig("fig1_overview.pdf"); fig.savefig("fig1_overview.png", dpi=170)
