"""Fig. 10: deep drawing with the third-party FE twin (DDACS, RDDAC parameter grid).

Inputs: exp8_summary.json and fig_small.npz (written by make_fig_small.py from the DDACS .h5 files).
"""
import numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
HERE = os.path.dirname(os.path.abspath(__file__))
_LATEX = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "latex", "figs"))
OUT = os.environ.get("FIG_OUT", _LATEX if os.path.isdir(_LATEX) else os.path.join(HERE, "figs"))
os.makedirs(OUT, exist_ok=True)

# common style of the data figures (Arial/Helvetica to match the TikZ schematics, Okabe-Ito colours)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                     "mathtext.bf": "sans:bold", "mathtext.sf": "sans", "mathtext.fallback": "stixsans",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
                     "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
                     "lines.linewidth": 1.3, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
                     "legend.frameon": False, "legend.borderaxespad": 0.3, "legend.handletextpad": 0.5,
                     "legend.columnspacing": 1.2, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})


def label_panels(fig, axes, labels, pad=5.0, align=False):
    """Bold panel labels, left-aligned with the y-axis label of each panel and placed just above the axes
    (or level with the axes title); computed after layout so they never run into neighbouring panels.
    align=True puts all labels of the call on one common baseline (one row of panels)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); pos = []
    for ax in axes:
        bb = ax.yaxis.get_tightbbox(r)
        ext = ax.get_window_extent(r)
        x0 = min(bb.x0, ext.x0) if bb is not None else ext.x0 - 4 * fig.dpi / 72
        y0 = ext.y1 + pad * fig.dpi / 72
        if ax.get_title():
            y0 = ax.title.get_window_extent(r).y0
        pos.append([x0, y0])
    if align:
        for p in pos: p[1] = max(q[1] for q in pos)
    for (x0, y0), s in zip(pos, labels):
        fig.text(*inv.transform((x0, y0)), s, fontsize=9, fontweight="bold", ha="left", va="bottom")


BOX = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)   # backing of in-bar numbers


C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#555555", "#999999"]
z = np.load(os.path.join(HERE, "fig_small.npz")); S = json.load(open(os.path.join(HERE, "exp8_summary.json")))
P, Q = z["P"], z["Q"]
USL = 0.13


fig = plt.figure(figsize=(7.3, 4.9))
gs0 = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.62)
gs = gs0[0].subgridspec(1, 5, width_ratios=[1.0, 1.0, 0.055, 0.34, 1.12], wspace=0.36)
NOTRACE = bool(os.environ.get("FIG10_NOTRACE"))   # release-only variant without the tracing panel (paper A)
gsb = gs0[1].subgridspec(1, 1) if NOTRACE else gs0[1].subgridspec(1, 2, width_ratios=[2.25, 1.0], wspace=0.40)
PAN = []
# (a) thinning fields of the two geometries (quarter models, initial blank coordinates)
cmap = LinearSegmentedColormap.from_list("t", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#d94801", "#7f2704"])
for k, (nm, ttl) in enumerate((("cc", "concave"), ("cv", "convex"))):
    ax = fig.add_subplot(gs[0, k])
    xy, r = z[nm + "_xyz"][:, :2], 1 - z[nm + "_r"]
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=100 * r, s=1.15, marker="s", lw=0, cmap=cmap, vmin=-8, vmax=13, rasterized=True)
    i = np.argmax(r); ax.plot(xy[i, 0], xy[i, 1], marker="o", ms=5, mfc="none", mec="k", mew=0.8)
    ax.annotate("max %.1f%%" % (100 * r[i]), xy[i], xytext=(58, 88), fontsize=6.3, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="k", shrinkA=0, shrinkB=0),
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_aspect("equal"); ax.grid(False); ax.set_xlim(-2, 104); ax.set_ylim(-2, 104)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)" if k == 0 else "")
    ax.set_title("%s cup (quarter)" % ttl, fontsize=7.2, pad=3); ax.set_anchor("S")
    PAN.append(ax)
cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 2]))
cb.set_label("thinning after OP10 (%)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
# (c) twin response: max thinning vs friction for the six set-ups at t0 = 0.98 mm
ax = fig.add_subplot(gs[0, 4])
mus = np.unique(P[:, 3]); mk = ["o", "s", "^"]
for g in (0, 1):
    for j, b in enumerate((1e5, 3e5, 5e5)):
        m = (P[:, 0] == g) & (P[:, 1] == b) & np.isclose(P[:, 2], 0.98)
        o = np.argsort(P[m, 3])
        ax.plot(P[m, 3][o], 100 * Q[m, 0][o], marker=mk[j], ms=2.6, lw=0.9, color=C[g], ls="-" if g == 0 else "--",
                mfc="white" if g else C[g], mew=0.7)
ax.axhline(100 * USL, color="#999999", ls="--", lw=0.8); ax.text(0.052, 100 * USL - 1.25, "USL", fontsize=6.3, color="#666666")
ax.axvspan(0.08, 0.12, color="#fdd49e", alpha=0.35, lw=0)
ax.text(0.10, 4.4, "lot-to-lot range", fontsize=5.8, ha="center", va="bottom", color="#8c4a00")
ax.set_xlabel("friction coefficient $\\mu$"); ax.set_ylabel("max. thinning (%)"); ax.set_ylim(4, 23)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=C[0], lw=0.9, label="concave"), Line2D([], [], color=C[1], ls="--", lw=0.9, label="convex")] + \
    [Line2D([], [], color="#555555", marker=mk[j], ls="none", ms=3, label="%d kN" % b) for j, b in enumerate((100, 300, 500))]
ax.legend(handles=h, fontsize=5.8, loc="upper left", ncol=1, handlelength=1.4, borderaxespad=0.2, labelspacing=0.35)
PAN.append(ax)
# (d) policies
ax = fig.add_subplot(gsb[0])
names = ["Static RO gate", "RO + ACI", "RO + ACI + residual filter", "RO + ACI + contextual filter (no physics)",
         "RO + ACI + physics-informed filter", "Random escalation", "Hold-only VoI", "Full framework (VoI-R)",
         "Hold-only VoI b=0.5", "VoI-R b=0.5", "Escalate all ambiguous"]
lab = ["static RO", "RO + ACI", "+ residual filter", "+ context filter", "+ physics filter", "random", "VoI (hold)",
       "VoI-R", "VoI, b = 0.5", "VoI-R, b = 0.5", "all (no cap)"]
cost = [np.mean(S["cost_esc"][n]["cost"]) for n in names]; sd = [np.std(S["cost_esc"][n]["cost"]) for n in names]
esc = [np.mean(S["cost_esc"][n]["esc"]) for n in names]; hold = [S["means"][n][1] for n in names]
cols = ["#bbbbbb", "#9ecae1", "#6baed6", "#4292c6", "#08519c", C[4], C[3], C[0], C[3], C[0], "#888888"]
x = np.arange(len(names))
bars = ax.bar(x, cost, yerr=sd, color=cols, width=0.66, error_kw=dict(lw=0.6, capsize=1.5))
for xi in (8, 9):   # b = 0.5 variants: hatched in the colour of the series
    bars[xi].set_facecolor("white"); bars[xi].set_edgecolor(cols[xi]); bars[xi].set_linewidth(0.8)
    bars[xi].set_hatch("//////"); bars[xi].set_hatchcolor(cols[xi])
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6, rotation=32, ha="right", rotation_mode="anchor"); ax.set_ylabel("expected cost per part")
ax.grid(axis="x", visible=False); ax.set_ylim(0, 2.0); ax.set_yticks(np.arange(0, 1.76, 0.25))
for xi, e_ in zip(x, esc):
    if e_ > 0: ax.text(xi, 0.03, "%.0f%%" % e_, ha="center", va="bottom", fontsize=5.4, color="#111111", bbox=BOX)
a2 = ax.twinx(); a2.plot(x, hold, color="#333333", marker="D", ms=3.2, mec="white", mew=0.5, lw=0.8, label="hold rate")
a2.set_ylabel("hold rate (%)", fontsize=7); # right-axis range chosen so that the hold-rate curve runs above all error bars (no marker/bar overlap)
a2.set_ylim(-18.5, 79); a2.set_yticks(np.arange(0, 61, 20)); a2.spines["right"].set_bounds(0, 60); a2.grid(False); a2.tick_params(labelsize=6.5)
a2.spines["top"].set_visible(False); a2.legend(fontsize=6.3, loc="upper right", bbox_to_anchor=(1.0, 0.86))
ax.axvline(4.5, color="#cccccc", lw=0.6, ls=":")
ax.text(2.0, 1.92, "calibration and backfeeding", fontsize=6.3, ha="center", va="center", color="#555555")
ax.text(7.5, 1.92, "arbitration (on physics-informed filter)", fontsize=6.3, ha="center", va="center", color="#555555")
PAN.append(ax)
# (e) tracing
ax = None if NOTRACE else fig.add_subplot(gsb[1])
if not NOTRACE:
    meths = [("raw", "raw-quality BF", "#bbbbbb"), ("iso", "twin-residual BF (isotropic)", "#6baed6"), ("ours", "signature factor (ours)", C[0])]
    w = 0.26
    for j, (m, l, c) in enumerate(meths):
        t1 = [100 * S["trace"][m][t][0] for t in ("lub", "coil")]; t3 = [100 * S["trace"][m][t][1] for t in ("lub", "coil")]
        xs = np.arange(2) + (j - 1) * w
        ax.bar(xs, t3, width=w * 0.92, color=c, alpha=0.35, lw=0)
        ax.bar(xs, t1, width=w * 0.92, color=c, label=l)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["lubricant lot\n($\\mu$ = 0.14)", "coil label error\n(0.95 vs 1.00 mm)"], fontsize=6.3)
    ax.set_ylabel("top-1 / top-3 accuracy (%)"); ax.set_ylim(0, 130); ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=5.8, loc="upper left", ncol=1, handlelength=1.0, borderaxespad=0.1, labelspacing=0.3)
    PAN.append(ax)
label_panels(fig, PAN[:3], ["(a)", "(b)", "(c)"], align=True)
label_panels(fig, PAN[3:], ["(d)", "(e)"][:len(PAN) - 3], align=True)
fig.savefig(os.path.join(OUT, "fig10_ddacs.pdf"), bbox_inches="tight", dpi=300)
print("ok")
