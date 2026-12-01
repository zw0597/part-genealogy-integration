"""Paper B figure for protocols 19-20: fig13_real (measured genealogy records). Run from code/:
    FIG_OUT=../../../paperB/figs python figures_paperB19.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figures import STYLE, C, label_panels
plt.rcParams.update(STYLE)
OUT = os.environ.get("FIG_OUT", "../../../paperB/figs"); GREY = "#9a9a9a"
S19 = json.load(open("results/supp19_summary.json")); S20 = json.load(open("results/supp23_psi_summary.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.4), gridspec_kw=dict(wspace=0.45, width_ratios=[1.25, 1.0, 1.15]))
# (a) tablet record linkage
cells = ("W_orig_0.1", "W_orig_0.3", "W_unseen_0.3", "G_orig_0.1", "G_orig_0.3", "G_unseen_0.3")
lab = ("W,10%", "W,30%", "W,30%\nunseen", "G,10%", "G,30%", "G,30%\nunseen")
M = (("fs", "Fellegi–Sunter", C[1]), ("mono", "monotone decoder", "#9ecae1"), ("ret12", "decoder with returns", C[0]))
w = 0.26
for j, (m, l, col) in enumerate(M):
    ax[0].bar(np.arange(6) + (j - 1) * w, [S20["cells"]["tab|" + c][m] for c in cells], w * 0.9, color=col, label=l)
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(lab, fontsize=5.6); ax[0].set_ylim(80, 101); ax[0].set_ylabel("F1 (%)")
ax[0].set_title("tablet record: real lot sequences"); ax[0].grid(axis="x", visible=False)
# (b) spinning lines interleaving
qs = (("interleave_q0.02", 2), ("interleave_q0.05", 5), ("interleave_q0.1", 10))
for m, l, col in M:
    v = [np.mean([S20["cells"]["%s|%s" % (s, q)][m] for s in ("base", "s71", "s72", "s73")]) for q, _ in qs]
    ax[1].plot([x for _, x in qs], v, marker="o", ms=3, lw=1.2, color=col, label=l)
ax[1].set_xlabel("interleaved parts (%)"); ax[1].set_ylabel("F1 (%)"); ax[1].set_title("spinning lines: interleaving"); ax[1].set_ylim(90, 100.5)
# (c) tracing on measured records, delta = 2
T = (("twin_contrast", "twin contrast", C[0]), ("twin_bf", "twin Bayes factor", C[5]), ("raw_bf", "raw-quality BF", GREY),
     ("lasso", "covariate-adjusted Lasso", C[2]), ("defect_rate", "defect-rate join", C[4]))
w = 0.16
for j, (m, l, col) in enumerate(T):
    v = [S19["trace"]["%s_d2" % r][m]["top1"] for r in ("tab", "cmp")]
    ax[2].bar(np.arange(2) + (j - 2) * w, v, w * 0.9, color=col, label=l)
ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["tablet batches", "CMP wafers"]); ax[2].set_ylabel("top-1 accuracy (%)")
ax[2].set_title(r"tracing injected faults ($\Delta=2$)"); ax[2].set_ylim(0, 75); ax[2].grid(axis="x", visible=False)
ax[2].legend(fontsize=5.4, loc="upper right", handlelength=0.9, borderaxespad=0.2)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.36, -0.06), fontsize=6.3, handlelength=1.0)
label_panels(fig, ax)
fig.savefig(os.path.join(OUT, "fig13_real.pdf"), bbox_inches="tight"); fig.savefig("/tmp/fig13_real.png", dpi=170, bbox_inches="tight"); plt.close(fig)
print("ok")
