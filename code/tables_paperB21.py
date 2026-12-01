"""Paper B tables and figure for protocol 21."""
import json, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
S = json.loads((HERE / "results/supp21_summary.json").read_text())
MN = [("Ours", "Signature factor, matched contrast (proposed)"), ("Twin-residual BF (isotropic, contrast)", "Twin-residual BF, isotropic, contrast"),
      ("Twin-residual BF (isotropic)", "Twin-residual BF, isotropic"), ("Black-box residual BF (GBM)", "Black-box residual BF (GBM)"), ("Raw-quality BF", "Raw-quality BF")]
r1 = [r"%s & %.1f & %.1f \\" % (n, S["test_top1_all"][m], S["test_top3_all"][m]) for m, n in MN]
cal = []
for m, n in (("Ours", "Signature factor"), ("Twin-residual BF (isotropic)", "Twin BF, isotropic"), ("Raw-quality BF", "Raw-quality BF")):
    o = S[m]; a, b = o["a0.1"], o["a0.05"]
    eb = "%.1f" % o["ece_before"] if "ece_before" in o else "--"
    cf = ("%.0f / %.0f" % (o["share_conf90_before"], o["acc_conf90_before"])) if "share_conf90_before" in o else "--"
    ca = ("%.0f / %.0f" % (o["share_conf90_after"], o["acc_conf90_after"])) if "share_conf90_after" in o else "--"
    cal.append(r"%s & %s & %.1f & %s & %s & %.1f & %.1f & %.1f & %.1f & %.1f \\" % (
        n, eb, o["ece_after"], cf, ca, a["coverage"], a["mean_size"], b["coverage"], b["mean_size"], a["n_cand"]))
mc = S["mcnemar_ours_raw"]
(OUT / "tab_cal.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Complaint-triggered tracing with calibrated candidate sets (investigation opened 300--900 parts after the unknown onset; onset-free checkpoint rule; temperature and conformal threshold fitted on 100 calibration faults of the released line, evaluated on 280 test faults: 100 on the released line and 180 on three new lines). (a) Accuracy of all methods (proposed versus raw-quality factor: %d faults ranked first only by the proposed factor, %d only by the raw factor, McNemar $p<10^{-28}$). (b) Expected calibration error (ECE, \%%) of the top-candidate probability before (Bayes-factor posterior) and after temperature scaling; share of queries with a top probability above 0.9 and their accuracy (\%%); empirical coverage of the conformal candidate sets (\%%; Wilson 95\%% intervals for the proposed factor: 79.2--87.8 and 90.5--96.2) and mean set size; mean number of candidates with evidence (Cand.; \cref{sec:setup-cal}).}\label{tab:cal}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrr@{}}
\toprule
\multicolumn{3}{@{}l}{\emph{(a) Accuracy on the 280 test faults}} \\
Method & Top-1 & Top-3 \\
\midrule
%s
\bottomrule
\end{tabular}

\medskip
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lrrccrrrrr@{}}
\toprule
\multicolumn{10}{@{}l}{\emph{(b) Calibration and conformal candidate sets}} \\
 & \multicolumn{2}{c}{ECE} & \multicolumn{2}{c}{$\hat p>0.9$: share/acc.} & \multicolumn{2}{c}{90\%% set} & \multicolumn{2}{c}{95\%% set} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Method & before & after & before & after & cover. & size & cover. & size & Cand. \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (mc[0], mc[1], "\n".join(r1), "\n".join(cal)))
D = S["D"]; rows = []
for m in ("m1", "m1.5", "m2"):
    o = D[m]; f = lambda k: "%.0f [%.0f, %.0f]" % (o[k][0], *o[k][1])
    rows.append(r"$\times$%s & %s & %s & %s & %s & %s & %.0f / %.0f / %.0f / %.0f & %.2f \\" % (m[1:], f("W500"), f("W1000"), f("W2000"), f("Wend"),
                "%.0f" % o["median_delay"], *[o["by_type_end"][t] for t in ("lot", "tool", "lathe", "lub")], o["false_alarms_before"]))
(OUT / "tab_power.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Detection power of the onset-free scan (released line; alarm threshold of the onset-free tracing study, \cref{sec:setup-alarm}; injected change multiplied by the factor in the first column, 100 faults per factor). Detection rate (\%%, Wilson 95\%% interval) within a given number of parts after the onset and by the end of the stream, median delay of the detected faults (parts), detection rate by fault type (lot / tool / runout / lubricant, \%%) and mean number of false alarms before the onset per stream.}\label{tab:power}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lllllrlr@{}}
\toprule
Magnitude & 500 parts & 1000 parts & 2000 parts & End of stream & Delay & By type (end) & False alarms \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
S12 = json.loads((HERE / "results/supp23_amb12_summary.json").read_text())
N = S12["N"]; CN = {"R2": r"rework 2\%", "R5": r"rework 5\%", "X2": r"conflicting records 2\%", "X5": r"conflicting records 5\%", "RX": r"rework, conflicts and interleaving, 5\% each"}
rows = []
for grp, lab in (("spin|lines", "Spinning lines (4 lines $\\times$ 3 seeds)"), ("tab|tabW", "Tablet record, usage windows (5 seeds)"), ("tab|tabG", "Tablet record, goods-issue records (5 seeds)")):
    rows.append(r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % lab)
    for c in ("R2", "R5", "X2", "X5", "RX"):
        k = "%s|%s" % (grp, c)
        if k not in N: continue
        v = N[k]
        rows.append(r"%s & %.1f & %.1f & %.1f & %.2f & %.2f & %.2f \\" % (CN[c], v["fs"]["f1"], v["mono"]["f1"], v["ret"]["f1"], 100 * v["fs"]["part_acc"], 100 * v["mono"]["part_acc"], 100 * v["ret"]["part_acc"]))
A = S12["A"]
note = "Lot-fault tracing (known onset, 25 faults) on the released line under rework, conflicts and interleaving: top-1 accuracy of the signature (isotropic) factor %.0f\\%% (%.0f\\%%) with the true genealogy, %.0f\\%% (%.0f\\%%) with the decoder's part-level links (%.1f\\%% of parts correct on the released line) and %.0f\\%% (%.0f\\%%) with Fellegi--Sunter links (%.1f\\%%)." % (
    A["true"]["top1"]["Signature factor"], A["true"]["top1"]["Twin-residual BF (isotropic)"], A["ret"]["top1"]["Signature factor"], A["ret"]["top1"]["Twin-residual BF (isotropic)"], 100 * A["ret"]["part_accuracy"],
    A["fs"]["top1"]["Signature factor"], A["fs"]["top1"]["Twin-residual BF (isotropic)"], 100 * A["fs"]["part_accuracy"])
(OUT / "tab_amb.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Identity resolution with undocumented rework, conflicting consumption histories and interleaving (on top of 20\%% key corruption). Record-level F1 and part-level accuracy (\%%; a part's lot is the most frequent assignment over its records) for Fellegi--Sunter matching (F--S), the monotone decoder and the decoder with lot returns ($\psi_r=\psi$). %s}\label{tab:amb}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Record-level F1} & \multicolumn{3}{c}{Part-level accuracy} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Records & F--S & Monotone & With returns & F--S & Monotone & With returns \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (note, "\n".join(rows)))
# figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures import STYLE, C, label_panels
plt.rcParams.update(STYLE)
fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.35), gridspec_kw=dict(wspace=0.45))
o = S["Ours"]
for key, lab, col, mk in (("rel_before", "Bayes-factor posterior", C[1], "s"), ("rel_after", "temperature-scaled", C[0], "o")):
    t = o[key]; x = [r[2] for r in t]; y = [r[3] for r in t]; n = np.array([r[1] for r in t])
    ax[0].plot(x, y, lw=1.0, color=col, label=lab); ax[0].scatter(x, y, s=4 + 60 * n / n.max(), marker=mk, color=col, zorder=3)
ax[0].plot([0, 1], [0, 1], color="#999", lw=0.7, ls="--"); ax[0].set_xlabel("predicted probability of top candidate"); ax[0].set_ylabel("observed accuracy")
ax[0].set_title("calibration (280 test faults)"); ax[0].text(0.98, 0.03, "marker area $\\propto$ number of queries", fontsize=5.4, ha="right", transform=ax[0].transAxes); ax[0].legend(fontsize=5.8, loc="upper left"); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
ms = (1.0, 1.5, 2.0)
for W, col in (("W500", C[5]), ("W1000", C[0]), ("W2000", C[2]), ("Wend", "#555555")):
    ax[1].plot(ms, [S["D"]["m%g" % m][W][0] for m in ms], marker="o", ms=3, lw=1.1, color=col, label={"W500": "500 parts", "W1000": "1000 parts", "W2000": "2000 parts", "Wend": "end of stream"}[W])
ax[1].set_xticks(ms); ax[1].set_xticklabels(["×1", "×1.5", "×2"]); ax[1].set_xlabel("fault magnitude"); ax[1].set_ylabel("detected (%)"); ax[1].set_ylim(0, 100)
ax[1].set_title("onset-free detection power"); ax[1].legend(fontsize=5.6, loc="upper left", title="within", title_fontsize=5.6)
conds = ("R5", "X5", "RX"); w = 0.26
for j, (meth, lab, col) in enumerate((("fs", "Fellegi–Sunter", C[1]), ("mono", "monotone decoder", "#9ecae1"), ("ret", "decoder with returns", C[0]))):
    ax[2].bar(np.arange(3) + (j - 1) * w, [100 * N["spin|lines|" + c][meth]["part_acc"] for c in conds], w * 0.9, color=col, label=lab)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["rework 5%", "conflicts 5%", "all, 5% each"], fontsize=6); ax[2].set_ylim(90, 100.5)
ax[2].set_ylabel("parts with correct lot (%)"); ax[2].set_title("ambiguous records (spinning)"); ax[2].legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False); ax[2].grid(axis="x", visible=False)
label_panels(fig, ax)
fig.savefig(OUT / "figs" / "fig14_reliable.pdf", bbox_inches="tight"); fig.savefig("/tmp/fig14.png", dpi=170, bbox_inches="tight")
print("ok")
