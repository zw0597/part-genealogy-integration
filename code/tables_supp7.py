"""Summary and tables for the tracing part of SUPPLEMENT_PROTOCOL_7.md (paper B).
Run from code/; tables to $TAB_OUT (default ../../../paperB)."""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
TYPES = ("lot", "tool", "lathe", "lub")
METH = ("Raw-quality BF", "Black-box residual BF (GBM)", "Twin-residual BF (isotropic)", "Ours", "Ours, misspec30",
        "Ours, misspecified signatures")


def metrics(r):
    r = np.asarray(r, float)
    return dict(top1=float(100 * np.mean(r == 1)), top3=float(100 * np.mean(r <= 3)), mrr=float(np.mean(1 / r)), n=len(r))


def load(pattern):
    ranks = {}
    for t in TYPES:
        d = json.loads((HERE / (pattern % t)).read_text())
        for m, v in d["ranks"].items():
            ranks.setdefault(m, {})[t] = v
    return ranks


conds = {"Original scenarios": load("results/supp7/T7_strongpert_seed5_%s.json"),
         "Misspecified plant (unmodelled interaction, drift and nonlinear wear)": load("results/supp4/T_%s.json"),
         "100 new scenarios": load("results/supp7/T7_hf_seed7_%s.json"),
         "Random-direction faults (on the new scenarios)": load("results/supp7/T7_randomdir_seed7_%s.json")}
summary = {}
for c, R in conds.items():
    summary[c] = {m: dict(all=metrics(sum((R[m][t] for t in TYPES), [])), **{t: metrics(R[m][t]) for t in TYPES})
                  for m in R}
# the seed-5 replay with the 60-degree perturbation also reproduces the protocol-2 ranks of the other methods
h = load("results/supp2/H_%s.json")
summary["Original scenarios"]["Ours, misspec30"] = dict(
    all=metrics(sum((h["Ours, misspecified signatures"][t] for t in TYPES), [])),
    **{t: metrics(h["Ours, misspecified signatures"][t]) for t in TYPES})
summary["check: seed-5 ranks reproduced"] = all(h[m][t] == conds["Original scenarios"][m][t]
                                                  for m in ("Raw-quality BF", "Ours", "Black-box residual BF (GBM)") for t in TYPES)
(HERE / "results/cie_supplement7_tracing_summary.json").write_text(json.dumps(summary, indent=1))

lab = {"Raw-quality BF": "Raw-quality BF", "Black-box residual BF (GBM)": "Black-box residual BF (GBM)",
       "Twin-residual BF (isotropic)": "Twin-residual BF, isotropic",
       "Ours": r"\textbf{Signature factor (proposed)}", "Ours, misspec30": r"Signature factor, misspecified signatures (log-s.d.\ 0.3, $\le 30^\circ$)",
       "Ours, misspecified signatures": "Signature factor, misspecified signatures"}
rows = []
for c, R in conds.items():
    rows.append(r"\multicolumn{8}{@{}l}{\emph{%s}} \\" % c)
    for m in METH:
        if m not in summary[c]:
            continue
        s = summary[c][m]; name = lab[m]
        if m == "Ours, misspecified signatures":
            name += r" (log-s.d.\ 0.5, $\le 60^\circ$)" if c.startswith("Original") else r" (log-s.d.\ 0.3, $\le 30^\circ$)"
        rows.append(r"%s & %s & %.0f & %.0f & %.2f \\" % (
            name, " & ".join("%.0f" % s[t]["top1"] for t in TYPES), s["all"]["top1"], s["all"]["top3"], s["all"]["mrr"]))
    rows.append(r"\addlinespace")
(OUT / "tab_tracestress.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Robustness of tracing (known onset; 25 scenarios per fault type and condition). Top-1 accuracy (\%%) by fault type and overall top-1, top-3 accuracy (\%%) and mean reciprocal rank over the 100 scenarios of each condition. Original scenarios: the streams of \cref{tab:exp5}, with signatures perturbed by element-wise scaling $\exp(N(0,0.5^2))$ and rotations of up to $60^\circ$ for the misspecified row. Misspecified plant: interaction, drift and nonlinear wear terms that the twin does not contain. Random-direction faults: same affected parts, onsets and standardised magnitudes as the HF-generated new scenarios, but in a random direction of the characteristic space.}\label{tab:tracestress}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{Top-1 by fault type} & \multicolumn{3}{c}{Overall} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Method & Lot & Tool & Runout & Lubricant & Top-1 & Top-3 & MRR \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]))

S = json.loads((HERE / "ddacs/exp8_summary.json").read_text())["trace"]
rows = []
for m, l in (("raw", "Raw-quality BF"), ("iso", "Twin-residual BF, isotropic"), ("ours", r"\textbf{Signature factor (proposed)}")):
    a = [S[m][t] for t in ("lub", "coil")]
    rows.append(r"%s & %.0f & %.0f & %.2f & %.0f & %.0f & %.2f & %.0f & %.2f \\" % (
        l, 100 * a[0][0], 100 * a[0][1], a[0][2], 100 * a[1][0], 100 * a[1][1], a[1][2],
        50 * (a[0][0] + a[1][0]), (a[0][2] + a[1][2]) / 2))
(OUT / "tab_ddacs_trace.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Tracing on the deep-drawing line with the third-party FE model (DDACS; 25 scenarios per fault type, %d lubricant-lot and %d coil candidates). Top-1 and top-3 accuracy in \%%; MRR: mean reciprocal rank.}\label{tab:ddacstrace}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Lubricant lot, $\mu=0.14$} & \multicolumn{3}{c}{Coil label error} & \multicolumn{2}{c}{Both} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}
Method & Top-1 & Top-3 & MRR & Top-1 & Top-3 & MRR & Top-1 & MRR \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (S["cands"]["lub"], S["cands"]["coil"], "\n".join(rows)))
print(json.dumps({c: {m: round(v["all"]["top1"], 1) for m, v in s.items()} if isinstance(s, dict) else s for c, s in summary.items()}, indent=0))
