"""LaTeX tables from results/cie_supplement_summary.json and results/exp6.json. Run from code/.

Writes tab_paired.tex, tab_exp3.tex, tab_exp6.tex and (once Parts B and C exist) tab_sens.tex
to $TAB_OUT (default ../../../latex if present, else ./tables)."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
_LATEX = HERE.parents[2] / "latex"
OUT = Path(os.environ.get("TAB_OUT", _LATEX if _LATEX.is_dir() else HERE / "tables"))
OUT.mkdir(parents=True, exist_ok=True)
S = json.loads((HERE / "results/cie_supplement_summary.json").read_text())


def ci(p, nd=3):
    f = "%%+.%df [%%+.%df, %%+.%df]" % (nd, nd, nd)
    return (f % (p["delta"], p["ci"][0], p["ci"][1])).replace("+", "$+$").replace("-", "$-$")


def write(name, tex):
    (OUT / name).write_text(tex)
    print("wrote", OUT / name)


# ------------------------------------------------------------------ Table: paired event replays (Part A)
A = S["A"]; a = A["arms"]; p = A["paired_all"]
rows = [("RO only, audit refresh", "cold_ro"), ("Random, matched calls", "cold_random"),
        ("Learned, matched calls", "cold_learned"), ("VoI-R, audit refresh", "cold_audit_refresh"),
        ("VoI-R, full refresh", "cold_voi")]
body = []
for lab, k in rows:
    body.append(r"%s & %.2f & %.2f & %s & %.3f & %s & %s \\" % (
        lab, a[k]["calls"], a[k]["hold"], ("%.1f" % a[k]["dec_yield"]) if a[k]["calls"] > 0 else "--", a[k]["cost"],
        ("%d/%d" % (p[k]["lower"], p[k]["n"])) if k in p else "--", ci(p[k]) if k in p else "--"))
body.append(r"\addlinespace")
body.append(r"\multicolumn{7}{@{}l}{\emph{Mature RO, 200 HF training runs}} \\")
body.append(r"RO only & 0.00 & %.2f & -- & %.4f & %d/%d & %s \\" % (
    a["mature_ro"]["hold"], a["mature_ro"]["cost"], p["mature_ro"]["lower"], p["mature_ro"]["n"], ci(p["mature_ro"], 4)))
body.append(r"VoI-R & %.2f & %.2f & %.1f & %.4f & -- & -- \\" % (
    a["mature_voi"]["calls"], a["mature_voi"]["hold"], a["mature_voi"]["dec_yield"], a["mature_voi"]["cost"]))
write("tab_paired_p1.tex", r"""\begin{table}[!htbp]
\centering
\caption{First supplementary protocol, configuration with the unguarded RO refresh: event-based spinning replays, %d seeds (11--30). Calls: mean discretionary calls per seed; DY: decisive yield of the escalations; cost per evaluated part including audit and discretionary calls. Wins: seeds on which VoI-R (full refresh) cost less than the comparator. Paired differences are VoI-R minus the comparator with 95\%% paired $t$ intervals.}\label{tab:paired_p1}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrcl@{}}
\toprule
Policy & Calls & Hold (\%%) & DY (\%%) & Cost & Wins & Paired difference \\
\midrule
\multicolumn{7}{@{}l}{\emph{Cold start, 40 HF training runs}} \\
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (A["n"], "\n".join(body)))

# ------------------------------------------------------------------ Table: backfeeding variants (Part D)
D = S["D"]
v3 = ["Static twin", "Static + ACI", "Global KF", "Contextual KF", "Decomposed contextual KF", "Full backfeeding (ours)", "SAFE"]
lab3 = {"Full backfeeding (ours)": "Full backfeeding, unguarded refresh", "SAFE": "Full backfeeding, safeguarded refresh$^{a}$"}
body = []
for v in v3:
    r = D["Decomposed contextual KF" if v == "SAFE" else v]
    body.append(r"%s & %.4f / %.5f / %.3f & %.4f / %.5f / %.3f & %.2f & %.2f & %.1f & %.2f & %.3f $\pm$ %.3f \\" % (
        lab3.get(v, v), *r["mae_ro"], *r["ro_hf_mae"], r["miscov"], r["FA"], r["escape_ppm"], r["hold"], r["cost"], r["cost_sd"]))
write("tab_exp3.tex", r"""\begin{table}[!htbp]
\centering
\caption{Residual-backfeeding variants under tool-wear, lot and lubricant drift in the event-based simulator (200 HF training runs, VoI gate, $b=5\%%$; means over eight seeds). Twin MAE: RO-channel predictive error against the plant; RO--HF MAE: error of the (refreshed) RO model against HF; FA: false accepts per run; $J$: cost per part, mean $\pm$ s.d.\ over seeds. $^{a}$The safeguard rejected all 88 candidate refreshes, so this row coincides with the decomposed contextual filter.}\label{tab:exp3}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lccccccc@{}}
\toprule
Variant & Twin MAE & RO--HF MAE & Miscov. & FA & Escape & Hold & $J$ \\
 & $h_{\min}$ / $\varphi$ / $U$ & $h_{\min}$ / $\varphi$ / $U$ & (\%%) & & (ppm) & (\%%) & \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(body))

# ------------------------------------------------------------------ Table: ablation (Part D) + legacy sensitivity block
v6 = [("Full framework", "Full backfeeding (ours)"),
      ("w/o VoI score (RO-variance)", "w/o VoI score (RO-variance)"),
      ("w/o deadline-aware admission", "w/o deadline-aware admission"),
      ("Full, tight deadline (90 s)", "Full, tight deadline (90 s)"),
      ("w/o admission, tight deadline (90 s)", "w/o admission, tight deadline (90 s)"),
      (r"w/o $\bar\epsilon$/$\delta$ decomposition", "w/o eps/delta decomposition"),
      ("w/o genealogy context", "w/o genealogy context"),
      ("w/o adaptive conformal", "w/o adaptive conformal"),
      ("w/o RO refresh", "w/o RO refresh"),
      ("w/o irreducible-variance term", "w/o irreducible-variance term"),
      ("RO only (audit refresh)", "RO-only")]
body = []
for lab, v in v6:
    r = D[v]; f = r.get("full_minus_this")
    body.append(r"%s & %.2f & %.2f & %.2f & %.2f & %.2f & %.3f & %s \\" % (
        lab, r["miscov"], r["FA"], r["hold"], r["calls"], r["miss"], r["cost"], ci(f) if f else "--"))
legacy = json.loads((HERE / "results/exp6.json").read_text())
names = {"rho_m=0.05": r"$\rho_m$=0.05", "rho_m=0.1": r"$\rho_m$=0.1", "rho_m=0.2": r"$\rho_m$=0.2",
         "rho_m=0.5": r"$\rho_m$=0.5", "audit=0": r"$\rho_a$=0", "audit=0.0025": r"$\rho_a$=0.0025",
         "audit=0.01": r"$\rho_a$=0.01", "O3 from all escalations": "O3 from all escalations",
         "delay=0": r"$D$=0", "delay=40": r"$D$=40", "delay=200": r"$D$=200",
         "alpha=0.02": r"$\alpha$=0.02", "alpha=0.05": r"$\alpha$=0.05", "alpha=0.1": r"$\alpha$=0.1"}
lrows = []
for r in legacy:
    if r["name"] in names:
        m = r["m"]
        lrows.append(r"%s & %.2f & %d & %.2f & -- & %.2f & %.3f & -- \\" % (
            names[r["name"]], m["miscov"], m["FA"], m["hold"], m["miss"], m["cost"]))
write("../code/E4_code/code/results/tab_exp6_p1.tex", r"""\begin{table}[!htbp]
\centering
\caption{Ablation of the full framework (200 HF training runs, VoI gate, $b=5\%%$, RO refresh on). Upper block: event-based simulator, means over eight seeds; FA per run; calls: discretionary HF calls per run; miss: deadline misses per run; last column: cost of the full framework minus that of the variant with 95\%% paired $t$ interval (negative: the full framework is cheaper). Lower block: sensitivity to the gauge fraction $\rho_m$, audit rate $\rho_a$, gauge delay $D$ and level $\alpha$ in the reference simulator (single seed; descriptive only).}\label{tab:exp6}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lccccccl@{}}
\toprule
Configuration & Miscov.\ (\%%) & FA & Hold (\%%) & Calls & Miss & $J$ & Full $-$ variant \\
\midrule
%s
\midrule
\multicolumn{8}{@{}l}{\emph{Reference simulator, seed 11}} \\
%s
\bottomrule
\end{tabular}}
\end{table}
""" % ("\n".join(body), "\n".join(lrows)))

# ------------------------------------------------------------------ Table: cost-ratio map and prior weight (Parts B, C)
B, C = S.get("B", []), S.get("C", [])
if len(B) == 9 and len(C) == 4:
    body = []
    for r in sorted(B, key=lambda r: (r["c_fa"], r["c_hf"])):
        ar = r["arms"]
        body.append(r"%g & %g & %.1f & %s & %s & %.1f & %s \\" % (
            r["c_fa"], r["c_hf"], ar["cold_voi"]["calls"], ci(r["cold_vs_ro"]), ci(r["cold_vs_random"]),
            ar["mature_voi"]["calls"], ci(r["mature_vs_ro"], 4)))
    cbody = []
    for r in sorted(C, key=lambda r: r["prior_w"]):
        ar = r["arms"]
        cbody.append(r"%g & %.3f & %.1f & %.1f & %.2f & %s \\" % (
            r["prior_w"], ar["cold_voi"]["cost"], ar["cold_voi"]["calls"], ar["cold_voi"]["dec_yield"],
            ar["cold_voi"]["FA"], ci(r["vs_random"])))
    write("tab_sens.tex", r"""\begin{table}[!htbp]
\centering
\caption{First supplementary protocol, configuration with the unguarded RO refresh: pre-specified sensitivity of VoI-R in the event-based simulator (eight seeds per cell; 95\%% paired $t$ intervals of VoI-R minus comparator). (a) False-accept cost $c_{FA}$ and HF call cost $c_{HF}$ ($c_{FR}=5$, $c_H=1.5$); the policy optimises and is scored with the same costs. Cold: 40 HF training runs, full refresh; mature: 200 runs, no refresh. (b) Prior weight $w$ of the risk estimate $\hat\rho=(e+1)/(n+w)$, cold start (default $w=2/\alpha=40$).}\label{tab:sens}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}rrrllrl@{}}
\multicolumn{7}{@{}l}{(a) Cost ratios} \\
\toprule
 & & \multicolumn{3}{c}{Cold start} & \multicolumn{2}{c}{Mature} \\
\cmidrule(lr){3-5}\cmidrule(l){6-7}
$c_{FA}$ & $c_{HF}$ & Calls & vs RO only & vs matched random & Calls & vs RO only \\
\midrule
%s
\bottomrule
\end{tabular}}

\vspace{6pt}
\begin{tabular}{@{}rrrrrl@{}}
\multicolumn{6}{@{}l}{(b) Prior weight} \\
\toprule
$w$ & $J$ VoI-R & Calls & DY (\%%) & FA & vs matched random \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ("\n".join(body), "\n".join(cbody)))
else:
    print("Parts B/C incomplete: B cells %d/9, C weights %d/4" % (len(B), len(C)))
