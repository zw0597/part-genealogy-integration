"""Paper B table for protocol 22 (multi-line calibration of candidate sets)."""
import json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
S = json.loads((HERE / "results/supp22_summary.json").read_text())
import glob, numpy as np
_test = [r for f in sorted(glob.glob(str(HERE / "results/supp22/C_*.json"))) for r in json.load(open(f))["rows"]]
NC = [float(np.mean([sum(x is not None for x in r["scores"][m]) for r in _test])) for m in ("Ours", "Twin-residual BF (isotropic)", "Raw-quality BF")]
rows = []
for m, n in (("Ours", "Signature factor"), ("Twin-residual BF (isotropic)", "Twin BF, isotropic"), ("Raw-quality BF", "Raw-quality BF")):
    for k, kn in (("single_lac", "released line only (100), LAC"), ("pooled_lac", "four lines (380), LAC"), ("pooled_aps", "four lines (380), APS")):
        v = S[m][k]; a, b = v["a0.1"], v["a0.05"]
        rows.append(r"%s & %s & %.1f [%.1f, %.1f] & %.1f & %.1f [%.1f, %.1f] & %.1f & %s & %s \\" % (n if k == "single_lac" else "", kn, a["coverage"], *a["wilson"], a["mean_size"], b["coverage"], *b["wilson"], b["mean_size"], ("%.1f" % v["ece"]) if k != "pooled_aps" else "", ("%.0f / %.0f" % (v["share_conf90"], v["acc_conf90"])) if (k != "pooled_aps" and v["acc_conf90"] is not None and v["share_conf90"] >= 1) else ("--" if k != "pooled_aps" else "")))
    rows.append(r"\addlinespace")
by = S["Ours"]["pooled_lac"]["a0.1"]["by"]
note = "; ".join("%s %.0f" % (k.split(":")[1].replace("lathe", "runout").replace("lub", "lubricant").replace("base", "released line").replace("s74", "new line 4").replace("s75", "new line 5").replace("s76", "new line 6"), v[0]) for k, v in by.items())
(OUT / "tab_cal22.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Candidate sets calibrated on several lines (multi-line calibration study). Temperature and conformal threshold fitted on the 100 released-line calibration faults of the complaint-triggered study or on all 380 faults of that study (released line and three new lines), evaluated on 280 new faults (100 on the released line, 180 on three further newly generated lines). Empirical coverage (\%%, Wilson 95\%% interval) and mean set size; expected calibration error of the top-candidate probability (ECE, \%%) and share of new faults with a top probability above 0.9 / their accuracy (\%%); LAC: least-ambiguous sets (\cref{eq:confset}); APS: adaptive prediction sets. Coverage of the 90\%% LAC set of the signature factor by line and fault type (\%%): %s. Top-1 accuracy on the new faults: signature factor %.1f\%%, isotropic factor %.1f\%%, black-box residuals %.1f\%%, raw quality data %.1f\%%. Mean number of candidates with evidence on the new faults: signature factor %.1f, isotropic factor %.1f, raw quality data %.1f.}\label{tab:cal22}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{90\%% set} & \multicolumn{2}{c}{95\%% set} & & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Method & Calibration set, rule & Coverage & Size & Coverage & Size & ECE & $\hat p>0.9$ \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (note, S["top1"]["Ours"], S["top1"]["Twin-residual BF (isotropic)"], S["top1"]["Black-box residual BF (GBM)"], S["top1"]["Raw-quality BF"], *NC, "\n".join(rows[:-1])))
print("ok", note)
