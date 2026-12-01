"""Table for SUPPLEMENT_PROTOCOL_10.md (paper B). Run from code/; output to $TAB_OUT (default ../../../paperB)."""
import json, os
from pathlib import Path
import numpy as np
from tables_supp9 import wilson, mcnemar

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
TY = ("lot", "tool", "lathe", "lub")
T7 = {t: json.loads((HERE / ("results/supp7/T7_hf_seed7_%s.json" % t)).read_text())["ranks"] for t in TY}
DD = {t: json.loads((HERE / ("results/supp10/DD_%s.json" % t)).read_text())["ranks"] for t in TY}
summ = {}; rows = []


def line(lab, r_by_type):
    r = np.concatenate([np.asarray(r_by_type[t]) for t in TY if t in r_by_type])
    per = " & ".join("%.0f" % (100 * np.mean(np.asarray(r_by_type[t]) == 1)) if t in r_by_type else "--" for t in TY)
    ci = wilson(int(np.sum(r == 1)), len(r))
    return r"%s & %s & %.0f [%.0f, %.0f] & %.0f & %.2f \\" % (lab, per, 100 * np.mean(r == 1), ci[0], ci[1], 100 * np.mean(r <= 3), np.mean(1 / r)), r


rows.append(r"\multicolumn{8}{@{}l}{\emph{Residual model (100 new scenarios, known onset)}} \\")
for lab, src, m in ((r"HF twin, isotropic factor", T7, "Twin-residual BF (isotropic)"), (r"HF twin, signature factor", T7, "Ours"),
                    (r"Data-driven twin, isotropic factor", DD, "Twin-residual BF (isotropic)"),
                    (r"Data-driven twin, isotropic contrast", DD, "Twin-residual BF (isotropic, contrast)"),
                    (r"Data-driven twin, signature factor", DD, "Signature factor"), (r"Black-box residuals (no entity model)", T7, "Black-box residual BF (GBM)")):
    rb = {t: ([x[m] for x in src[t]] if isinstance(src[t], list) else src[t][m]) for t in TY}
    l, r = line(lab, rb); rows.append(l); summ[lab] = r.tolist()
for a, b in (("HF twin, signature factor", "Data-driven twin, signature factor"), ("HF twin, isotropic factor", "Data-driven twin, isotropic factor")):
    summ["mcnemar %s vs %s" % (a, b)] = mcnemar(np.array(summ[a]) == 1, np.array(summ[b]) == 1)
rows.append(r"\addlinespace")
rows.append(r"\multicolumn{8}{@{}l}{\emph{Genealogy from identity resolution (25 lot faults, HF twin, corruption rate 30\%)}} \\")
rows.append(line("True lot links, isotropic factor", {"lot": T7["lot"]["Twin-residual BF (isotropic)"]})[0])
rows.append(line("True lot links, signature factor", {"lot": T7["lot"]["Ours"]})[0])
for f, lab in (("LINK_dec_orig", "Decoder, original corruptions"), ("LINK_dec_unseen", "Decoder, unseen corruptions"),
               ("LINK_fs_orig", "Fellegi--Sunter, original corruptions"), ("LINK_fs_unseen", "Fellegi--Sunter, unseen corruptions")):
    d = json.loads((HERE / ("results/supp10/%s.json" % f)).read_text())
    for m, ml in (("Twin-residual BF (isotropic)", "isotropic"), ("Signature factor", "signature")):
        r = [s["ranks"][m] for s in d["scen"]]
        rows.append(line(r"%s (%.2f\%% of links correct), %s" % (lab, 100 * d["link_accuracy"], ml), {"lot": r})[0])
        summ["%s %s" % (f, ml)] = dict(link_accuracy=d["link_accuracy"], top1=float(100 * np.mean(np.array(r) == 1)))
(OUT / "tab_p10.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{What the HF model and the genealogy contribute (known-onset set-up). Upper block: the RO channel of the twin is replaced by gradient-boosted regressors trained on the gauged parts before the checkpoint, with the same residual filter, checkpoint and factors (data-driven twin); the black-box residual baseline has no entity model. Lower block: lot faults traced on genealogies whose lot links come from identity resolution of corrupted records. Top-1 accuracy (\%%) by fault type and overall top-1 with Wilson 95\%% interval, top-3 (\%%) and MRR.}\label{tab:p10}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrlrr@{}}
\toprule
 & \multicolumn{4}{c}{Top-1 by fault type} & \multicolumn{3}{c}{Overall} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Set-up & Lot & Tool & Runout & Lubricant & Top-1 & Top-3 & MRR \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))
(HERE / "results/cie_supplement10_summary.json").write_text(json.dumps(summ, indent=1))
print({k: v for k, v in summ.items() if k.startswith("mcnemar")})
