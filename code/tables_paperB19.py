"""Paper B tables for protocols 19-20 (measured genealogy records; decoder with lot returns)."""
import json, glob, os
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
S19 = json.loads((HERE / "results/supp19_summary.json").read_text()); S20 = json.loads((HERE / "results/supp23_psi_summary.json").read_text())
CN = {"W_orig_0.1": r"windows, original, 10\%", "W_orig_0.3": r"windows, original, 30\%", "W_unseen_0.3": r"windows, unseen, 30\%",
      "G_orig_0.1": r"goods issue, original, 10\%", "G_orig_0.3": r"goods issue, original, 30\%", "G_unseen_0.3": r"goods issue, unseen, 30\%"}
rows = []
for c in ("W_orig_0.1", "W_orig_0.3", "W_unseen_0.3", "G_orig_0.1", "G_orig_0.3", "G_unseen_0.3"):
    a = S19["link"][c]; e = S20["cells"]["tab|" + c]
    rows.append(r"%s & %.1f & %.1f & %.1f & %.1f & %.1f (%.1f) & %.1f & %.1f & %.1f & %.1f \\" % (CN[c], a["Exact key join"]["all"][2], a["Rule canonicalisation"]["all"][2],
                a["Fellegi-Sunter (EM)"]["all"][2], a["Decoder, order estimated from records"]["all"][2], a["Decoder, order estimated from records"]["api"][2],
                a["Decoder, order estimated from records"]["exc"][2], e["fs"], e["mono"], e["ret18"], e["ret12"]))
SP = {"orig_p0.3": r"original corruption, 30\%", "unseen_p0.3": r"unseen corruption, 30\%", "interleave_q0.02": r"2\% of parts interleaved",
      "interleave_q0.05": r"5\% of parts interleaved", "interleave_q0.1": r"10\% of parts interleaved", "realistic_p0.3": r"goods-issue records, 30\%"}
rows2 = []
for c, nm in SP.items():
    v = [S20["cells"]["%s|%s" % (l, c)] for l in ("base", "s71", "s72", "s73")]
    rows2.append(r"%s & %.2f & %.2f & %.2f & %.2f \\" % (nm, np.mean([x["fs"] for x in v]), np.mean([x["mono"] for x in v]), np.mean([x["ret18"] for x in v]), np.mean([x["ret12"] for x in v])))
P = S20["pooled"]
fmt = lambda d: r"%+.2f [%+.2f, %+.2f] (%d/%d)" % (d["mean"], d["lo"], d["hi"], d["wins"], d["n"])
(OUT / "tab_reallink.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Identity resolution on measured consumption sequences and the decoder with lot returns (F1 of lot links in \%%). (a) Tablet record of 1005 production batches with 295 lots of four materials, keys corrupted synthetically; left: all methods on the first five corruption seeds (measured-records study; decoders with the consumption order estimated from the records; API (excipient) lots in brackets); right: Fellegi--Sunter, the monotone decoder and the decoder with returns at $\psi_r=18$ and at the selected $\psi_r=\psi=12$, on five new seeds (return-penalty study). (b) Four simulated spinning lines, three new seeds each. Pooled difference of the decoder with returns at $\psi_r=\psi$: tablets, vs Fellegi--Sunter %s, vs monotone decoder %s, vs $\psi_r=18$ %s; spinning lines, vs Fellegi--Sunter %s, vs monotone decoder %s, vs $\psi_r=18$ %s (95\%% $t$-interval; cells $\times$ seeds won).}\label{tab:reallink}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
\multicolumn{10}{@{}l}{\emph{(a) Tablet record}} \\
 & \multicolumn{5}{c}{Measured-records study (seeds 1--5)} & \multicolumn{4}{c}{Return-penalty study (new seeds)} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-10}
Records, corruption, rate & Exact & Canonical & F--S & Decoder & API (exc.) & F--S & Monot. & $\psi_r{=}18$ & $\psi_r{=}\psi$ \\
\midrule
%s
\midrule
\multicolumn{10}{@{}l}{\emph{(b) Spinning lines (return-penalty study, new seeds, mean of four lines)}} \\
 & & & & & & F--S & Monot. & $\psi_r{=}18$ & $\psi_r{=}\psi$ \\
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (fmt(P["tablet"]["ret_minus_fs"]), fmt(P["tablet"]["ret_minus_mono"]), fmt(P["tablet"]["ret12_minus_ret18"]), fmt(P["spinning"]["ret_minus_fs"]), fmt(P["spinning"]["ret_minus_mono"]), fmt(P["spinning"]["ret12_minus_ret18"]),
       "\n".join(rows), "\n".join(r"%s & & & & & & %s" % tuple(x.split(" & ", 1)) for x in rows2)))
MN = [("twin_contrast", "Twin-residual contrast"), ("twin_bf", "Twin-residual Bayes factor"), ("raw_bf", "Raw-quality Bayes factor"),
      ("lasso", "Covariate-adjusted Lasso"), ("defect_rate", "Defect-rate join")]
tr = []
for rec, rn in (("tab", "Tablet batches (residuals of a virtual-metrology channel; 81 candidates on average)"),
                ("cmp", "CMP wafers (residuals of a virtual-metrology channel; 44 candidates on average)")):
    tr.append(r"\multicolumn{9}{@{}l}{\emph{%s}} \\" % rn)
    for m, nm in MN:
        a, b = S19["trace"]["%s_d1" % rec][m], S19["trace"]["%s_d2" % rec][m]
        tr.append(r"%s & %.1f & %.1f & %.1f & %.1f & %.1f & %.1f & %.1f & %.1f \\" % (nm, a["top1"], a["top3"], a["det"], a["top1_det"] if a["top1_det"] == a["top1_det"] else float("nan"),
                                                                                b["top1"], b["top3"], b["det"], b["top1_det"]))
    tr.append(r"\addlinespace")
tr = [x.replace("nan", "--") for x in tr[:-1]]
def pf(p):
    t = "%.2g" % p
    if "e" in t:
        m, e = t.split("e"); return "%s\\times10^{%d}" % (m, int(e))
    return t
mc = lambda rec, d, a: S19["trace"]["%s_d%g" % (rec, d)]["mcnemar_%s_vs_raw" % a]
note = "; ".join("%s, $\\Delta=%g$: contrast %d/%d ($p=%s$), Bayes factor %d/%d ($p=%s$)" % ("tablets" if rec == "tab" else "CMP", d,
                 mc(rec, d, "twin_contrast")["a_only"], mc(rec, d, "twin_contrast")["raw_only"], pf(mc(rec, d, "twin_contrast")["p"]),
                 mc(rec, d, "twin_bf")["a_only"], mc(rec, d, "twin_bf")["raw_only"], pf(mc(rec, d, "twin_bf")["p"])) for rec in ("tab", "cmp") for d in (1, 2))
(OUT / "tab_realtrace.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Tracing of faults injected into measured records (200 faults per record and size; shift of $\Delta$ residual standard deviations with random sign on all members of a lot or consumable instance from its first use; evidence: all records within 100 batches or 200 wafers of the onset). Top-1 and top-3 accuracy in \%%; Det.: share of faults whose largest score exceeds the 95th percentile of 200 fault-free windows; Top-1$|$det.: top-1 accuracy among detected faults. McNemar counts of faults ranked first only by the twin method / only by the raw-quality factor: %s.}\label{tab:realtrace}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{$\Delta=1$} & \multicolumn{4}{c}{$\Delta=2$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Method & Top-1 & Top-3 & Det. & Top-1$|$det. & Top-1 & Top-3 & Det. & Top-1$|$det. \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (note, "\n".join(tr)))
print("ok")
