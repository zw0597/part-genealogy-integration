"""Summary and tables for SUPPLEMENT_PROTOCOL_9.md (paper B). Run from code/; tables to $TAB_OUT
(default ../../../paperB)."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
S9 = HERE / "results/supp9"
OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
TYPES = ("lot", "tool", "lathe", "lub")
METH = ("Raw-quality BF", "Black-box residual BF (GBM)", "Twin-residual BF (isotropic)",
        "Twin-residual BF (isotropic, contrast)", "Ours")
LAB = {"Raw-quality BF": "Raw-quality BF", "Black-box residual BF (GBM)": "Black-box residual BF (GBM)",
       "Twin-residual BF (isotropic)": "Twin-residual BF, isotropic",
       "Twin-residual BF (isotropic, contrast)": "Twin-residual BF, isotropic, contrast",
       "Ours": r"\textbf{Signature factor with contrast (proposed)}"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - h) / d, 100 * (c + h) / d)


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired successes a, b (boolean arrays)."""
    n01 = int(np.sum(a & ~b)); n10 = int(np.sum(~a & b)); n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(n01, n10), n, 0.5))
    return dict(a_only=n01, b_only=n10, p=float(p))


def load_scen(lines):
    S = []
    for p in sorted(S9.glob("T9_*.json")):
        r = json.loads(p.read_text())
        if r["line"] in lines:
            S += [dict(s, line=r["line"]) for s in r["scen"]]
    return S


def summarise(S, Hq="Hq300"):
    n = len(S); det = [s for s in S if s["detected"]]
    out = dict(n=n, detected=len(det), delay_median=float(np.median([s["delay"] for s in det])) if det else None,
               ckpt_after_onset=int(sum(s[Hq]["ckpt_after_onset"] for s in det)),
               false_alarms_before=int(sum(s["false_alarms_before"] > 0 for s in S)))
    for m in METH:
        r = np.array([s[Hq]["ranks"][m] if s["detected"] else 10 ** 6 for s in S])
        out[m] = dict(top1=float(100 * np.mean(r == 1)), top3=float(100 * np.mean(r <= 3)),
                      mrr=float(np.mean(1 / r)), ci1=wilson(int(np.sum(r == 1)), n),
                      top1_det=float(100 * np.mean(r[r < 10 ** 6] == 1)) if det else None,
                      per={t: float(100 * np.mean([x == 1 for x, s in zip(r, S) if s["type"] == t])) for t in TYPES},
                      det_per={t: int(sum(s["detected"] for s in S if s["type"] == t)) for t in TYPES})
    ok = lambda m: np.array([s["detected"] and s[Hq]["ranks"][m] == 1 for s in S])
    out["mcnemar_vs_iso_contrast"] = mcnemar(ok("Ours"), ok("Twin-residual BF (isotropic, contrast)"))
    out["mcnemar_vs_iso"] = mcnemar(ok("Ours"), ok("Twin-residual BF (isotropic)"))
    out["mcnemar_contrast_vs_iso"] = mcnemar(ok("Twin-residual BF (isotropic, contrast)"), ok("Twin-residual BF (isotropic)"))
    conf = [s for s in det if s[Hq]["p_top"]["Ours"] > 0.9]
    out["confident"] = dict(n=len(conf), correct=int(sum(s[Hq]["top_true"]["Ours"] for s in conf)))
    return out


def null_summary(lines):
    st = []
    for p in sorted(S9.glob("N9_*.json")):
        r = json.loads(p.read_text())
        if r["line"] in lines:
            st += r["streams"]
    al = [len(s["alarms"]) for s in st]
    att = [a["Ours"] for s in st for a in s["attributions"]]
    return dict(streams=len(st), with_alarm=int(sum(a > 0 for a in al)), alarms=int(sum(al)),
                confident_false=int(sum(x > 0.9 for x in att)))


if __name__ == "__main__":
    summ = {}
    groups = {"Released line": ("base",), "Three new lines": ("s71", "s72", "s73")}
    for g, lines in groups.items():
        S = load_scen(lines)
        if not S:
            continue
        summ[g] = {Hq: summarise(S, Hq) for Hq in ("Hq0", "Hq300")}
        summ[g]["null"] = null_summary(lines)
    D = json.loads((S9 / "D9_ddacs.json").read_text()); summ["DDACS"] = D["summary"]; summ["DDACS_ncands"] = D["n_cands"]
    for k in ("K9", "K9b"):
        p = S9 / ("%s_linkage.json" % k)
        if p.is_file():
            summ[k] = json.loads(p.read_text())
    (HERE / "results/cie_supplement9_summary.json").write_text(json.dumps(summ, indent=1))
    # ---------------- tracing table
    rows = []
    for g in groups:
        if g not in summ:
            continue
        s = summ[g]["Hq300"]; nl = summ[g]["null"]
        rows.append(r"\multicolumn{9}{@{}l}{\emph{%s: %d faults, %d detected (median delay %d parts); %d no-fault streams, %d with a false alarm}} \\" % (
            g, s["n"], s["detected"], s["delay_median"], nl["streams"], nl["with_alarm"]))
        for m in METH:
            x = s[m]
            rows.append(r"%s & %s & %.0f [%.0f, %.0f] & %.0f & %.2f \\" % (
                LAB[m], " & ".join("%.0f" % x["per"][t] for t in TYPES), x["top1"], x["ci1"][0], x["ci1"][1], x["top3"], x["mrr"]))
        rows.append(r"\addlinespace")
    (OUT / "tab_alarm.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Tracing without knowledge of the fault onset. An alarm from a scan of the isotropic contrast factor selects the checkpoint; evidence up to 300 parts after the alarm. Top-1 accuracy (\%%) by fault type and overall top-1 (with Wilson 95\%% interval), top-3 accuracy (\%%) and MRR over all injected faults; an undetected fault counts as a miss for every method.}\label{tab:alarm}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrlrr@{}}
\toprule
 & \multicolumn{4}{c}{Top-1 by fault type} & \multicolumn{3}{c}{Overall} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Method & Lot & Tool & Runout & Lubricant & Top-1 & Top-3 & MRR \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]).replace(r"\multicolumn{9}", r"\multicolumn{8}"))
    # ---------------- DDACS table (onset-free)
    rows = []
    for m, l in (("raw", "Raw-quality BF"), ("iso", "Twin-residual BF, isotropic"), ("ours", r"\textbf{Signature factor (proposed)}")):
        a = summ["DDACS"][m]
        rows.append(r"%s & %.0f & %.0f & %.2f & %.0f & %.0f & %.2f & %.0f & %.0f & %.2f \\" % (
            l, 100 * a["lub"]["top1"], 100 * a["lub"]["top3"], a["lub"]["mrr"], 100 * a["coil"]["top1"], 100 * a["coil"]["top3"],
            a["coil"]["mrr"], 100 * a["all"]["top1"], 100 * a["all"]["top3"], a["all"]["mrr"]))
    (OUT / "tab_ddacs_trace.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Tracing on the deep-drawing line with the third-party FE model (DDACS): 25 scenarios per fault type with the faulty lot or coil drawn at random, evidence from part 100 to the end of the 900-part stream (independent of the onset), %d candidate lots and coils. Top-1 and top-3 accuracy in \%%; MRR: mean reciprocal rank.}\label{tab:ddacstrace}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Lubricant lot, $\mu=0.14$} & \multicolumn{3}{c}{Coil label error} & \multicolumn{3}{c}{Both} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Method & Top-1 & Top-3 & MRR & Top-1 & Top-3 & MRR & Top-1 & Top-3 & MRR \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (summ["DDACS_ncands"]["lub"][0], "\n".join(rows)))
    print(json.dumps({g: {Hq: {k: (v if not isinstance(v, dict) or "top1" not in v else round(v["top1"], 1)) for k, v in summ[g][Hq].items()}
                          for Hq in ("Hq0", "Hq300")} for g in groups if g in summ}, indent=1, default=str)[:4000])
