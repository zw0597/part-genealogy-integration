"""Summarise results/supp5 (SUPPLEMENT_PROTOCOL_5.md) and write tab_refreshvar.tex. Run from code/."""
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
S5 = HERE / "results/supp5"
_LATEX = HERE.parents[2] / "latex"
OUT = Path(os.environ.get("TAB_OUT", _LATEX if _LATEX.is_dir() else HERE / "tables"))
ARMS = ("norefresh", "ung_min", "ung_post", "ung_add", "safe_post", "safe_add")


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = mean(d); h = tdist.ppf(0.975, len(d) - 1) * stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(delta=m, ci=[m - h, m + h], lower=sum(x < 0 for x in d), n=len(d))


def load(prefix):
    return [json.loads(p.read_text()) for p in sorted(S5.glob(prefix + "*.json"))]


out = {}
for part, key in (("Q", "cost"), ("Q2", "seg")):
    rows = load(part + "_s")
    if not rows:
        continue
    res = {}
    for nt in (40, 200):
        blk = {}
        for a in ARMS:
            k = "n%d_%s" % (nt, a)
            if k not in rows[0]:
                continue
            val = (lambda r: r[k]["seg"]["cost"]) if key == "seg" else (lambda r: r[k]["cost"])
            hold = (lambda r: r[k]["seg"]["hold"]) if key == "seg" else (lambda r: r[k]["hold"])
            blk[a] = dict(cost=mean(val(r) for r in rows), hold=mean(hold(r) for r in rows),
                          FA=sum(r[k]["FA"] for r in rows), miscov=mean(r[k]["miscov_ro"] for r in rows),
                          adopted=sum(x for r in rows for _, x in r[k]["refresh_decisions"]),
                          candidates=sum(len(r[k]["refresh_decisions"]) for r in rows),
                          vs_norefresh=None if a == "norefresh" else paired([val(r) for r in rows],
                                                                            [(lambda r: r["n%d_norefresh" % nt]["seg"]["cost"] if key == "seg" else r["n%d_norefresh" % nt]["cost"])(r) for r in rows]))
        res["n%d" % nt] = blk
    res["n"] = len(rows)
    out[part] = res

Q3 = [row for r in load("Q3_") for row in r["rows"]]
if Q3:
    res = {}
    for q in sorted({r["quota"] for r in Q3}):
        by = {(r["seed"], r["arm"]): r for r in Q3 if r["quota"] == q}
        seeds = sorted({r["seed"] for r in Q3 if r["quota"] == q})
        arms = sorted({r["arm"] for r in Q3})
        res[str(q)] = {a: dict(cost=mean(by[s, a]["cost"] for s in seeds), hold=mean(by[s, a]["hold"] for s in seeds),
                               adopted=sum(by[s, a]["accepted"] for s in seeds), candidates=sum(by[s, a]["cand"] for s in seeds),
                               vs_norefresh=None if a == "norefresh" else paired([by[s, a]["cost"] for s in seeds],
                                                                                 [by[s, "norefresh"]["cost"] for s in seeds]))
                       for a in arms}
        res[str(q)]["n"] = len(seeds)
    out["Q3"] = res
(HERE / "results/cie_supplement5_summary.json").write_text(json.dumps(out, indent=1, allow_nan=True))


def ci(p):
    if p is None:
        return "--", "--"
    s = ("%+.3f [%+.3f, %+.3f]" % (p["delta"], p["ci"][0], p["ci"][1])).replace("+", "$+$").replace("-", "$-$")
    return s, "%d/%d" % (p["lower"], p["n"])


names = {"norefresh": "No refresh", "ung_min": "Unguarded, $\\min\\{s_R,s_\\Delta\\}$ (original)",
         "ung_post": "Unguarded, posterior $s_\\Delta$", "ung_add": "Unguarded, $\\sqrt{s_R^2+s_\\Delta^2}$",
         "safe_post": "Safeguarded, posterior $s_\\Delta$", "safe_add": "Safeguarded, $\\sqrt{s_R^2+s_\\Delta^2}$"}
if all(k in out for k in ("Q", "Q2", "Q3")):
    rows = []
    blocks = [("Development line, immature surrogate (20 seeds)", out["Q"]["n40"]),
              ("Development line, mature surrogate (20 seeds)", out["Q"]["n200"]),
              ("New variant, immature surrogate, variant segment (8 lines)", out["Q2"]["n40"]),
              ("New variant, mature surrogate, variant segment (8 lines)", out["Q2"]["n200"]),
              ("Transport lines, 1.5\\% cap (12 lines)", out["Q3"]["0.015"])]
    for title, blk in blocks:
        rows.append(r"\multicolumn{6}{@{}l}{\emph{%s}} \\" % title)
        for a in ARMS:
            if a not in blk:
                continue
            b = blk[a]; d, w = ci(b["vs_norefresh"])
            ad = ("%d/%d" % (b["adopted"], b["candidates"])) if a.startswith("safe") else "--"
            rows.append(r"%s & %.3f & %.1f & %s & %s & %s \\" % (names[a], b["cost"], b["hold"], ad, w, d))
        rows.append(r"\addlinespace")
    (OUT / "tab_refreshvar.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Refresh with corrected predictive variance (fifth protocol; new seeds 71--90, new variant lines 211--218 and the 12 transport lines; VoI-R with value-weighted admission). The original refresh reports $\min\{s_R,s_\Delta\}$, which is narrower than the posterior standard deviation of the corrected prediction. Cost per part and holds (\%%); adopted: candidate refreshes accepted by the safeguard; wins: runs on which the arm is cheaper than no refresh; last column: arm minus no refresh with 95\%% paired $t$ interval.}\label{tab:refreshvar}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrccl@{}}
\toprule
Refresh & Cost & Hold & Adopted & Wins & $-$ no refresh \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]))
    print("tab_refreshvar written")
print({k: (v.get("n") if isinstance(v, dict) else None) for k, v in out.items()})
