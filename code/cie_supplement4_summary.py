"""Summarise results/supp4 (SUPPLEMENT_PROTOCOL_4.md). Run from code/."""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t as tdist

S4 = Path("results/supp4")


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = mean(d); h = tdist.ppf(0.975, len(d) - 1) * stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(delta=m, ci=[m - h, m + h], lower=sum(x < 0 for x in d), n=len(d), pct=-100 * m / mean(b))


out = {}
# ------------------------------------------------------------------ M
M = sorted([json.loads(p.read_text()) for p in S4.glob("M_s*.json")], key=lambda r: r["seed"])
if M:
    res = dict(n=len(M), bad_variant=mean(r["bad_variant"] for r in M))
    for nt in (40, 200):
        arms = {a: "n%d_%s" % (nt, a) for a in ("norefresh", "unguarded", "safeguarded")}
        blk = {}
        for a, k in arms.items():
            blk[a] = dict(cost=mean(r[k]["cost"] for r in M), hold=mean(r[k]["hold"] for r in M),
                          FA=sum(r[k]["FA"] for r in M), calls=mean(r[k]["calls"] for r in M),
                          miscov=mean(r[k]["miscov_ro"] for r in M),
                          seg_cost=mean(r[k]["seg"]["cost"] for r in M), seg_hold=mean(r[k]["seg"]["hold"] for r in M),
                          seg_acc=mean(r[k]["seg"]["acc"] for r in M), seg_FA=sum(r[k]["seg"]["FA"] for r in M),
                          accepted=sum(a_ for r in M for _, a_ in r[k]["refresh_decisions"]),
                          candidates=sum(len(r[k]["refresh_decisions"]) for r in M))
        cmp = {}
        for x, y in (("safeguarded", "norefresh"), ("safeguarded", "unguarded"), ("unguarded", "norefresh")):
            cmp[x + " - " + y] = paired([r[arms[x]]["cost"] for r in M], [r[arms[y]]["cost"] for r in M])
            cmp[x + " - " + y + " (variant segment)"] = paired([r[arms[x]]["seg"]["cost"] for r in M],
                                                               [r[arms[y]]["seg"]["cost"] for r in M])
        res["n%d" % nt] = dict(arms=blk, paired=cmp)
    out["M"] = res

# ------------------------------------------------------------------ N
N = defaultdict(dict)
for p in S4.glob("N_*.json"):
    r = json.loads(p.read_text()); N[(r["kind"], r["variant"])][r["seed"]] = r["m"]
if N:
    resN = {}
    for kind in sorted({k for k, _ in N}):
        vs = {v: N[(kind, v)] for (k, v) in N if k == kind}
        if "final" not in vs:
            continue
        seeds = sorted(set.intersection(*[set(d) for d in vs.values()]))
        if len(seeds) < 2:
            continue
        row = dict(n=len(seeds), arms={v: dict(cost=mean(d[s]["cost"] for s in seeds), hold=mean(d[s]["hold"] for s in seeds),
                                                FA=mean(d[s]["FA"] for s in seeds), miscov=mean(d[s]["miscov_ro"] for s in seeds),
                                                miscov_amb=mean(d[s]["miscov_ro_ambiguous"] for s in seeds),
                                                accepted=sum(a for s in seeds for _, a in d[s].get("refresh_decisions", [])))
                                       for v, d in vs.items()})
        row["paired"] = {f"final - {v}": paired([vs["final"][s]["cost"] for s in seeds], [vs[v][s]["cost"] for s in seeds])
                         for v in vs if v != "final"}
        resN[kind] = row
    out["N"] = resN

# ------------------------------------------------------------------ T (tracing under Mall)
T = [json.loads(p.read_text()) for p in S4.glob("T_*.json")]
if T:
    outT = {}
    for r in T:
        for m, rk in r["ranks"].items():
            rk = np.array(rk); outT.setdefault(m, {})[r["type"]] = dict(top1=100 * float(np.mean(rk == 1)),
                                                                     top3=100 * float(np.mean(rk <= 3)), mrr=float(np.mean(1 / rk)))
    for m in outT:
        ts = list(outT[m]); allr = np.concatenate([np.array(r["ranks"][m]) for r in T])
        outT[m]["all"] = dict(top1=100 * float(np.mean(allr == 1)), top3=100 * float(np.mean(allr <= 3)), mrr=float(np.mean(1 / allr)))
    out["T"] = outT

# ------------------------------------------------------------------ O
O = S4 / "O_measured.json"
if O.is_file():
    out["O"] = json.loads(O.read_text())

Path("results/cie_supplement4_summary.json").write_text(json.dumps(out, indent=1, allow_nan=True) + "\n")
print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in out.items()})
