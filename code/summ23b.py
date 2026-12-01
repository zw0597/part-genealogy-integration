"""Summaries for psi_r = 12 (protocol 23): linkage on fresh seeds (P23 eval), ambiguous records and RX tracing (amb12)."""
import json, glob
from collections import defaultdict
import numpy as np
from scipy.stats import t as T
J = lambda p: json.load(open(p))
R = defaultdict(list); rows = []
for p in glob.glob("results/supp23/psi_eval_*.json"):
    r = J(p); R[(r["src"], r["cond"])].append(r["f1"]); rows.append(r)
def pd_(a, b):
    d = np.array(a) - np.array(b); h = T.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), wins=int((d > 0).sum()), ties=int((d == 0).sum()), n=len(d))
out = {"cells": {"%s|%s" % k: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for k, v in R.items()}, "pooled": {}}
for grp, sel in (("tablet", lambda r: r["src"] == "tab"), ("spinning", lambda r: r["src"] != "tab")):
    S = [r for r in rows if sel(r)]; ret = [r["f1"]["ret12"] for r in S]
    out["pooled"][grp] = {"ret_minus_fs": pd_(ret, [r["f1"]["fs"] for r in S]), "ret_minus_mono": pd_(ret, [r["f1"]["mono"] for r in S]),
                          "ret12_minus_ret18": pd_(ret, [r["f1"]["ret18"] for r in S]), "mean": {m: float(np.mean([r["f1"][m] for r in S])) for m in ("fs", "mono", "ret18", "ret12")}}
json.dump(out, open("results/supp23_psi_summary.json", "w"), indent=1)
N = defaultdict(list)
for p in glob.glob("results/supp23/amb12/N_*.json"):
    r = J(p); N[("tab" if r["src"].startswith("tab") else "spin", r["src"] if r["src"].startswith("tab") else "lines", r["cond"])].append(r["res"])
NN = {"%s|%s|%s" % k: {m: {q: (float(np.mean([x[m][q] for x in v])) if v[0][m][q] is not None else None) for q in ("f1", "part_acc", "conflict_ok")} for m in ("fs", "mono", "ret")} for k, v in N.items()}
A = {J(p)["method"]: J(p) for p in glob.glob("results/supp23/amb12/A_*.json")}
AA = {k: dict(part_accuracy=v["part_accuracy"], top1={m: 100 * np.mean([s[m] == 1 for s in v["scen"]]) for m in v["scen"][0]}) for k, v in A.items()}
json.dump({"N": NN, "A": AA}, open("results/supp23_amb12_summary.json", "w"), indent=1)
for k, v in out["pooled"].items(): print(k, json.dumps(v))
for k, v in sorted(out["cells"].items()): print(k, {m: round(x, 2) for m, x in v.items()})
print({k: (round(100 * v["part_accuracy"], 2), v["top1"]) for k, v in AA.items()})
