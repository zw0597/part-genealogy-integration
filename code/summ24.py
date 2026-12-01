"""Protocol 24 analysis: S24 sequence baselines; U24 common candidate pool."""
import json, glob, math, types
from collections import defaultdict
import numpy as np
from scipy.stats import t as T, binomtest
J = lambda p: json.load(open(p))
sel = J("results/supp24/selected.json"); hv, hf = sel["vote"]["h"], sel["ffvote"]["h"]
M = ["fs", "ffill", "vote%d" % hv, "ffvote%d" % hf, "mono", "ret12"]
def pd_(a, b):
    d = np.array(a) - np.array(b); h = T.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), wins=int((d > 0).sum()), ties=int((d == 0).sum()), n=len(d))
E_ = [J(p) for p in glob.glob("results/supp24/eval_*.json")]; out = {"selected": sel, "methods": M, "cells": {}, "pooled": {}}
C = defaultdict(list)
for r in E_: C[("tab" if r["src"] == "tab" else "spin", r["cond"])].append(r["f1"])
out["cells"] = {"%s|%s" % k: {m: float(np.mean([x[m] for x in v])) for m in M} for k, v in sorted(C.items())}
for g in ("tab", "spin"):
    S = [r for r in E_ if (r["src"] == "tab") == (g == "tab")]
    best = max(M[:4], key=lambda m: np.mean([r["f1"][m] for r in S]))
    out["pooled"][g] = {"mean": {m: float(np.mean([r["f1"][m] for r in S])) for m in M}, "best_seq": best,
                        "ret_minus_best_seq": pd_([r["f1"]["ret12"] for r in S], [r["f1"][best] for r in S]),
                        "ret_minus_ffill": pd_([r["f1"]["ret12"] for r in S], [r["f1"]["ffill"] for r in S])}
A = defaultdict(list)
for p in glob.glob("results/supp24/amb_*.json"):
    r = J(p); A[("tab" if r["src"].startswith("tab") else "spin", r["cond"])].append(r["res"])
out["amb"] = {"%s|%s" % k: {m: dict(f1=float(np.mean([x[m]["f1"] for x in v])), part=float(100 * np.mean([x[m]["part_acc"] for x in v]))) for m in M} for k, v in sorted(A.items())}
# U24
_src = open("summ21.py").read(); S = types.ModuleType("S"); exec(_src[:_src.index("C = [r for p")], S.__dict__)
MS = ["Ours", "Twin-residual BF (isotropic, contrast)", "Twin-residual BF (isotropic)", "Black-box residual BF (GBM)", "Raw-quality BF"]
Q = [r for p in glob.glob("results/supp21/C_*.json") + glob.glob("results/supp22/C_*.json") for r in J(p)["rows"]]
def rank_in(scores, pool, same, te):
    s = np.array([-np.inf if x is None else x for x in scores]); keep = np.zeros(len(s), bool); keep[list(pool)] = True
    s = np.where(keep, s, -np.inf); st = s[te]; sm = np.isin(np.arange(len(s)), same)
    return int(np.sum((s > st) & ~sm & keep)) + 1
U = {}
for poolname in ("common", "signature"):
    rk = {m: [] for m in MS}; sizes = []
    for r in Q:
        fin = {m: {i for i, x in enumerate(r["scores"][m]) if x is not None} for m in MS}
        pool = set.intersection(*fin.values()) if poolname == "common" else fin["Ours"]
        pool |= set(r["same"]) & set.union(*fin.values())
        sizes.append(len(pool))
        for m in MS: rk[m].append(rank_in(r["scores"][m], pool, r["same"], r["true"]))
    o = {"pool_mean": float(np.mean(sizes)), "pool_median": float(np.median(sizes)), "n": len(Q)}
    for m in MS:
        a = np.array(rk[m]); o[m] = dict(top1=100 * float(np.mean(a == 1)), top3=100 * float(np.mean(a <= 3)))
    a = np.array(rk["Ours"]) == 1
    for m in ("Raw-quality BF", "Black-box residual BF (GBM)"):
        b = np.array(rk[m]) == 1; x, y = int(np.sum(a & ~b)), int(np.sum(b & ~a)); o["mcnemar_" + m] = (x, y, float(binomtest(x, x + y).pvalue) if x + y else 1.0)
    U[poolname] = o
out["U24"] = U
out["orig_pools"] = {m: float(np.mean([sum(x is not None for x in r["scores"][m]) for r in Q])) for m in MS}
json.dump(out, open("results/supp24_summary.json", "w"), indent=1, default=float)
print(json.dumps(out["U24"], indent=1, default=float)); print(json.dumps(out["pooled"], indent=1)); print(out["orig_pools"])
for k, v in out["amb"].items(): print(k, {m: round(v[m]["part"], 2) for m in M})
