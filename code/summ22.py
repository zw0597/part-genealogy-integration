"""Protocol 22 analysis: pooled calibration (protocol-21 faults) evaluated on new faults; LAC and APS sets."""
import json, glob, math
from collections import defaultdict
import numpy as np
import types
_src = open("summ21.py").read(); _head = _src[:_src.index("C = [r for p")]
_tail = _src[_src.index("TG = 10"):_src.index("out = {")]
S = types.ModuleType("S"); exec(_head + _tail, S.__dict__)
J = lambda p: json.load(open(p))
cal = [r for p in glob.glob("results/supp21/C_*.json") for r in J(p)["rows"]]
cal1 = [r for p in glob.glob("results/supp21/C_base_*_2101.json") for r in J(p)["rows"]]
test = [r for p in glob.glob("results/supp22/C_*.json") for r in J(p)["rows"]]
def fitT(rows, m): return float(S.TG[np.argmin([S.nll(rows, m, t) for t in S.TG])])
def q(vals, a):
    n = len(vals); k = min(n, math.ceil((n + 1) * (1 - a))); return np.sort(vals)[k - 1]
def aps_score(p, same):
    o = np.argsort(-p); cum = np.cumsum(p[o]); pos = min(int(np.where(np.isin(o, same))[0][0]), len(o) - 1); return cum[pos]
def evaluate(m, calrows, rule):
    T = fitT(calrows, m); out = {"T": T, "n_cal": len(calrows)}
    P = lambda r: S.probs(r["scores"][m], T)
    for a in (0.10, 0.05):
        if rule == "lac":
            thr = q(np.array([1 - P(r)[r["same"]].sum() for r in calrows]), a)
            sets = [set(np.where(1 - P(r) <= thr + 1e-12)[0]) for r in test]
        else:
            thr = q(np.array([aps_score(P(r), r["same"]) for r in calrows]), a); sets = []
            for r in test:
                p = P(r); o = np.argsort(-p); cum = np.cumsum(p[o]); k = int(np.searchsorted(cum, thr - 1e-12)) + 1; sets.append(set(o[:k]))
        ok = [bool(Sx & set(r["same"])) for Sx, r in zip(sets, test)]; by = defaultdict(list)
        for o_, r in zip(ok, test): by["type:" + r["type"]].append(o_); by["line:" + r["line"]].append(o_)
        out["a%g" % a] = dict(coverage=100 * np.mean(ok), wilson=S.wilson(sum(ok), len(ok)), mean_size=float(np.mean([len(x) for x in sets])),
                              median_size=float(np.median([len(x) for x in sets])), by={k: (100 * np.mean(v), len(v)) for k, v in sorted(by.items())})
    pt = [P(r) for r in test]; conf = [p.max() for p in pt]; corr = [int(np.argmax(p)) in r["same"] for p, r in zip(pt, test)]
    out["ece"] = S.ece(conf, corr)[0]; c9 = np.array(conf) > 0.9
    out["share_conf90"] = 100 * c9.mean(); out["acc_conf90"] = 100 * np.mean(np.array(corr)[c9]) if c9.any() else None
    return out
res = {"n_test": len(test), "top1": {m: 100 * np.mean([r["ranks"][m] == 1 for r in test]) for m in S.MS},
       "top3": {m: 100 * np.mean([r["ranks"][m] <= 3 for r in test]) for m in S.MS}}
for m in (S.M_OURS, S.M_ISO, S.M_RAW):
    res[m] = {"pooled_lac": evaluate(m, cal, "lac"), "pooled_aps": evaluate(m, cal, "aps"), "single_lac": evaluate(m, cal1, "lac")}
json.dump(res, open("results/supp22_summary.json", "w"), indent=1, default=float)
for m in (S.M_OURS, S.M_ISO, S.M_RAW):
    for k, v in res[m].items():
        print(m[:22], k, "T %.1f" % v["T"], "| 90%%: %.1f [%.1f,%.1f] size %.1f | 95%%: %.1f [%.1f,%.1f] size %.1f | ECE %.1f conf90 %.1f/%s" % (
            v["a0.1"]["coverage"], *v["a0.1"]["wilson"], v["a0.1"]["mean_size"], v["a0.05"]["coverage"], *v["a0.05"]["wilson"], v["a0.05"]["mean_size"], v["ece"], v["share_conf90"], v["acc_conf90"]))
print("top1", {k[:20]: round(v, 1) for k, v in res["top1"].items()})
print("by", res[S.M_OURS]["pooled_lac"]["a0.1"]["by"])
