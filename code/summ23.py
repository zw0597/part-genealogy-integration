"""Protocol 23 analysis: L23 leave-one-line-out calibration; T23 investigation triggers with abstain option; P23 psi grid."""
import json, glob, math, types
from collections import defaultdict
import numpy as np
_src = open("summ21.py").read(); _head = _src[:_src.index("C = [r for p")]; _tail = _src[_src.index("TG = 10"):_src.index("out = {")]
S = types.ModuleType("S"); exec(_head + _tail, S.__dict__)
J = lambda p: json.load(open(p)); M = S.M_OURS
ALL = [r for p in glob.glob("results/supp21/C_*.json") + glob.glob("results/supp22/C_*.json") for r in J(p)["rows"]]
def fitT(rows, m=M): return float(S.TG[np.argmin([S.nll(rows, m, t) for t in S.TG])])
def thr(vals, a):
    n = len(vals); k = min(n, math.ceil((n + 1) * (1 - a))); return np.sort(vals)[k - 1]
res = {"L23": {}}
lines = sorted(set(r["line"] for r in ALL)); pooled = {0.10: [], 0.05: []}; ptype = defaultdict(list)
for hl in lines:
    cal = [r for r in ALL if r["line"] != hl]; test = [r for r in ALL if r["line"] == hl]; T = fitT(cal); o = {"n_test": len(test), "T": T}
    for a in (0.10, 0.05):
        th = thr(np.array([1 - S.probs(r["scores"][M], T)[r["same"]].sum() for r in cal]), a)
        ok, size = [], []
        for r in test:
            p = S.probs(r["scores"][M], T); St = set(np.where(1 - p <= th + 1e-12)[0]); ok.append(bool(St & set(r["same"]))); size.append(len(St))
            if a == 0.10: ptype[r["type"]].append(ok[-1])
        pooled[a] += ok; o["a%g" % a] = dict(coverage=100 * np.mean(ok), mean_size=float(np.mean(size)))
    res["L23"][hl] = o
res["L23_pooled"] = {("a%g" % a): dict(coverage=100 * np.mean(v), wilson=S.wilson(sum(v), len(v)), n=len(v)) for a, v in pooled.items()}
res["L23_by_type_a0.1"] = {t: 100 * np.mean(v) for t, v in ptype.items()}
# ---------------- T23
sel = J("results/supp23/selected.json"); c = str(sel["cstar"]); res["cstar"] = sel["cstar"]
T = fitT(ALL); th = {a: thr(np.array([1 - S.probs(r["scores"][M], T)[r["same"]].sum() for r in ALL]), a) for a in (0.10, 0.05)}
def mx(q, m=M):
    v = [x for x in q["scores"][m] if x is not None]; return max(v) if v else -np.inf
nullcal = [q for s in range(2311, 2341) for q in J("results/supp23/null_cal_%d.json" % s)["queries"][c]]
nulltest = [q for s in range(2341, 2381) for q in J("results/supp23/null_test_%d.json" % s)["queries"][c]]
F = [r for p in glob.glob("results/supp23/fault_*.json") for r in J(p)["rows"]]
nullpre = [q for r in F for q in r["by_c"][c]["null"]]
o = {"n_null_cal": len(nullcal), "n_null_test": len(nulltest), "n_null_pre_onset": len(nullpre), "null_per_stream_test": len(nulltest) / 40}
for m in (M, S.M_ISO, S.M_RAW):
    h = float(np.quantile([mx(q, m) for q in nullcal], 0.9)) if nullcal else float("inf"); om = {"abstain_threshold": h}
    nt = nulltest + nullpre; om["false_attribution"] = 100 * np.mean([mx(q, m) > h for q in nt]) if nt else None
    om["false_attr_wilson"] = S.wilson(sum(mx(q, m) > h for q in nt), len(nt)) if nt else None
    for mag in (1.0, 1.5):
        rows = [r for r in F if r["m"] == mag]; trig = [r for r in rows if r["by_c"][c]["fault"] is not None]
        q = [r["by_c"][c]["fault"] for r in trig]; att = [mx(x, m) > h for x in q]
        d = dict(n=len(rows), triggered=100 * len(trig) / len(rows), median_delay=float(np.median([r["by_c"][c]["delay"] for r in trig])) if trig else None,
                 attributed=100 * np.mean(att) if q else None, top1=100 * np.mean([x["ranks"][m] == 1 for x in q]) if q else None,
                 top1_attr=100 * np.mean([x["ranks"][m] == 1 for x, a in zip(q, att) if a]) if any(att) else None,
                 top3=100 * np.mean([x["ranks"][m] <= 3 for x in q]) if q else None,
                 by_type={t: (100 * np.mean([r["by_c"][c]["fault"] is not None for r in rows if r["type"] == t])) for t in ("lot", "tool", "lathe", "lub")})
        if m == M and q:
            for a in (0.10, 0.05):
                ok, size = [], []
                for x in q:
                    p = S.probs(x["scores"][M], T); St = set(np.where(1 - p <= th[a] + 1e-12)[0]); ok.append(bool(St & set(x["same"]))); size.append(len(St))
                d["set%g" % a] = dict(coverage=100 * np.mean(ok), wilson=S.wilson(sum(ok), len(ok)), mean_size=float(np.mean(size)))
        om["m%g" % mag] = d
    o[m] = om
res["T23"] = o
# ---------------- P23
P = [J(p) for p in glob.glob("results/supp23/psi_eval_*.json")]
if P:
    res["P23_eval"] = {"n": len(P), "f1_18": float(np.mean([p["f1"]["ret18"] for p in P])), "f1_sel": float(np.mean([p["f1"]["ret%g" % sel["psi_selected"]] for p in P])),
                       "tab_18": float(np.mean([p["f1"]["ret18"] for p in P if p["src"] == "tab"])), "tab_sel": float(np.mean([p["f1"]["ret%g" % sel["psi_selected"]] for p in P if p["src"] == "tab"])),
                       "spin_18": float(np.mean([p["f1"]["ret18"] for p in P if p["src"] != "tab"])), "spin_sel": float(np.mean([p["f1"]["ret%g" % sel["psi_selected"]] for p in P if p["src"] != "tab"]))}
res["P23_dev"] = sel["psi_dev"]
json.dump(res, open("results/supp23_summary.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda x: round(x, 2) if isinstance(x, float) else str(x))[:7000])
