"""Protocol 21 analysis (paper B): calibration, conformal candidate sets, detection power, ambiguous records."""
import json, glob, math
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
M_OURS, M_ISO, M_RAW = "Ours", "Twin-residual BF (isotropic)", "Raw-quality BF"
MS = (M_OURS, "Twin-residual BF (isotropic, contrast)", M_ISO, "Black-box residual BF (GBM)", M_RAW)
J = lambda p: json.load(open(p))
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - h) / d, 100 * (c + h) / d)
def probs(s, T):
    s = np.array([-np.inf if x is None else x for x in s], float); f = np.isfinite(s)
    z = np.full(len(s), 0.0)
    if not f.any(): return np.full(len(s), 1.0 / len(s))   # no evidence for any candidate: uniform
    a = s[f] / T; a = a - a.max(); e = np.exp(a); z[f] = e / e.sum(); return z
C = [r for p in glob.glob("results/supp21/C_*.json") for r in J(p)["rows"]]
cal = [r for r in C if r["line"] == "base" and "_2101" in "x"] or None
calset = [r for p in glob.glob("results/supp21/C_base_*_2101.json") for r in J(p)["rows"]]
test = [r for p in glob.glob("results/supp21/C_*.json") if not p.endswith("_2101.json") for r in J(p)["rows"]]
TG = 10 ** np.linspace(-1, 2.5, 200)
def nll(rows, m, T):
    return -np.mean([np.log(max(probs(r["scores"][m], T)[r["same"]].sum(), 1e-12)) for r in rows])
def ece(conf, corr, nb=10):
    conf, corr = np.array(conf), np.array(corr, float); e = 0.0; tab = []
    for b in range(nb):
        m = (conf >= b / nb) & ((conf < (b + 1) / nb) if b < nb - 1 else (conf <= 1))
        if m.any(): e += m.mean() * abs(conf[m].mean() - corr[m].mean()); tab.append((b, int(m.sum()), float(conf[m].mean()), float(corr[m].mean())))
    return 100 * e, tab
out = {"n_cal": len(calset), "n_test": len(test)}
for m in (M_OURS, M_ISO, M_RAW):
    T = float(TG[np.argmin([nll(calset, m, t) for t in TG])])
    pt_cal = [probs(r["scores"][m], T)[r["same"]].sum() for r in calset]
    o = {"T": T}
    for a in (0.10, 0.05):
        n = len(pt_cal); k = min(n, math.ceil((n + 1) * (1 - a)))
        thr = np.sort(1 - np.array(pt_cal))[k - 1]
        cov, size, by = [], [], defaultdict(list)
        for r in test:
            p = probs(r["scores"][m], T); S = set(np.where((1 - p) <= thr + 1e-12)[0])
            ok = bool(S & set(r["same"])); cov.append(ok); size.append(len(S)); by["type:" + r["type"]].append(ok); by["line:" + r["line"]].append(ok)
        o["a%g" % a] = dict(threshold=float(thr), coverage=100 * np.mean(cov), wilson=wilson(sum(cov), len(cov)), mean_size=float(np.mean(size)),
                            median_size=float(np.median(size)), n_cand=float(np.mean([sum(x is not None for x in r["scores"][m]) for r in test])),
                            by={k: (100 * np.mean(v), len(v)) for k, v in sorted(by.items())})
    top = [r["ranks"][m] == 1 for r in test]
    o["top1"] = 100 * np.mean(top); o["top3"] = 100 * np.mean([r["ranks"][m] <= 3 for r in test])
    pt = [probs(r["scores"][m], T) for r in test]; conf = [p.max() for p in pt]
    corr = [int(np.argmax(p)) in r["same"] for p, r in zip(pt, test)]
    o["ece_after"], o["rel_after"] = ece(conf, corr)
    if m in (M_OURS, M_ISO):
        raw = [r["p_top_ours"] if m == M_OURS else r["p_top_iso"] for r in test]
        o["ece_before"], o["rel_before"] = ece(raw, top)
        o["share_conf90_before"] = 100 * np.mean(np.array(raw) > 0.9); o["acc_conf90_before"] = 100 * np.mean(np.array(top)[np.array(raw) > 0.9])
        o["share_conf90_after"] = 100 * np.mean(np.array(conf) > 0.9); o["acc_conf90_after"] = 100 * np.mean(np.array(corr)[np.array(conf) > 0.9]) if (np.array(conf) > 0.9).any() else None
    out[m] = o
out["test_top1_all"] = {m: 100 * np.mean([r["ranks"][m] == 1 for r in test]) for m in MS}
out["test_top3_all"] = {m: 100 * np.mean([r["ranks"][m] <= 3 for r in test]) for m in MS}
out["test_top1_by_type"] = {t: {m: 100 * np.mean([r["ranks"][m] == 1 for r in test if r["type"] == t]) for m in MS} for t in ("lot", "tool", "lathe", "lub")}
a, b = [r["ranks"][M_OURS] == 1 for r in test], [r["ranks"][M_RAW] == 1 for r in test]
x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b)); out["mcnemar_ours_raw"] = (x, y, binomtest(x, x + y).pvalue)
# D21
D = [r for p in glob.glob("results/supp21/D_*.json") for r in J(p)["rows"]]; out["D"] = {}
for m in (1.0, 1.5, 2.0):
    rows = [r for r in D if r["m"] == m]; o = {"n": len(rows)}
    for W in (500, 1000, 2000, 10 ** 9):
        k = sum(r["delay"] is not None and r["delay"] <= W for r in rows); o["W%s" % ("end" if W > 10 ** 8 else W)] = (100 * k / len(rows), wilson(k, len(rows)))
    o["median_delay"] = float(np.median([r["delay"] for r in rows if r["delay"] is not None])) if any(r["delay"] is not None for r in rows) else None
    o["by_type_end"] = {t: 100 * np.mean([r["delay"] is not None for r in rows if r["type"] == t]) for t in ("lot", "tool", "lathe", "lub")}
    o["by_type_2000"] = {t: 100 * np.mean([r["delay"] is not None and r["delay"] <= 2000 for r in rows if r["type"] == t]) for t in ("lot", "tool", "lathe", "lub")}
    o["false_alarms_before"] = float(np.mean([r["false_alarms_before"] for r in rows]))
    out["D"]["m%g" % m] = o
# N21
N = defaultdict(list)
for p in glob.glob("results/supp21/N_*.json"):
    r = J(p); N[("tab" if r["src"].startswith("tab") else "spin", r["src"] if r["src"].startswith("tab") else "lines", r["cond"])].append(r["res"])
out["N"] = {}
for k, v in sorted(N.items()):
    out["N"]["%s|%s|%s" % k] = {meth: {q: (float(np.mean([x[meth][q] for x in v])) if v[0][meth][q] is not None else None) for q in ("f1", "part_acc", "conflict_ok")} for meth in ("fs", "mono", "ret")}
A = {J(p)["method"]: J(p) for p in glob.glob("results/supp21/A_*.json")}
out["A"] = {k: dict(part_accuracy=v["part_accuracy"], top1={m: 100 * np.mean([s[m] == 1 for s in v["scen"]]) for m in v["scen"][0]}) for k, v in A.items()}
json.dump(out, open("results/supp21_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("N",)}, indent=0, default=lambda x: round(x, 3) if isinstance(x, float) else x)[:6000])
for k, v in out["N"].items(): print(k, {m: {q: (round(x, 2) if x is not None else None) for q, x in d.items()} for m, d in v.items()})
