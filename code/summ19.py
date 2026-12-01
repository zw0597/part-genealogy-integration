"""Summary of protocol 19 (paper B, measured records)."""
import json, glob
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
M = ("twin_bf", "twin_contrast", "raw_bf", "defect_rate", "lasso")
def link():
    R = defaultdict(list)
    for p in glob.glob("results/supp19/L_*.json"):
        r = json.load(open(p)); R[(r["regime"], r["mode"], r["p"])].append(r["res"])
    out = {}
    for key in sorted(R):
        rs = R[key]; out[key] = {m: {g: np.mean([x[m][g] for x in rs], 0).tolist() for g in ("all", "api", "exc")} for m in rs[0]}
    return out
def trace():
    T = defaultdict(list)
    for p in glob.glob("results/supp19/T_*.json"):
        r = json.load(open(p)); T[(r["rec"], r["delta"])] += r["rows"]
    out = {}
    for rec in ("tab", "cmp"):
        null = T[(rec, 0.0)]; thr = {m: float(np.quantile([x[m + "_max"] for x in null], 0.95)) for m in M}
        for d in (1.0, 2.0):
            rows = sorted(T[(rec, d)], key=lambda x: x["seed"]); o = {"n": len(rows), "n_cand": float(np.mean([x["n_cand"] for x in rows]))}
            for m in M:
                rk = np.array([x[m + "_rank"] for x in rows]); det = np.array([x[m + "_max"] > thr[m] for x in rows])
                o[m] = dict(top1=100 * np.mean(rk == 1), top3=100 * np.mean(rk <= 3), mrr=float(np.mean(1 / rk)), det=100 * det.mean(),
                            top1_det=100 * np.mean((rk == 1)[det]) if det.any() else float("nan"),
                            by_type={t: 100 * np.mean([x[m + "_rank"] == 1 for x in rows if x["type"] == t]) for t in sorted(set(x["type"] for x in rows))})
            for a in ("twin_contrast", "twin_bf"):
                A = np.array([x[a + "_rank"] == 1 for x in rows]); B = np.array([x["raw_bf_rank"] == 1 for x in rows])
                b, c = int(np.sum(A & ~B)), int(np.sum(~A & B))
                o["mcnemar_%s_vs_raw" % a] = dict(a_only=b, raw_only=c, p=float(binomtest(b, b + c).pvalue) if b + c else 1.0)
            o["types"] = {t: sum(1 for x in rows if x["type"] == t) for t in sorted(set(x["type"] for x in rows))}
            out["%s_d%g" % (rec, d)] = o
    return out
if __name__ == "__main__":
    L = link()
    for k, v in L.items():
        print(k); [print("   %-40s all %s  api %s  exc %s" % (m, np.round(x["all"], 1), np.round(x["api"], 1), np.round(x["exc"], 1))) for m, x in v.items()]
    Tr = trace()
    for k, o in Tr.items():
        print("==", k, "n", o["n"], "cand %.0f" % o["n_cand"], o["types"])
        for m in M:
            x = o[m]; print("   %-14s top1 %5.1f top3 %5.1f mrr %.2f det %5.1f top1|det %5.1f  by type %s" % (m, x["top1"], x["top3"], x["mrr"], x["det"], x["top1_det"], {t: round(v) for t, v in x["by_type"].items()}))
        print("   mcnemar", o["mcnemar_twin_contrast_vs_raw"], o["mcnemar_twin_bf_vs_raw"])
    json.dump(dict(link={"%s_%s_%g" % k: v for k, v in L.items()}, trace=Tr), open("results/supp19_summary.json", "w"), indent=1, default=float)
