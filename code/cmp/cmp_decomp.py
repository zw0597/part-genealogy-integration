"""Exploratory (not pre-specified) decomposition of the CMP RO residuals by entity type, and entity persistence;
same quantities for the plant-HF discrepancy of the spinning line. Run from code/: python cmp/cmp_decomp.py"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cmp_release as C


def share(r, g):
    m, inv = [], []
    for e in np.unique(g):
        v = r[g == e]
        if len(v) >= 5:
            m.append(v.mean()); inv.append(v.var(ddof=1) / len(v))
    return float(max(np.var(m) - np.mean(inv), 0) / np.var(r))


if __name__ == "__main__":
    D = C.load(); mu0, sd0 = C.ro_channel(D); seg = np.arange(C.N0, D["N"]); r = (D["y"] - mu0)[seg]
    out = {"cmp": {n: dict(share=share(r, D[n][seg]), median_len=int(np.median(np.bincount(D[n])[np.bincount(D[n]) > 0])))
                   for n in ("stage", "chamber", "dresser", "head", "pad")}}
    import twin_ops as T
    L = T.load_line(); rs = L["Yplant"] - L["Yhf"]
    out["spinning"] = {n: dict(share=[share(rs[:, q], L[n]) for q in range(3)], median_len=int(np.median(np.bincount(L[n]))))
                       for n in ("lot", "tool", "lub", "lathe")}
    json.dump(out, open("results/supp14/decomposition.json", "w"), indent=1); print(json.dumps(out, indent=1))
