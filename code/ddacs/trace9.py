"""Protocol 9, part D9: deep-drawing tracing with an onset-free evidence window and random faulty entities.
python trace9.py <_E4_ddacs_extract.npz> [seeds]   -> ../results/supp9/D9_ddacs.json"""
import json
import sys

import numpy as np

EXTRACT = sys.argv[1]
sys.argv = [sys.argv[0], EXTRACT] + sys.argv[2:]
import exp8_ddacs as E          # noqa: E402  (loads the extract given as argv[1])

if __name__ == "__main__":
    seeds = range(25) if len(sys.argv) < 3 else [int(x) for x in sys.argv[2].split(",")]
    N, NTR, START = 900, 48, 100
    out = {m: [] for m in ("raw", "iso", "ours")}
    for typ in ("lub", "coil"):
        for s in seeds:
            rng = np.random.default_rng([2000 + s, 9])
            nl, nc = (N + 25) // 50 + 1, N // 40
            k = int(rng.integers(4, nl - 3)) if typ == "lub" else int(rng.integers(4, nc - 3))
            tr = rng.choice(len(E.PG), NTR, replace=False); ro = E.ROChannel(tr, seed=s, nmc=100)
            D = E.stream(N, 900 + s, fault=(typ, k))
            pr = ro.predict(D["g"], D["b"], D["t"], np.full(N, E.MU_NOM))
            _, RES = E.run(D, pr, seed=s, policy="ro_only", ret_res=True, context=False)
            U = E.signatures(D)
            for meth in ("raw", "iso", "ours"):
                cands, sc = E.trace(D, RES, U, START, meth)
                rank = 1 + int(np.sum(sc > sc[cands.index((typ, k))]))
                out[meth].append(dict(type=typ, seed=s, entity=k, rank=rank, n=len(cands)))
            print(typ, s, k, [(m, out[m][-1]["rank"]) for m in out], flush=True)
    summ = {}
    for m, rows in out.items():
        for typ in ("lub", "coil", "all"):
            r = np.array([x["rank"] for x in rows if typ == "all" or x["type"] == typ])
            summ.setdefault(m, {})[typ] = dict(top1=float(np.mean(r == 1)), top3=float(np.mean(r <= 3)), mrr=float(np.mean(1 / r)), n=len(r))
    json.dump(dict(rows=out, summary=summ, n_cands={t: sorted({x["n"] for x in out["ours"] if x["type"] == t}) for t in ("lub", "coil")}),
              open("../results/supp9/D9_ddacs.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
