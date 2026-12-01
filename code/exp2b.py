"""Exp. 2b: risk-adjusted VoI (VoI-R) against RO-only and hold-only VoI, base line and cold start."""
import numpy as np, pickle, json, sys
from multiprocessing import Pool
sys.path.insert(0, '/home/claude/code')
import twin_ops as T
L = T.load_line()


def one(a):
    name, ntr, cfg = a
    RO, P = pickle.load(open("data/ro_podgp%d.pkl" % ntr, "rb"))
    O = T.run_gate(L, RO, (P[0].copy(), P[1].copy()), cfg); m = O["metrics"]
    return dict(name=name, ntr=ntr, cfg=cfg, m={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()})


if __name__ == "__main__":
    jobs = []
    for s in (11, 12, 13, 14, 15):
        jobs.append(("RO-only", 200, dict(policy="ro_only", refresh=False, seed=s)))
        for b in (0.01, 0.03, 0.05, 0.08):
            jobs.append(("VoI (hold-only value)", 200, dict(policy="voi", budget=b, refresh=False, seed=s)))
            jobs.append(("VoI-R (ours)", 200, dict(policy="voi", budget=b, refresh=False, seed=s, risk_voi=True, shadow=True)))
    with Pool(2) as p:
        R = p.map(one, jobs)
    json.dump(R, open("results/exp2b.json", "w"), indent=1)
    import collections
    agg = collections.defaultdict(list)
    for r in R: agg[(r["name"], r["cfg"].get("budget"))].append([r["m"][k] for k in ("cost", "FA", "hold", "esc", "dec_yield")])
    for k, v in sorted(agg.items(), key=lambda x: (str(x[0][1]), x[0][0])):
        v = np.array(v); print(k, v.mean(0).round(4), v[:, 0].std().round(4))
