import json, glob
from collections import defaultdict
import numpy as np
from scipy.stats import t as T
R = defaultdict(list); rows = []
for p in glob.glob("results/supp20/eval_*.json"):
    r = json.load(open(p)); R[(r["src"], r["cond"])].append(r["f1"]); rows.append(r)
def pd_(a, b):
    d = np.array(a) - np.array(b); h = T.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), wins=int((d > 0).sum()), ties=int((d == 0).sum()), n=len(d))
out = {"cells": {}, "pooled": {}}
for k, v in sorted(R.items()):
    out["cells"]["%s|%s" % k] = {m: float(np.mean([x[m] for x in v])) for m in v[0]}
    print(k, {m: round(np.mean([x[m] for x in v]), 2) for m in v[0]})
for grp, sel in (("tablet", lambda r: r["src"] == "tab"), ("spinning", lambda r: r["src"] != "tab"),
                 ("spinning_interleave", lambda r: r["src"] != "tab" and r["cond"].startswith("interleave")),
                 ("spinning_other", lambda r: r["src"] != "tab" and not r["cond"].startswith("interleave"))):
    S = [r for r in rows if sel(r)]; ret = [r["f1"]["ret18"] for r in S]
    out["pooled"][grp] = {"ret_minus_fs": pd_(ret, [r["f1"]["fs"] for r in S]), "ret_minus_mono": pd_(ret, [r["f1"]["mono"] for r in S]),
                          "mean": {m: float(np.mean([r["f1"][m] for r in S])) for m in ("fs", "mono", "ret18")}}
    print(grp, json.dumps(out["pooled"][grp]))
json.dump(out, open("results/supp20_summary.json", "w"), indent=1)
