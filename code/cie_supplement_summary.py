"""Summarise results/supp/*.json (see SUPPLEMENT_PROTOCOL.md). Run from code/."""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as tdist

SUPP = Path("results/supp")
METRICS = ("cost", "calls", "audits", "hold", "acc", "FA", "FR", "miscov", "dec_yield", "miss")


def paired(a, b):
    """Mean of a-b with 95% paired t interval and the number of seeds with a<b."""
    d = [x - y for x, y in zip(a, b)]
    m = mean(d)
    h = tdist.ppf(0.975, len(d) - 1) * stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(delta=m, ci=[m - h, m + h], lower=sum(x < 0 for x in d), n=len(d),
                pct=-100 * m / mean(b))


def arms(rows, keys):
    return {k: {m: mean(r[k][m] for r in rows) for m in METRICS if m in rows[0][k]} for k in keys}


def load(prefix):
    return [json.loads(p.read_text()) for p in sorted(SUPP.glob(prefix + "*.json"))]


out = {}
# ---------------------------------------------------------------- Part A
A = sorted(load("A_s"), key=lambda r: r["seed"])
if A:
    cold = ("cold_ro", "cold_random", "cold_learned", "cold_audit_refresh", "cold_voi")
    mature = ("mature_ro", "mature_voi")
    res = dict(n=len(A), seeds=[r["seed"] for r in A], arms=arms(A, cold + mature),
               all_matched=all(r["cold_random"]["matched"] and r["cold_learned"]["matched"] for r in A),
               call_range=[min(r["cold_voi"]["calls"] for r in A), max(r["cold_voi"]["calls"] for r in A)])
    for sub, rows in (("all", A), ("seeds11_18", [r for r in A if r["seed"] <= 18])):
        if len(rows) > 1:
            res["paired_" + sub] = {b: paired([r["cold_voi"]["cost"] for r in rows], [r[b]["cost"] for r in rows])
                                    for b in cold[:-1]}
            res["paired_" + sub]["mature_ro"] = paired([r["mature_voi"]["cost"] for r in rows],
                                                       [r["mature_ro"]["cost"] for r in rows])
    out["A"] = res

# ---------------------------------------------------------------- Part B (default cell from Part A)
B = load("B_")
cells = defaultdict(list)
for r in B:
    cells[(r["c_fa"], r["c_hf"])].append(r)
cells[(50, 0.3)] = [dict(r, c_fa=50, c_hf=0.3) for r in A if r["seed"] <= 18]
outB = []
for (fa, hf), rows in sorted(cells.items()):
    rows = sorted(rows, key=lambda r: r["seed"])
    if len(rows) < 2:
        continue
    keys = ("cold_voi", "cold_random", "cold_ro", "mature_voi", "mature_ro")
    outB.append(dict(c_fa=fa, c_hf=hf, n=len(rows), arms=arms(rows, keys),
                     cold_vs_ro=paired([r["cold_voi"]["cost"] for r in rows], [r["cold_ro"]["cost"] for r in rows]),
                     cold_vs_random=paired([r["cold_voi"]["cost"] for r in rows], [r["cold_random"]["cost"] for r in rows]),
                     mature_vs_ro=paired([r["mature_voi"]["cost"] for r in rows], [r["mature_ro"]["cost"] for r in rows])))
out["B"] = outB

# ---------------------------------------------------------------- Part C (w = 40 from Part A)
C = load("C_")
cw = defaultdict(list)
for r in C:
    cw[r["prior_w"]].append(r)
cw[40] = [r for r in A if r["seed"] <= 18]
outC = []
for w, rows in sorted(cw.items()):
    rows = sorted(rows, key=lambda r: r["seed"])
    if len(rows) < 2:
        continue
    outC.append(dict(prior_w=w, n=len(rows), arms=arms(rows, ("cold_voi", "cold_random")),
                     vs_random=paired([r["cold_voi"]["cost"] for r in rows], [r["cold_random"]["cost"] for r in rows])))
out["C"] = outC

# ---------------------------------------------------------------- Part D
D = load("D_v")
byv = defaultdict(dict)
for r in D:
    byv[r["variant"]][r["seed"]] = r["m"]
outD = {}
full = byv.get("Full backfeeding (ours)", {})
for v, d in byv.items():
    seeds = sorted(d)
    row = dict(n=len(seeds), **{m: mean(d[s][m] for s in seeds) for m in METRICS + ("escape_ppm",) if m in d[seeds[0]]})
    row["mae_ro"] = [mean(d[s]["mae_ro"][k] for s in seeds) for k in range(3)]
    row["ro_hf_mae"] = [mean(d[s]["ro_hf_mae"][k] for s in seeds) for k in range(3)]
    row["cost_sd"] = stdev(d[s]["cost"] for s in seeds) if len(seeds) > 1 else 0.0
    common = [s for s in seeds if s in full]
    if v != "Full backfeeding (ours)" and len(common) > 1:
        row["full_minus_this"] = paired([full[s]["cost"] for s in common], [d[s]["cost"] for s in common])
    outD[v] = row
out["D"] = outD

Path("results/cie_supplement_summary.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in out.items()}))
