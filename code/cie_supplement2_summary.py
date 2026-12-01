"""Summarise results/supp2 (SUPPLEMENT_PROTOCOL_2.md). Run from code/."""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t as tdist

S1 = Path("results/supp"); S2 = Path("results/supp2")
C_FR, C_H = 5.0, 1.5


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = mean(d)
    h = tdist.ppf(0.975, len(d) - 1) * stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return dict(delta=m, ci=[m - h, m + h], lower=sum(x < 0 for x in d), n=len(d), pct=-100 * m / mean(b))


def load(p, prefix):
    return [json.loads(f.read_text()) for f in sorted(p.glob(prefix + "*.json"))]


def ro_cost(m, cfa, chf):
    n = m["n"]
    return (cfa * m["FA"] + C_FR * m["FR"] + C_H * m["hold"] / 100 * n + chf * m["audits"]) / n


def oracle_saving(orc, n, cfa, chf, k):
    b = []
    for _, d, good in orc:
        if d == "A":
            b.append(C_H - cfa * (not good) - chf)
        elif d == "R":
            b.append(C_H - C_FR * good - chf)
        else:
            b.append(-chf)
    b = np.sort(np.array(b))[::-1]
    b = b[b > 0]
    if k is not None:
        b = b[:int(k)]
    return float(b.sum() / n)


out = {}
# ------------------------------------------------------------------ E: oracle + decision map
E = load(S2, "E_")
A = {r["seed"]: r for r in load(S1, "A_s")}
B = defaultdict(dict)
for r in load(S1, "B_"):
    B[(r["c_fa"], r["c_hf"])][r["seed"]] = r
for s, r in A.items():
    if s <= 18:
        B[(50, 0.3)][s] = r
cells = []
for (cfa, chf), seeds in sorted(B.items()):
    for state, nt, voi_key, ro_key in (("cold", 40, "cold_voi", "cold_ro"), ("mature", 200, "mature_voi", "mature_ro")):
        rows = []
        for s, r in sorted(seeds.items()):
            e = next((x for x in E if x["seed"] == s and x["ntrain"] == nt), None)
            if e is None:
                continue
            n = e["ro"]["n"]; rc = ro_cost(e["ro"], cfa, chf)
            rows.append(dict(seed=s, ro_cost=rc, n_amb=len(e["oracle"]),
                             realised=r[ro_key]["cost"] - r[voi_key]["cost"],
                             voi_calls=r[voi_key]["calls"],
                             oracle_matched=oracle_saving(e["oracle"], n, cfa, chf, r[voi_key]["calls"]),
                             oracle_cap=oracle_saving(e["oracle"], n, cfa, chf, 0.05 * n),
                             oracle_unlim=oracle_saving(e["oracle"], n, cfa, chf, None),
                             ro_check=abs(rc - r[ro_key]["cost"])))
        if rows:
            agg = {k: mean(x[k] for x in rows) for k in rows[0] if k != "seed"}
            agg.update(c_fa=cfa, c_hf=chf, state=state, n=len(rows),
                       pct_oracle_cap=100 * agg["oracle_cap"] / agg["ro_cost"],
                       pct_oracle_matched=100 * agg["oracle_matched"] / agg["ro_cost"],
                       pct_realised=100 * agg["realised"] / agg["ro_cost"],
                       capture_matched=agg["realised"] / agg["oracle_matched"] if agg["oracle_matched"] > 0 else float("nan"))
            cells.append(agg)
# default cell with all 20 seeds
for state, nt, vk, rk in (("cold", 40, "cold_voi", "cold_ro"), ("mature", 200, "mature_voi", "mature_ro")):
    rows = []
    for s, r in sorted(A.items()):
        e = next((x for x in E if x["seed"] == s and x["ntrain"] == nt), None)
        if e is None:
            continue
        n = e["ro"]["n"]
        rows.append(dict(ro=r[rk]["cost"], real=r[rk]["cost"] - r[vk]["cost"],
                         om=oracle_saving(e["oracle"], n, 50, 0.3, r[vk]["calls"]),
                         oc=oracle_saving(e["oracle"], n, 50, 0.3, 0.05 * n),
                         ou=oracle_saving(e["oracle"], n, 50, 0.3, None), amb=len(e["oracle"]) / n))
    if rows:
        out.setdefault("E_default20", {})[state] = {k: mean(x[k] for x in rows) for k in rows[0]} | {"n": len(rows)}
out["E_cells"] = cells

# ------------------------------------------------------------------ F: VoI-R+ on seeds 31-50
F = sorted(load(S2, "F_s"), key=lambda r: r["seed"])
if F:
    keys = [k for k in F[0] if isinstance(F[0][k], dict)]
    arms = {k: {m: mean(r[k][m] for r in F) for m in ("cost", "calls", "hold", "FA", "FR", "miscov", "dec_yield", "miss")}
            for k in keys}
    for k in ("cold_plus", "mature_plus"):
        arms[k]["refresh_accept_rate"] = mean(
            (mean(a for _, a in r[k]["refresh_decisions"]) if r[k]["refresh_decisions"] else float("nan")) for r in F)
    comp = {}
    for a_, b_ in (("cold_plus", "cold_voi"), ("cold_plus", "cold_ro"), ("cold_plus", "cold_random_vs_plus"),
                   ("cold_voi", "cold_ro"), ("mature_plus", "mature_voi_refresh"), ("mature_plus", "mature_ro_norefresh"),
                   ("mature_plus", "mature_voi_norefresh"), ("mature_voi_norefresh", "mature_ro_norefresh"),
                   ("tight_plus", "tight_voi"), ("tight_plus", "mature_ro_norefresh")):
        comp[a_ + " - " + b_] = paired([r[a_]["cost"] for r in F], [r[b_]["cost"] for r in F])
    out["F"] = dict(n=len(F), arms=arms, paired=comp,
                    random_matched=all(r["cold_random_vs_plus"]["matched"] for r in F))

# ------------------------------------------------------------------ G: transport
G = [row for r in load(S2, "G_") for row in r["rows"]]
if G:
    outG = {}
    for q in sorted({r["quota"] for r in G}):
        by = {(r["seed"], r["arm"]): r for r in G if r["quota"] == q}
        seeds = sorted({r["seed"] for r in G if r["quota"] == q})
        armsG = sorted({r["arm"] for r in G})
        res = dict(n=len(seeds), arms={a: {m: mean(by[s, a][m] for s in seeds) for m in
                                           ("cost", "calls", "hold", "acc", "FA", "misses", "dec_yield")} for a in armsG})
        res["paired"] = {f"{x} - {y}": paired([by[s, x]["cost"] for s in seeds], [by[s, y]["cost"] for s in seeds])
                         for x, y in (("voir_plus", "voir"), ("voir_plus", "ro"), ("voir_plus", "random"),
                                      ("voir_plus", "learned"), ("voir", "ro"), ("voir", "random"))}
        outG[str(q)] = res
    out["G"] = outG

# ------------------------------------------------------------------ H: tracing
H = load(S2, "H_")
if H:
    ref = json.loads(Path("results/exp5_tracing.json").read_text())["ranks"]
    outH = {}
    for r in H:
        t = r["type"]
        for m, rk in r["ranks"].items():
            rk = np.array(rk)
            outH.setdefault(m, {})[t] = dict(top1=100 * float(np.mean(rk == 1)), top3=100 * float(np.mean(rk <= 3)), n=len(rk))
        outH.setdefault("_repro", {})[t] = dict(ours=r["ranks"]["Ours"] == ref["Ours"][t][:len(r["ranks"]["Ours"])],
                                                raw=r["ranks"]["Raw-quality BF"] == ref["Raw-quality BF"][t][:len(r["ranks"]["Raw-quality BF"])])
    for m in [k for k in outH if not k.startswith("_")]:
        types = list(outH[m])
        outH[m]["all"] = dict(top1=mean(outH[m][t]["top1"] for t in types), top3=mean(outH[m][t]["top3"] for t in types))
    out["H"] = outH

# ------------------------------------------------------------------ K: oracle without refresh (protocol 3)
K = load(S2, "K_")
if K:
    grid = [(fa, hf) for fa in (15, 50, 150) for hf in (0.1, 0.3, 0.9)]
    Fd = {r["seed"]: r for r in load(S2, "F_s")}
    outK = []
    for state, nt in (("cold", 40), ("mature", 200)):
        ks = [r for r in K if r["ntrain"] == nt]
        for fa, hf in grid:
            rows = []
            for r in ks:
                n = r["ro"]["n"]; rc = ro_cost(r["ro"], fa, hf)
                rows.append(dict(ro_cost=rc, amb=len(r["oracle"]) / n,
                                 cap=oracle_saving(r["oracle"], n, fa, hf, 0.05 * n),
                                 unlim=oracle_saving(r["oracle"], n, fa, hf, None),
                                 n_pos=sum(1 for _ in r["oracle"])))
            agg = {k: mean(x[k] for x in rows) for k in rows[0]}
            agg.update(state=state, c_fa=fa, c_hf=hf, n=len(rows),
                       pct_cap=100 * agg["cap"] / agg["ro_cost"], pct_unlim=100 * agg["unlim"] / agg["ro_cost"])
            if (fa, hf) == (50, 0.3) and Fd:
                key = "cold_plus" if state == "cold" else "mature_plus"
                mk = [oracle_saving(r["oracle"], r["ro"]["n"], 50, 0.3, Fd[r["seed"]][key]["calls"]) for r in ks if r["seed"] in Fd]
                agg["matched"] = mean(mk); agg["pct_matched"] = 100 * agg["matched"] / agg["ro_cost"]
            outK.append(agg)
    out["K"] = outK

# ------------------------------------------------------------------ I: gated comparators, seeds 31-50 (protocol 3)
I = {r["seed"]: r for r in load(S2, "I_s")}
if I and F:
    Fd = {r["seed"]: r for r in F}
    seeds = sorted(set(I) & set(Fd))
    rows = [dict(Fd[s], **{k: v for k, v in I[s].items() if isinstance(v, dict)}) for s in seeds]
    keys = ("cold_plus", "cold_ro_gate", "cold_ro_norefresh", "cold_random_gate", "cold_voi", "cold_ro")
    out["I"] = dict(n=len(rows),
                    arms={k: {m: mean(r[k][m] for r in rows) for m in ("cost", "calls", "hold", "FA", "FR", "miscov", "dec_yield")} for k in keys},
                    random_matched=all(r["cold_random_gate"]["matched"] for r in rows),
                    paired={f"{a} - {b}": paired([r[a]["cost"] for r in rows], [r[b]["cost"] for r in rows])
                            for a, b in (("cold_plus", "cold_ro_gate"), ("cold_plus", "cold_random_gate"),
                                         ("cold_plus", "cold_ro_norefresh"), ("cold_ro_gate", "cold_ro"),
                                         ("cold_ro_norefresh", "cold_ro"))})

# ------------------------------------------------------------------ J: transport, gated arms (protocol 3)
J = [row for r in load(S2, "J_") for row in r["rows"]]
if J and G:
    outJ = {}
    allrows = G + J
    for q in sorted({r["quota"] for r in J}):
        by = {(r["seed"], r["arm"]): r for r in allrows if r["quota"] == q}
        seeds = sorted({r["seed"] for r in J if r["quota"] == q})
        armsJ = ("ro_gate", "random_gate", "learned_gate", "voir_plus", "ro", "voir")
        res = dict(n=len(seeds), arms={a: {m: mean(by[s, a][m] for s in seeds) for m in
                                           ("cost", "calls", "hold", "acc", "FA", "misses", "dec_yield")} for a in armsJ})
        res["paired"] = {f"{x} - {y}": paired([by[s, x]["cost"] for s in seeds], [by[s, y]["cost"] for s in seeds])
                         for x, y in (("voir_plus", "ro_gate"), ("voir_plus", "random_gate"), ("voir_plus", "learned_gate"),
                                      ("ro_gate", "ro"))}
        outJ[str(q)] = res
    out["J"] = outJ

Path("results/cie_supplement2_summary.json").write_text(json.dumps(out, indent=1, allow_nan=True) + "\n")
print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in out.items()})
