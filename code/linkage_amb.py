"""Protocol 21 (paper B), part N21: identity resolution with undocumented rework, conflicting consumption histories and
interleaving; part-level genealogy for tracing."""
from collections import Counter
import numpy as np
import linkage as LK
import linkage_stress as LS
import linkage9 as L9
import linkage_ret as LRt
import linkage_real as LR

PSI_R = float(__import__("os").environ.get("PSI_R", "18"))


def _extras(mes, rng, r, c, delay_lo, delay_hi, t_of, nxt, p=0.2):
    """Append rework (r) and conflict (c) records. t_of(i, k) = time k positions after record i of its stream."""
    base = list(mes); n = len(base); extra = []
    for j in rng.choice(n, int(round(r * n)), replace=False):
        rec = dict(base[j]); rec["t"] = t_of(j, int(rng.integers(delay_lo, delay_hi + 1))) + 0.5
        rec["lot_ref"] = LK.corrupt_lot(LK.lot_code(rec["true_lot"]), rng, p); rec["kind"] = "rework"; extra.append(rec)
    for j in rng.choice(n, int(round(c * n)), replace=False):
        rec = dict(base[j]); rec["t"] = rec["t"] + 1e-3
        rec["lot_ref"] = LK.lot_code(nxt[rec["true_lot"]]); rec["kind"] = "conflict"; extra.append(rec)
    return base + extra


def spin_records(L, rng, r, c, inter):
    tl = LS.interleave(L, inter, rng) if inter > 0 else L["lot"].copy()
    lots, mes = LS.records(L, rng, 0.2, "orig", tl)
    nb = LS.neighbours(L); N = len(L["t"])
    t_of = lambda j, k: float(L["t"][min(N - 1, j + 2 * k)])          # cells alternate: 2k parts later is k of its cell
    return lots, _extras(mes, rng, r, c, 50, 500, t_of, nb), tl


def tab_records(rng, r, c, regime):
    true, lm = LR.genealogy(); lots, mes = LR.records(true, lm, rng, 0.2, "orig", regime)
    nxt = {}
    for m in range(true.shape[1]):
        seq = sorted([k for k in range(len(lm)) if lm[k] == m], key=lambda k: lots[k]["gi_start"])
        for a, b in zip(seq, seq[1:] + [seq[-2]]):
            nxt[a] = b
    t_of = lambda j, k: float(mes[j]["t"] + k)
    return lots, _extras(mes, rng, r, c, 2, 20, t_of, nxt)


def decode(lots, mes):
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G); est = L9.order_from_records(lots, mes)
    return {"fs": fsk, "mono": LK.link_genealogy(est, mes, llr)[0], "ret": LRt.link_genealogy_ret(est, mes, llr, return_pen=PSI_R)}


def part_labels(mes, pred):
    by = {}
    for k, r in enumerate(mes):
        by.setdefault(r["serial"], []).append(int(pred[k]))
    return {s: Counter(v).most_common(1)[0][0] if len(set(v)) > 1 and Counter(v).most_common(2)[0][1] > Counter(v).most_common(2)[1][1] else v[0]
            for s, v in by.items()}


def evaluate(lots, mes):
    true = np.array([r["true_lot"] for r in mes]); P = decode(lots, mes); out = {}
    ptrue = {r["serial"]: r["true_lot"] for r in mes}
    conf = {r["serial"] for r in mes if r.get("kind") == "conflict"}
    for k, pr in P.items():
        lab = part_labels(mes, pr)
        out[k] = dict(f1=float(LK.prf(pr, true)[2]), part_acc=float(np.mean([lab[s] == ptrue[s] for s in lab])),
                      conflict_ok=(float(np.mean([lab[s] == ptrue[s] for s in conf])) if conf else None))
    return out, P
