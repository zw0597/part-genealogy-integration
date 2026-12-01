"""Part K9 of SUPPLEMENT_PROTOCOL_9.md: identity resolution with realistic goods-issue records.
Run from code/: python linkage9.py"""
import json
import pickle

import numpy as np

import linkage as LK
import linkage_stress as LS


def records_realistic(L, rng, p, mode):
    true_lot = L["lot"]; N = len(L["i"]); nl = len(L["lots"]); nb = LS.neighbours(L); lots = []
    for l in range(nl):
        idx = np.where(true_lot == l)[0]
        lots.append(dict(code=LK.lot_code(l), machine=L["lots"][l]["machine"], qty=250,
                         gi_start=L["t"][idx[0]] - rng.uniform(1800, 28800), first=L["t"][idx[0]]))
    for m in range(2):
        seq = sorted([k for k in range(nl) if lots[k]["machine"] == m], key=lambda k: lots[k]["first"])
        for a, b in zip(seq, seq[1:] + [None]):
            lots[a]["gi_end"] = np.inf if b is None else lots[b]["gi_start"] + 28800
    ref = (lambda i: LS.corrupt_unseen(int(true_lot[i]), nb, rng, p)) if mode == "unseen" else \
          (lambda i: LK.corrupt_lot(LK.lot_code(int(true_lot[i])), rng, p))
    mes = [dict(serial=LK.serial(i), t=L["t"][i], machine=int(L["spin"][i]), lot_ref=ref(i),
                rev_ref=LK.REV_CODES[L["rev"][i]], true_lot=int(true_lot[i]), true_rev=int(L["rev"][i])) for i in range(N)]
    return lots, mes


def order_from_records(lots, mes):
    """Copy of the lots whose gi_start is replaced, for ordering only, by the median time of the MES records
    whose canonicalised key equals the lot code (issue time if there is none)."""
    code2 = {l["code"]: k for k, l in enumerate(lots)}; ts = {}
    for r in mes:
        k = code2.get(LK.canon_lot(r["lot_ref"]))
        if k is not None:
            ts.setdefault(k, []).append(r["t"])
    out = [dict(l) for l in lots]
    for k, l in enumerate(out):
        if k in ts:
            l["gi_start"] = float(np.median(ts[k]))
    return out


def evaluate(lots, mes, followup=False):
    if followup:
        true = np.array([r["true_lot"] for r in mes])
        G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G)
        g, _ = LK.link_genealogy(order_from_records(lots, mes), mes, llr)
        return {"Fellegi-Sunter (EM)": [float(x) for x in LK.prf(fsk, true)],
                "Ours, order estimated from records": [float(x) for x in LK.prf(g, true)]}
    res = LS.evaluate(lots, mes)
    true = np.array([r["true_lot"] for r in mes])
    G = LK.comparison(lots, mes); G0 = G.copy(); G0[:, :, 0] = 0          # no key evidence
    _, llr0 = LK.link_fs(G0)
    g0, _ = LK.link_genealogy(lots, mes, llr0)
    res["Decoder, order and window only (ablation)"] = [float(x) for x in LK.prf(g0, true)]
    return res


if __name__ == "__main__":
    import sys
    L = pickle.load(open("data/line_base.pkl", "rb")); out = {}
    FU = "followup" in sys.argv; base = 310 if FU else 300
    for cond, mode, p in (("realistic_orig_p0.1", "orig", 0.10), ("realistic_orig_p0.3", "orig", 0.30),
                          ("realistic_unseen_p0.3", "unseen", 0.30)):
        rows = []
        for rep in range(3):
            rng = np.random.default_rng(base + rep)
            lots, mes = records_realistic(L, rng, p, mode)
            rows.append(evaluate(lots, mes, FU))
        out[cond] = {k: np.mean([r[k] for r in rows], 0).tolist() for k in rows[0]}
        out[cond + "_sd"] = {k: np.std([r[k] for r in rows], 0).tolist() for k in rows[0]}
        print(cond, {k: np.round(v, 2).tolist() for k, v in out[cond].items()}, flush=True)
    json.dump(out, open("results/supp9/K9%s_linkage.json" % ("b" if FU else ""), "w"), indent=1)
