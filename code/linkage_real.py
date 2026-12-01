"""Part L19 of SUPPLEMENT_PROTOCOL_19.md: identity resolution on the real lot-consumption sequences of the
tablet record (Zagar & Mihelic 2022). Linkage code of protocols 4, 7 and 9 unchanged."""
import os

import numpy as np
import pandas as pd

import linkage as LK
import linkage_stress as LS
import linkage9 as L9

HERE = os.path.dirname(os.path.abspath(__file__))
MATS = ("api_batch", "smcc_batch", "lactose_batch", "starch_batch")


def genealogy():
    L = pd.read_csv(os.path.join(HERE, "pharma", "data", "Laboratory.csv"), sep=None, engine="python")
    use = []; lot_mat = []; g = 0; true = np.zeros((len(L), len(MATS)), int)
    for m, col in enumerate(MATS):
        ids = {}
        for i, v in enumerate(L[col].values):
            if v not in ids:
                ids[v] = g; g += 1; lot_mat.append(m)
            true[i, m] = ids[v]
    return true, np.array(lot_mat)


def records(true, lot_mat, rng, p, mode, regime):
    N, M = true.shape; nl = len(lot_mat); lots = []
    for l in range(nl):
        m = lot_mat[l]; idx = np.where(true[:, m] == l)[0]
        lots.append(dict(code=LK.lot_code(l), machine=int(m), qty=len(idx) + int(rng.integers(0, 3)), first=float(idx[0]), last=float(idx[-1])))
    for l in lots:
        if regime == "W":
            l["gi_start"] = l["first"] - rng.uniform(0.5, 3); l["gi_end"] = l["last"] + rng.uniform(0.5, 3)
        else:
            l["gi_start"] = l["first"] - rng.uniform(1, 8)
    nb = {}
    for m in range(M):
        seq = sorted([k for k in range(nl) if lot_mat[k] == m], key=lambda k: lots[k]["gi_start"])
        for a, b in zip(seq, seq[1:] + [None]):
            nb[a] = b if b is not None else seq[-2]
            if regime == "G":
                lots[a]["gi_end"] = np.inf if b is None else lots[b]["gi_start"] + 8
    ref = (lambda l: LS.corrupt_unseen(l, nb, rng, p)) if mode == "unseen" else (lambda l: LK.corrupt_lot(LK.lot_code(l), rng, p))
    mes = [dict(serial="B%04d-%d" % (i, m), t=float(i), machine=m, lot_ref=ref(int(true[i, m])), rev_ref=LK.REV_CODES[0],
                true_lot=int(true[i, m]), true_rev=0) for i in range(N) for m in range(M)]
    return lots, mes


def interleaving(true, lot_mat):
    out = {}
    for m, col in enumerate(MATS):
        s = true[:, m]; sw = int(np.sum(s[1:] != s[:-1])); nl = int(np.sum(lot_mat == m))
        out[col] = dict(lots=nl, switches=sw, returns=sw - (nl - 1))
    return out


def evaluate(lots, mes):
    true = np.array([r["true_lot"] for r in mes]); mat = np.array([r["machine"] for r in mes])
    res = {}
    preds = {"Exact key join": LK.link_exact(lots, mes), "Rule canonicalisation": LK.link_canon(lots, mes),
             "Canonical + edit distance": LK.link_fuzzy(lots, mes)}
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G); preds["Fellegi-Sunter (EM)"] = fsk
    preds["Decoder, master issue order"], _ = LK.link_genealogy(lots, mes, llr)
    preds["Decoder, order estimated from records"], _ = LK.link_genealogy(L9.order_from_records(lots, mes), mes, llr)
    for k, pr in preds.items():
        res[k] = dict(all=[float(x) for x in LK.prf(pr, true)], api=[float(x) for x in LK.prf(pr[mat == 0], true[mat == 0])],
                      exc=[float(x) for x in LK.prf(pr[mat > 0], true[mat > 0])])
    return res
