"""Part L7 of SUPPLEMENT_PROTOCOL_7.md: identity resolution under unseen corruptions and interleaved
consumption. Run from code/:  python linkage_stress.py"""
import json
import pickle
import numpy as np
import linkage as LK


def neighbours(L):
    nb = {}
    for m in range(2):
        seq = [l for l in range(len(L["lots"])) if L["lots"][l]["machine"] == m]
        for k, l in enumerate(seq):
            nb[l] = seq[k + 1] if k + 1 < len(seq) else seq[k - 1]
    return nb


def corrupt_unseen(l, nb, rng, p):
    code = LK.lot_code(l)
    if rng.random() > p:
        return code
    k = rng.integers(0, 5); s = list(code)
    if k == 0: return ""
    if k == 1:
        for _ in range(rng.integers(1, 3)):
            j = rng.integers(4, len(s)); s[j] = str((int(s[j]) + rng.integers(1, 10)) % 10)
        return "".join(s)
    if k == 2: return code[:-int(rng.integers(1, 3))]
    if k == 3:
        j = rng.integers(4, len(s) + 1); s.insert(j, str(rng.integers(0, 10))); return "".join(s)
    return LK.lot_code(nb[l])


def interleave(L, q, rng):
    lot = L["lot"].copy(); w = int(round(500 * q))
    for m in range(2):
        idx = np.where(L["spin"] == m)[0]
        seq = L["lot"][idx]
        changes = np.where(seq[1:] != seq[:-1])[0] + 1
        for c in changes:
            nxt = seq[c]
            for k in range(max(0, c - w), c):
                if rng.random() < 0.5:
                    lot[idx[k]] = nxt
    return lot


def records(L, rng, p, mode, true_lot):
    N = len(L["i"]); nl = len(L["lots"]); nb = neighbours(L); lots = []
    for l in range(nl):
        idx = np.where(true_lot == l)[0]
        t0, t1 = L["t"][idx[0]], L["t"][idx[-1]]
        lots.append(dict(code=LK.lot_code(l), machine=L["lots"][l]["machine"], qty=len(idx) + int(rng.integers(0, 6)),
                         gi_start=t0 - rng.uniform(300, 1800), gi_end=t1 + rng.uniform(300, 1800)))
    ref = (lambda i: corrupt_unseen(int(true_lot[i]), nb, rng, p)) if mode == "unseen" else \
          (lambda i: LK.corrupt_lot(LK.lot_code(int(true_lot[i])), rng, p))
    mes = [dict(serial=LK.serial(i), t=L["t"][i], machine=int(L["spin"][i]), lot_ref=ref(i),
                rev_ref=LK.REV_CODES[L["rev"][i]], true_lot=int(true_lot[i]), true_rev=int(L["rev"][i])) for i in range(N)]
    return lots, mes


def evaluate(lots, mes):
    true = np.array([r["true_lot"] for r in mes]); res = {}
    res["Exact key join"] = LK.prf(LK.link_exact(lots, mes), true)
    res["Rule canonicalisation"] = LK.prf(LK.link_canon(lots, mes), true)
    res["Canonical + edit distance"] = LK.prf(LK.link_fuzzy(lots, mes), true)
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G)
    res["Fellegi-Sunter (EM)"] = LK.prf(fsk, true)
    g, _ = LK.link_genealogy(lots, mes, llr)
    res["Ours (FS + genealogy constraints)"] = LK.prf(g, true)
    return {k: [float(x) for x in v] for k, v in res.items()}


if __name__ == "__main__":
    L = pickle.load(open("data/line_base.pkl", "rb")); out = {}
    for cond, mode, p, q in [("unseen_p0.1", "unseen", 0.10, 0.0), ("unseen_p0.3", "unseen", 0.30, 0.0),
                             ("interleave_q0.02", "orig", 0.20, 0.02), ("interleave_q0.05", "orig", 0.20, 0.05),
                             ("interleave_q0.1", "orig", 0.20, 0.10)]:
        rows = []
        for rep in range(3):
            rng = np.random.default_rng(200 + rep)
            tl = interleave(L, q, rng) if q > 0 else L["lot"].copy()
            lots, mes = records(L, rng, p, mode, tl)
            r = evaluate(lots, mes); r["_interleaved_share"] = float(np.mean(tl != L["lot"])); rows.append(r)
        out[cond] = {k: np.mean([r[k] for r in rows], 0).tolist() for k in rows[0]}
        out[cond + "_sd"] = {k: np.std([r[k] for r in rows], 0).tolist() for k in rows[0] if not k.startswith("_")}
        print(cond, {k: np.round(v, 2).tolist() for k, v in out[cond].items()}, flush=True)
    json.dump(out, open("results/supp7/L7_linkage.json", "w"), indent=1)
