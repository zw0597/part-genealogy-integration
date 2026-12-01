"""Exp. 4: cross-system identity resolution for the part-level genealogy.
Synthetic SAP/PLM/MES/CRM records derived from the simulated line, with
realistic key corruption; five linkage methods."""
import numpy as np, json, re, time, pickle
from collections import defaultdict

CONF = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
REV_CODES = ["RCP-PK6-A.01", "RCP-PK6-A.02", "RCP-PK6-A.03"]


def lot_code(l):
    return "CH26%06d" % (100000 + 37 * l)


def serial(i):
    return "PV6-2611-%05d" % i


def corrupt_lot(code, rng, p):
    """Return a possibly corrupted lot reference as an operator/scanner would write it."""
    if rng.random() > p:
        return code
    k = rng.integers(0, 6)
    d = code[4:]
    if k == 0: return ""                                       # missing
    if k == 1: return d                                        # prefix dropped
    if k == 2: return "CH-26-" + d                             # separator variant
    if k == 3: return ("ch26 " + d.lstrip("0"))                # case/zero-strip variant
    if k == 4:                                                 # OCR confusions (1-2 chars)
        s = list(code); inv = {v: kk for kk, v in CONF.items() if kk in "OISB"}
        for _ in range(rng.integers(1, 3)):
            j = rng.integers(4, len(s))
            s[j] = inv.get(s[j], s[j])
        return "".join(s)
    s = list(code); j = rng.integers(5, len(s) - 1)            # adjacent transposition
    s[j], s[j + 1] = s[j + 1], s[j]
    return "".join(s)


def corrupt_rev(code, rng, p):
    if rng.random() > p: return code
    k = rng.integers(0, 3)
    if k == 0: return ""
    m = re.match(r"RCP-PK6-A\.0(\d)", code)
    if k == 1: return "PK6_A%s" % m.group(1)
    return "pk6-a.%s" % m.group(1).zfill(2)


def canon_lot(s):
    s = re.sub(r"[^0-9A-Za-z]", "", s.upper())
    if s.startswith("CH26"): s = s[4:]
    elif s.startswith("CH"): s = s[2:]
    s = "".join(CONF.get(ch, ch) for ch in s)
    s = re.sub(r"\D", "", s)
    if len(s) == 0: return ""
    if len(s) == 8 and s.startswith("26"): s = s[2:]
    return "CH26" + s.zfill(6)[-6:]


def canon_rev(s):
    m = re.search(r"A[._]?0?(\d)", s.upper())
    return "RCP-PK6-A.0%s" % m.group(1) if m else ""


def lev(a, b):
    if a == b: return 0
    if not a or not b: return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def build_records(L, p, rng):
    N = len(L["i"]); nl = len(L["lots"])
    lots = []
    for l in range(nl):
        idx = np.where(L["lot"] == l)[0]
        t0, t1 = L["t"][idx[0]], L["t"][idx[-1]]
        lots.append(dict(code=lot_code(l), machine=L["lots"][l]["machine"], qty=len(idx) + int(rng.integers(0, 6)),
                         gi_start=t0 - rng.uniform(300, 1800), gi_end=t1 + rng.uniform(300, 1800)))
    mes = [dict(serial=serial(i), t=L["t"][i], machine=int(L["spin"][i]),
                lot_ref=corrupt_lot(lot_code(L["lot"][i]), rng, p),
                rev_ref=corrupt_rev(REV_CODES[L["rev"][i]], rng, p), true_lot=int(L["lot"][i]),
                true_rev=int(L["rev"][i])) for i in range(N)]
    return lots, mes


def link_exact(lots, mes, key="lot_ref"):
    code2 = {l["code"]: k for k, l in enumerate(lots)}
    return np.array([code2.get(r[key], -1) for r in mes])


def link_canon(lots, mes):
    code2 = {l["code"]: k for k, l in enumerate(lots)}
    return np.array([code2.get(canon_lot(r["lot_ref"]), -1) for r in mes])


def link_fuzzy(lots, mes, maxd=2):
    codes = [l["code"] for l in lots]
    out = []
    cache = {}
    for r in mes:
        c = canon_lot(r["lot_ref"])
        if not c: out.append(-1); continue
        if c in cache: out.append(cache[c]); continue
        d = np.array([lev(c, x) for x in codes]); k = int(np.argmin(d))
        cache[c] = k if d[k] <= maxd and np.sum(d == d[k]) == 1 else -1
        out.append(cache[c])
    return np.array(out)


def comparison(lots, mes):
    """Comparison vectors gamma = (id level 0/1/2, time-window ok, machine ok) for all pairs."""
    codes = [l["code"] for l in lots]
    nl = len(lots)
    G = np.zeros((len(mes), nl, 3), int)
    cache = {}
    gs = np.array([l["gi_start"] for l in lots]); ge = np.array([l["gi_end"] for l in lots])
    mach = np.array([l["machine"] for l in lots])
    for i, r in enumerate(mes):
        c = canon_lot(r["lot_ref"])
        if c not in cache:
            if not c: cache[c] = np.full(nl, 0)
            else:
                d = np.array([lev(c, x) for x in codes])
                cache[c] = np.where(d == 0, 2, np.where(d <= 2, 1, 0))
        G[i, :, 0] = cache[c]
        G[i, :, 1] = (r["t"] >= gs) & (r["t"] <= ge)
        G[i, :, 2] = mach == r["machine"]
    return G


def fs_em(G, iters=50, prior_match=None):
    """Fellegi-Sunter with EM on the 3-field comparison vectors (conditional independence)."""
    n, nl, _ = G.shape
    pm = 1.0 / nl if prior_match is None else prior_match
    m = [np.array([0.1, 0.2, 0.7]), np.array([0.05, 0.95]), np.array([0.05, 0.95])]
    u = [np.array([0.9, 0.08, 0.02]), np.array([0.7, 0.3]), np.array([0.5, 0.5])]
    for _ in range(iters):
        lm = sum(np.log(m[f][G[:, :, f]]) for f in range(3)); lu = sum(np.log(u[f][G[:, :, f]]) for f in range(3))
        w = 1 / (1 + np.exp(lu - lm) * (1 - pm) / pm)
        pm = w.mean()
        for f, K in enumerate([3, 2, 2]):
            m[f] = np.array([(w * (G[:, :, f] == k)).sum() for k in range(K)]) + 1e-6; m[f] /= m[f].sum()
            u[f] = np.array([((1 - w) * (G[:, :, f] == k)).sum() for k in range(K)]) + 1e-6; u[f] /= u[f].sum()
    llr = sum(np.log(m[f][G[:, :, f]]) - np.log(u[f][G[:, :, f]]) for f in range(3))
    return llr, m, u


def link_fs(G, thr=0.0):
    llr, _, _ = fs_em(G)
    k = llr.argmax(1)
    best = llr[np.arange(len(k)), k]
    return np.where(best > thr, k, -1), llr


def link_genealogy(lots, mes, llr, switch_pen=12.0):
    """Ours: FS evidence + genealogy constraints. For every spinning machine,
    the sequence of consumed lots is piecewise constant and follows the SAP
    goods-issue order; Viterbi decoding over the lots issued to that machine,
    with monotone transitions and lot-capacity check."""
    out = np.full(len(mes), -1)
    mach = np.array([r["machine"] for r in mes])
    for mm in np.unique(mach):
        idx = np.where(mach == mm)[0]
        idx = idx[np.argsort([mes[i]["t"] for i in idx])]
        cand = [k for k, l in enumerate(lots) if l["machine"] == mm]
        cand = sorted(cand, key=lambda k: lots[k]["gi_start"])
        E = llr[np.ix_(idx, cand)]                    # emissions (log-likelihood ratios)
        T, S = E.shape
        dp = np.full((T, S), -np.inf); bp = np.zeros((T, S), int)
        dp[0] = E[0] - switch_pen * np.arange(S)
        for t in range(1, T):
            stay = dp[t - 1]
            move = np.concatenate([[-np.inf], dp[t - 1][:-1] - switch_pen])
            choose = move > stay
            dp[t] = np.where(choose, move, stay) + E[t]
            bp[t] = np.where(choose, np.arange(S) - 1, np.arange(S))
        s = int(np.argmax(dp[-1])); path = [s]
        for t in range(T - 1, 0, -1):
            s = bp[t, s]; path.append(s)
        path = path[::-1]
        out[idx] = [cand[s] for s in path]
    # capacity check: flag lots whose assigned count exceeds SAP quantity
    cnt = np.bincount(out[out >= 0], minlength=len(lots))
    over = [k for k in range(len(lots)) if cnt[k] > lots[k]["qty"]]
    return out, over


def prf(pred, true):
    assigned = pred >= 0
    tp = np.sum(assigned & (pred == true)); fp = np.sum(assigned & (pred != true)); fn = np.sum(~assigned | (pred != true))
    P = tp / max(tp + fp, 1); R = tp / len(true)
    return 100 * P, 100 * R, 100 * 2 * P * R / max(P + R, 1e-12)


def rev_link(mes, method):
    true = np.array([r["true_rev"] for r in mes])
    if method == "exact":
        pred = np.array([REV_CODES.index(r["rev_ref"]) if r["rev_ref"] in REV_CODES else -1 for r in mes])
    else:
        pred = np.array([REV_CODES.index(canon_rev(r["rev_ref"])) if canon_rev(r["rev_ref"]) in REV_CODES else -1 for r in mes])
        if method == "ours":   # PLM effectivity windows (revision valid in time interval)
            t = np.array([r["t"] for r in mes]); eff = np.array([0, 4000, 8000]) * 15.0
            pred = np.where(pred >= 0, pred, np.searchsorted(eff, t, side="right") - 1)
    return prf(pred, true)


if __name__ == "__main__":
    L = pickle.load(open("data/line_base.pkl", "rb"))
    out = {}
    for p in [0.05, 0.10, 0.20, 0.30]:
        rows = {}
        for rep in range(3):
            rng = np.random.default_rng(100 + rep)
            lots, mes = build_records(L, p, rng)
            true = np.array([r["true_lot"] for r in mes])
            t0 = time.time(); a = link_exact(lots, mes); ta = time.time() - t0
            t0 = time.time(); b = link_canon(lots, mes); tb = time.time() - t0
            t0 = time.time(); cz = link_fuzzy(lots, mes); tc = time.time() - t0
            t0 = time.time(); G = comparison(lots, mes); fsk, llr = link_fs(G); td = time.time() - t0
            t0 = time.time(); g, over = link_genealogy(lots, mes, llr); te = time.time() - t0 + td
            for name, pred, tt in [("Exact key join", a, ta), ("Rule canonicalisation", b, tb),
                                   ("Canonical + edit distance", cz, tc), ("Fellegi-Sunter (EM)", fsk, td),
                                   ("Ours (FS + genealogy constraints)", g, te)]:
                rows.setdefault(name, []).append(list(prf(pred, true)) + [tt])
            for name, mth in [("rev_exact", "exact"), ("rev_canon", "canon"), ("rev_ours", "ours")]:
                rows.setdefault(name, []).append(list(rev_link(mes, mth)) + [0])
        out[str(p)] = {k: np.mean(v, 0).tolist() for k, v in rows.items()}
        out[str(p) + "_sd"] = {k: np.std(v, 0).tolist() for k, v in rows.items()}
        print(p, {k: np.round(np.mean(v, 0), 2).tolist() for k, v in rows.items()}, flush=True)
    json.dump(out, open("results/exp4_linkage.json", "w"), indent=1)
