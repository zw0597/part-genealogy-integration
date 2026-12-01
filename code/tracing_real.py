"""Part T19 of SUPPLEMENT_PROTOCOL_19.md: tracing of injected faults on measured residuals (tablet and CMP records)."""
import os, sys

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import Lasso

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pharma")); sys.path.insert(0, os.path.join(HERE, "cmp"))

CFG = {"tab": dict(W=100, H=100, lo=300, hi=900, inject=("api_lot", "smcc", "lactose", "starch")),
       "cmp": dict(W=200, H=200, lo=900, hi=2000, inject=("dresser", "head", "pad"))}
METHODS = ("twin_bf", "twin_contrast", "raw_bf", "defect_rate", "lasso")


# ----------------------------------------------------------------------------- records
def load(rec):
    if rec == "tab":
        import pharma_release as P
        D = P.load(); n0 = P.N0; Y, MU, SD = [], [], []
        for c in ("imp", "dis"):
            mu, sd = P.ro_channel(D, c, "S"); Y.append(D["y_" + c]); MU.append(mu); SD.append(sd)
        strat = D["strength"]; X = D["X_S"]
        ents = {"api_lot": D["api_batch"], "smcc": D["smcc_batch"], "lactose": D["lactose_batch"], "starch": D["starch_batch"],
                "product": D["code"], "api_code": D["api_code"]}
        lims = []
        for q, c in enumerate(("imp", "dis")):
            lo, hi = P.spec(D, c, 3.0); lims.append((lo, hi))
    else:
        import cmp_release as C
        D = C.load(); n0 = C.N0; mu, sd = C.ro_channel(D); Y, MU, SD = [D["y"]], [mu], [sd]
        strat = D["regime"]; X = D["X"]
        ents = {"dresser": D["dresser"], "head": D["head"], "pad": D["pad"], "chamber": D["chamber"]}
        lo, hi = C.spec(D, 3.0); lims = [(lo, hi)]
    Y, MU, SD = np.column_stack(Y), np.column_stack(MU), np.column_stack(SD)
    N, q = Y.shape; m0, s0 = np.zeros((N, q)), np.ones((N, q))
    for s in np.unique(strat):
        pil = (strat[:n0] == s); al = strat == s
        for j in range(q):
            v = Y[:n0][pil, j] if pil.sum() >= 10 else Y[:n0, j]
            m0[al, j], s0[al, j] = v.mean(), v.std()
    ent_list = []
    for typ, arr in ents.items():
        for k in np.unique(arr):
            ent_list.append((typ, int(k), np.where(arr == k)[0]))
    return dict(Y=Y, MU=MU, SD=SD, m0=m0, s0=s0, X=X, ents=ent_list, n0=n0, N=N, q=q, lims=lims)


# ----------------------------------------------------------------------------- scores
def log_bf(S, n, v0):
    n = np.maximum(n, 0)[..., None]; v1 = v0 + 1.0
    out = -0.5 * np.log((1 + n * v1) / (1 + n * v0)) + 0.5 * S ** 2 * (v1 / (1 + n * v1) - v0 / (1 + n * v0))
    return np.sum(out, -1)


def heterogeneity(ents, R, ref, types, q, min_n=3):
    vs = {}
    for typ in types:
        m, inv = [], []
        for t, k, idx in ents:
            if t != typ: continue
            j = idx[ref[idx]]
            if len(j) >= min_n: m.append(R[j].mean(0)); inv.append(1.0 / len(j))
        vs[typ] = np.maximum(np.var(m, 0) - np.mean(inv), 0) if len(m) >= 2 else np.zeros(q)
    return vs


def score_bf(cand, R, avail, vs):
    out = []
    for typ, k, idx in cand:
        j = idx[avail[idx]]; out.append(float(log_bf(R[j].sum(0)[None], np.array([len(j)]), vs[typ])[0]))
    return np.array(out)


def score_contrast(cand, R, avail, min_c=10):
    N, q = R.shape; idx_av = np.where(avail)[0]; out = []
    for typ, k, idx in cand:
        mem = np.zeros(N, bool); mem[idx] = True; d = idx[avail[idx]]
        t0, t1 = d[0], d[-1]
        c = idx_av[(idx_av >= t0) & (idx_av <= t1)]; c = c[~mem[c]]
        if len(c) < min_c:
            span = t1 - t0 + 1; c = idx_av[(idx_av >= t0 - span) & (idx_av < t0)]; c = c[~mem[c]]
        if len(c) < min_c:
            span = max(t1 - t0 + 1, min_c); c = np.where(~mem & (np.arange(N) < t0) & (np.arange(N) >= t0 - 4 * span))[0]
        if len(c) < 2:
            out.append(-np.inf); continue
        nd, nc = len(d), len(c); neff = nd * nc / (nd + nc); S = neff * (R[d].mean(0) - R[c].mean(0))
        out.append(float(log_bf(S[None], np.array([neff]), np.zeros(q))[0]))
    return np.array(out)


def score_defect(cand, bad, avail):
    p0 = max(bad[avail].mean(), 1e-4); out = []
    for typ, k, idx in cand:
        j = idx[avail[idx]]; x = bad[j].sum()
        out.append(-binom.logsf(x - 1, len(j), p0) if x > 0 else 0.0)
    return np.array(out)


def score_lasso(cand, Z, X, avail):
    idx = np.where(avail)[0]; pos = {v: j for j, v in enumerate(idx)}
    Dm = np.zeros((len(idx), len(cand)))
    for e, (typ, k, mem) in enumerate(cand):
        Dm[[pos[v] for v in mem[avail[mem]]], e] = 1.0
    Xs = X[idx]; Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9); A = np.hstack([Xs, Dm]); sc = np.zeros(len(cand))
    for j in range(Z.shape[1]):
        y = Z[idx, j]; y = (y - y.mean()) / (y.std() + 1e-12)
        sc += np.abs(Lasso(alpha=0.01, max_iter=5000).fit(A, y).coef_[X.shape[1]:])
    return sc


# ----------------------------------------------------------------------------- one window
def window(R0, rec, centre, inj=None, delta=0.0, rng=None):
    """Score all candidates in the evidence window around `centre` (onset); optional injection into entity inj."""
    cf = CFG[rec]; Y = R0["Y"].copy(); N, q = Y.shape
    resid_sd = R0["SD"]
    if inj is not None:
        typ, k, idx = R0["ents"][inj]; on = idx[0]; mem = idx[idx >= on]
        sign = rng.choice([-1.0, 1.0], size=q); Y[mem] += delta * resid_sd[mem] * sign
    R = (Y - R0["MU"]) / resid_sd; Zraw = (Y - R0["m0"]) / R0["s0"]
    a, b = max(R0["n0"], centre - cf["W"]), min(N, centre + cf["H"] + 1)
    avail = np.zeros(N, bool); avail[a:b] = True
    ref = np.zeros(N, bool); ref[R0["n0"]:a] = True
    cand_i = [e for e, (t, k, idx) in enumerate(R0["ents"]) if avail[idx].any()]
    cand = [R0["ents"][e] for e in cand_i]; types = sorted(set(t for t, _, _ in cand))
    bad = np.zeros(N, bool)
    for j, (lo, hi) in enumerate(R0["lims"]):
        bad |= (Y[:, j] < lo) | (Y[:, j] > hi)
    S = {"twin_bf": score_bf(cand, R, avail, heterogeneity(R0["ents"], R, ref, types, q)),
         "twin_contrast": score_contrast(cand, R, avail),
         "raw_bf": score_bf(cand, Zraw, avail, heterogeneity(R0["ents"], Zraw, ref, types, q)),
         "defect_rate": score_defect(cand, bad, avail),
         "lasso": score_lasso(cand, Zraw, R0["X"], avail)}
    out = {"n_cand": len(cand)}
    for m, s in S.items():
        out[m + "_max"] = float(np.max(s))
        if inj is not None:
            t = cand_i.index(inj); st = s[t]; others = np.delete(s, t)
            out[m + "_rank"] = int(1 + np.sum(others >= st))
    return out


def eligible(R0, rec):
    cf = CFG[rec]
    return [e for e, (t, k, idx) in enumerate(R0["ents"]) if t in cf["inject"] and cf["lo"] <= idx[0] <= cf["hi"]]
