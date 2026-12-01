"""Protocol 18 (SUPPLEMENT_PROTOCOL_18.md): release of measured pharmaceutical batches (Zagar & Mihelic 2022)
with a virtual-metrology (RO) channel, genealogy-conditioned discrepancy corrections and an adaptively
calibrated gate. Reuses the correction classes of the CMP study (cmp/cmp_release.py)."""
import os, sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cmp"))
import cmp_release as CR  # noqa: E402

N0, TUNE_END, DELAY, ALPHA, GAMMA, NW = 300, 600, 5, 0.05, 0.005, 300
C_FA, C_FR, C_H = CR.C_FA, CR.C_FR, CR.C_H
CHARS = {"imp": ("impurities_total", +1), "dis": ("dissolution_min", -1)}
ENT_ALL = ("api_code", "code", "api_batch", "smcc_batch", "lactose_batch", "starch_batch")
ENT_API = ("api_code", "code", "api_batch")
ENT_EXC = ("api_code", "code", "smcc_batch", "lactose_batch", "starch_batch")
RAW = ("api_", "smcc_", "lactose_", "starch_")
QUAL_P = {"Drug release average (%)", "Drug release min (%)", "Residual solvent", "Total impurities", "Impurity O", "Impurity L"}


def _codes(v):
    u = {}; return np.array([u.setdefault(x, len(u)) for x in v])


def load():
    L = pd.read_csv(os.path.join(HERE, "data", "Laboratory.csv"), sep=None, engine="python")
    P = pd.read_csv(os.path.join(HERE, "data", "Process.csv"), sep=None, engine="python")
    assert (L.batch.values == P.batch.values).all()
    P = P.replace({"yes": 1.0, "no": 0.0})
    num = lambda F: F.apply(lambda c: pd.to_numeric(c.astype(str).str.strip().str.replace(",", "."), errors="coerce") if c.dtype == object or str(c.dtype).startswith("str") else c)
    D = dict(N=len(L), strength=_codes(L.strength.values))
    for e in ENT_ALL:
        D[e] = _codes(L[e].values)
    for c, (col, _) in CHARS.items():
        D["y_" + c] = num(L[[col]])[col].values.astype(float)
    raw = [c for c in L.columns if c.startswith(RAW) and not c.endswith("_batch") and c != "api_code"]
    tbl = [c for c in L.columns if c.startswith("tbl_") and c != "tbl_yield"]
    proc = [c for c in P.columns if c not in QUAL_P and c not in ("batch", "code")]
    S1 = np.eye(4)[D["strength"]]; size = L["size"].values.astype(float)[:, None]
    base = np.column_stack([num(L[tbl]).values, num(P[proc]).values, S1, size]).astype(float)
    full = np.column_stack([num(L[raw]).values.astype(float), base])
    for X in (base, full):
        med = np.nanmedian(X[:N0], axis=0); idx = np.where(np.isnan(X)); X[idx] = med[idx[1]]
    D["X_W"], D["X_S"] = base, full
    D["cols"] = dict(raw=raw, tbl=tbl, proc=proc)
    return D


def ro_channel(D, char, chan, seed=0):
    X, y = D["X_" + chan], D["y_" + char]; pil = np.arange(N0); oof = np.zeros(N0)
    G = lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(pil):
        oof[te] = G().fit(X[pil[tr]], y[pil[tr]]).predict(X[pil[te]])
    mu = G().fit(X[pil], y[pil]).predict(X); mu[:N0] = oof
    sd = np.zeros(D["N"]); pooled = np.std(y[:N0] - oof)
    for s in range(4):
        m = D["strength"][:N0] == s
        sd[D["strength"] == s] = np.std(y[:N0][m] - oof[m]) if m.sum() >= 10 else pooled
    return mu, sd


def spec(D, char, k):
    y = D["y_" + char]; side = CHARS[char][1]; lo, hi = np.full(D["N"], -np.inf), np.full(D["N"], np.inf)
    for s in range(4):
        v = y[:N0][D["strength"][:N0] == s]; c = np.median(v); h = k * 1.4826 * np.median(np.abs(v - c))
        if side > 0:
            hi[D["strength"] == s] = c + h
        else:
            lo[D["strength"] == s] = c - h
    return lo, hi


class Design:
    """Intercept, strength offsets (fixed, drifting like the CMP wear slopes), then entity blocks."""
    def __init__(self, D, ents=ENT_ALL):
        self.D = D; self.ents = ents; self.blocks = []; o = 4
        for name in ents:
            n = int(D[name].max()) + 1; self.blocks.append((name, o, n)); o += n
        self.p = o

    def z(self, i):
        z = np.zeros(self.p); z[0] = 1.0; s = self.D["strength"][i]
        if s > 0:
            z[s] = 1.0
        for name, o, n in self.blocks:
            z[o + self.D[name][i]] = 1.0
        return z

    def prior_sd(self):
        s = np.full(self.p, 0.5); s[:4] = 1.0
        return s


class EWMA(CR.EWMA):
    def __init__(self, des, s0, lam_g=0.02, lam_e=0.1):
        super().__init__(des, s0, lam_g, lam_e); self.ents = des.ents

    def keys(self, i):
        return [(n, int(self.D[n][i])) for n in self.ents]


class GBMEnt(CR.GBMEnt):
    def __init__(self, des, s0, chan="S", every=50, window=1000, members=5, seed=0):
        from sklearn.ensemble import GradientBoostingRegressor as G
        D = des.D; self.F = np.column_stack([D["X_" + chan]] + [D[e] for e in des.ents])
        self.G = G; self.every, self.window, self.M = every, window, members; self.rng = np.random.default_rng(seed)
        self.H = []; self.n_new = 0; self.models = None; self.cache = {}


def make(method, des, s0, par, chan):
    if method == "ewma":
        return EWMA(des, s0, *par)
    if method == "gbm_ent":
        return GBMEnt(des, s0, chan=chan)
    if method in ("filter_api", "filter_exc"):
        return CR.Filter(des, s0, prior_scale=par[0], q_scale=par[1])
    return CR.make(method, des, s0, par)


def replay(D, mu0, sd0, char, chan, method, par, k=3.0, rho=1.0, seed=0):
    N = D["N"]; y = D["y_" + char]; lo, hi = spec(D, char, k)
    des = Design(D, ENT_API if method == "filter_api" else ENT_EXC if method == "filter_exc" else ENT_ALL)
    s0 = float(np.sqrt(np.mean(sd0[:N0] ** 2))); C = make(method, des, s0, par, chan)
    rng = np.random.default_rng(seed); meas = np.ones(N, bool); meas[N0:] = rng.random(N - N0) < rho
    lam = 1.0; scores = []; a = ALPHA
    mu = np.zeros(N); sd = np.zeros(N); dec = np.empty(N, "<U1"); q_issued = np.zeros(N); lpd = np.full(N, np.nan)
    pending = []
    for i in range(N):
        while pending and pending[0] <= i - DELAY:
            j = pending.pop(0)
            s_j = abs(y[j] - mu[j]) / sd[j]
            err = float(s_j > q_issued[j]); a = a + GAMMA * (ALPHA - err) if j >= N0 else a
            scores.append(s_j)
            r = y[j] - mu0[j]; c_j, v_j = C.pred(j)
            zr = (r - c_j) ** 2 / (sd0[j] ** 2 + v_j); lam = float(np.clip(0.99 * lam + 0.01 * zr, 0.25, 9.0))
            C.update(j, r, sd0[j] ** 2)
        c, v = C.pred(i)
        mu[i] = mu0[i] + c; sd[i] = np.sqrt(lam * (sd0[i] ** 2 + v))
        q = float(np.quantile(scores[-NW:], float(np.clip(1 - a, 1e-4, 0.999)))) if len(scores) >= 20 else 3.0
        q_issued[i] = q
        if i >= N0:
            Lo, Up = mu[i] - q * sd[i], mu[i] + q * sd[i]
            dec[i] = "A" if (Lo >= lo[i] and Up <= hi[i]) else ("R" if (Up < lo[i] or Lo > hi[i]) else "H")
        if meas[i]:
            lpd[i] = -0.5 * ((y[i] - mu[i]) / sd[i]) ** 2 - np.log(sd[i]) - 0.5 * np.log(2 * np.pi)
            pending.append(i)
    good = (y >= lo) & (y <= hi)
    return dict(dec=dec, good=good, mu=mu, sd=sd, q=q_issued, lpd=lpd, meas=meas, y=y)


metrics = CR.metrics
