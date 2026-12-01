"""Protocol 14 (SUPPLEMENT_PROTOCOL_14.md): release of CMP wafers (PHM 2016 data) with a virtual-metrology
(RO) channel, genealogy-conditioned discrepancy corrections and an adaptively calibrated gate."""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
N0, TUNE_END, DELAY, ALPHA, GAMMA, NW = 400, 900, 10, 0.05, 0.005, 800
C_FA, C_FR, C_H = 50.0, 5.0, 1.5
PROC = ["PRESSURIZED_CHAMBER_PRESSURE", "MAIN_OUTER_AIR_BAG_PRESSURE", "CENTER_AIR_BAG_PRESSURE", "RETAINER_RING_PRESSURE",
        "RIPPLE_AIR_BAG_PRESSURE", "SLURRY_FLOW_LINE_A", "SLURRY_FLOW_LINE_B", "SLURRY_FLOW_LINE_C", "WAFER_ROTATION",
        "STAGE_ROTATION", "HEAD_ROTATION", "EDGE_AIR_BAG_PRESSURE", "DRESSING_WATER_STATUS"]


# ----------------------------------------------------------------------------- data
def instances(v, stage):
    """Consumable instance index from resets of a usage counter, separately per stage."""
    out = np.zeros(len(v), int); nxt = 0
    for st in np.unique(stage):
        idx = np.where(stage == st)[0]; cur = nxt; nxt += 1; out[idx[0]] = cur
        for a, b in zip(idx[:-1], idx[1:]):
            if v[b] < v[a] - max(5.0, 0.2 * abs(v[a])):
                cur = nxt; nxt += 1
            out[b] = cur
    return out


def load():
    T = pd.read_csv(os.path.join(HERE, "cmp_wafers.csv"))
    T = T[T.AVG_REMOVAL_RATE < 300].sort_values("t_start").reset_index(drop=True)
    st = (T.STAGE.values == "B").astype(int)
    D = dict(y=T.AVG_REMOVAL_RATE.values.astype(float), regime=(T.CHAMBER.values > 3.5).astype(int), stage=st,
             chamber=np.clip(np.round(T.CHAMBER.values).astype(int) - 1, 0, 5),
             dresser=instances(T.USAGE_OF_DRESSER.values, st), head=instances(T.USAGE_OF_MEMBRANE.values, st),
             pad=instances(T.USAGE_OF_POLISHING_TABLE.values, st))
    Xp = np.column_stack([T[p + s].values for p in PROC for s in ("_mean", "_max")] + [D["regime"]])
    D["X"] = Xp
    scale = {u: max(T[u].values[:N0].max(), 1e-9) for u in ("USAGE_OF_DRESSER", "USAGE_OF_MEMBRANE", "USAGE_OF_POLISHING_TABLE")}
    D["wear"] = np.column_stack([T[u].values / scale[u] for u in scale])
    D["N"] = len(T)
    return D


def ro_channel(D, seed=0):
    """Virtual-metrology channel trained on the pilot wafers; out-of-fold pilot predictions for warm start."""
    X, y = D["X"], D["y"]; pil = np.arange(N0)
    mu = np.zeros(D["N"]); oof = np.zeros(N0)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(pil):
        g = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed)
        g.fit(X[pil[tr]], y[pil[tr]]); oof[te] = g.predict(X[pil[te]])
    g = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed).fit(X[pil], y[pil])
    mu[:] = g.predict(X); mu[:N0] = oof
    sd = np.zeros(D["N"])
    for r in (0, 1):
        m = D["regime"][:N0] == r
        sd[D["regime"] == r] = np.std(y[:N0][m] - oof[m]) if m.sum() > 5 else np.std(y[:N0] - oof)
    return mu, sd


def spec(D, k):
    lo, hi = np.zeros(D["N"]), np.zeros(D["N"])
    for r in (0, 1):
        v = D["y"][:N0][D["regime"][:N0] == r]; c = np.median(v); h = k * 1.4826 * np.median(np.abs(v - c))
        lo[D["regime"] == r], hi[D["regime"] == r] = c - h, c + h
    return lo, hi


# ----------------------------------------------------------------------------- design and corrections
class Design:
    def __init__(self, D):
        self.D = D; self.blocks = []; o = 4
        for name in ("stage", "chamber", "dresser", "head", "pad"):
            n = int(D[name].max()) + 1; self.blocks.append((name, o, n)); o += n
        self.o_ds = o; self.nd = int(D["dresser"].max()) + 1; self.p = o + self.nd

    def z(self, i):
        D = self.D; z = np.zeros(self.p); z[0] = 1.0; z[1:4] = D["wear"][i]
        for name, o, n in self.blocks:
            z[o + D[name][i]] = 1.0
        z[self.o_ds + D["dresser"][i]] = D["wear"][i, 0]
        return z

    def prior_sd(self):
        s = np.full(self.p, 0.5); s[0] = 1.0; s[1:4] = 1.0
        return s


class Filter:
    """Genealogy-conditioned Kalman filter: random-walk global offset and wear slopes, static entity effects."""
    def __init__(self, des, s0, prior_scale=1.0, q_scale=1.0, var=True):
        self.des = des; self.m = np.zeros(des.p); self.P = np.diag((des.prior_sd() * prior_scale * s0) ** 2)
        self.Q = np.zeros(des.p); self.Q[0] = (0.01 * s0 * q_scale) ** 2; self.Q[1:4] = (0.01 * s0 * q_scale) ** 2
        self.var = var

    def pred(self, i):
        z = self.des.z(i); return z @ self.m, (z @ self.P @ z if self.var else 0.0)

    def update(self, i, r, R):
        z = self.des.z(i); P = self.P + np.diag(self.Q); Pz = P @ z; k = Pz / (z @ Pz + R)
        self.m = self.m + k * (r - z @ self.m); self.P = P - np.outer(k, Pz)


class GlobalKF(Filter):
    def __init__(self, des, s0, q_scale=1.0):
        super().__init__(des, s0, q_scale=q_scale); self.mask = np.zeros(des.p); self.mask[0] = 1.0
        self.P = np.diag(np.where(self.mask > 0, s0 ** 2, 0.0)); self.Q = np.where(self.mask > 0, (0.01 * s0 * q_scale) ** 2, 0.0)

    def pred(self, i):
        return self.m[0], self.P[0, 0]

    def update(self, i, r, R):
        P = self.P[0, 0] + self.Q[0]; k = P / (P + R); self.m[0] += k * (r - self.m[0]); self.P[0, 0] = (1 - k) * P


class EWMA:
    def __init__(self, des, s0, lam_g=0.02, lam_e=0.1):
        self.D = des.D; self.g = 0.0; self.b = {}; self.lg, self.le = lam_g, lam_e

    def keys(self, i):
        return [(n, int(self.D[n][i])) for n in ("stage", "chamber", "dresser", "head", "pad")]

    def pred(self, i):
        return self.g + sum(self.b.get(k, 0.0) for k in self.keys(i)), 0.0

    def update(self, i, r, R):
        e = r - self.pred(i)[0]; self.g += self.lg * e
        for k in self.keys(i):
            self.b[k] = self.b.get(k, 0.0) + self.le * e


class Ridge:
    def __init__(self, des, s0, lam=1.0, var=False, every=50, window=1000):
        self.des = des; self.lam, self.var, self.every, self.window = lam, var, every, window
        self.beta = np.zeros(des.p); self.H = []; self.n_new = 0; self.Ainv = None; self.s2 = s0 ** 2

    def pred(self, i):
        z = self.des.z(i); return z @ self.beta, (float(z @ self.Ainv @ z) * self.s2 if (self.var and self.Ainv is not None) else 0.0)

    def update(self, i, r, R):
        self.H.append((self.des.z(i), r)); self.n_new += 1
        if self.n_new >= self.every or len(self.H) <= self.every:
            h = self.H[-self.window:]; X = np.array([a for a, _ in h]); y = np.array([b for _, b in h])
            pen = np.full(self.des.p, self.lam); pen[:4] = 1e-6; A = X.T @ X + np.diag(pen)
            self.Ainv = np.linalg.inv(A); self.beta = self.Ainv @ X.T @ y; self.s2 = float(np.mean((y - X @ self.beta) ** 2)); self.n_new = 0


class RLS:
    def __init__(self, des, s0, phi=0.995, p0=1.0, var=False):
        self.des = des; self.phi, self.p0, self.var = phi, p0, var
        self.beta = np.zeros(des.p); self.P = np.eye(des.p) * p0; self.s2 = s0 ** 2

    def pred(self, i):
        z = self.des.z(i); return z @ self.beta, (float(z @ self.P @ z) * self.s2 if self.var else 0.0)

    def update(self, i, r, R):
        z = self.des.z(i); Pz = self.P @ z; e = r - z @ self.beta
        self.s2 = self.phi * self.s2 + (1 - self.phi) * e ** 2 / (1 + z @ Pz)
        k = Pz / (self.phi + z @ Pz); self.beta = self.beta + k * e
        P = (self.P - np.outer(k, Pz)) / self.phi; s = np.minimum(1.0, np.sqrt(self.p0 / np.maximum(np.diag(P), 1e-300)))
        self.P = 0.5 * ((P * s[:, None] * s[None, :]) + (P * s[:, None] * s[None, :]).T)


class NoCorr:
    def __init__(self, *a, **k):
        pass

    def pred(self, i):
        return 0.0, 0.0

    def update(self, i, r, R):
        pass


def make(method, des, s0, par):
    if method == "none":
        return NoCorr()
    if method == "global_kf":
        return GlobalKF(des, s0, q_scale=par)
    if method == "ewma":
        return EWMA(des, s0, *par)
    if method in ("ridge", "ridge_var"):
        return Ridge(des, s0, lam=par, var=method == "ridge_var")
    if method in ("rls", "rls_var"):
        return RLS(des, s0, phi=par[0], p0=par[1], var=method == "rls_var")
    if method == "filter":
        return Filter(des, s0, prior_scale=par[0], q_scale=par[1])
    raise ValueError(method)


# ----------------------------------------------------------------------------- release replay
def replay(D, mu0, sd0, method, par, k=3.0, rho=1.0, seed=0, des_cls=None):
    N = D["N"]; y = D["y"]; lo, hi = spec(D, k); des = (des_cls or Design)(D)
    s0 = float(np.sqrt(np.mean(sd0[:N0] ** 2)))
    C = make(method, des, s0, par)
    rng = np.random.default_rng(seed); meas = np.ones(N, bool); meas[N0:] = rng.random(N - N0) < rho
    lam = 1.0; scores = []; a = ALPHA
    mu = np.zeros(N); sd = np.zeros(N); dec = np.empty(N, "<U1"); q_issued = np.zeros(N); lpd = np.full(N, np.nan)
    pending = []
    for i in range(N):
        # deliver feedback that has arrived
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
        if len(scores) >= 20:
            lev = float(np.clip(1 - a, 1e-4, 0.999)); q = float(np.quantile(scores[-NW:], lev))
        else:
            q = 3.0
        q_issued[i] = q
        if i >= N0:
            L, U = mu[i] - q * sd[i], mu[i] + q * sd[i]
            dec[i] = "A" if (L >= lo[i] and U <= hi[i]) else ("R" if (U < lo[i] or L > hi[i]) else "H")
        if meas[i]:
            lpd[i] = -0.5 * ((y[i] - mu[i]) / sd[i]) ** 2 - np.log(sd[i]) - 0.5 * np.log(2 * np.pi)
            pending.append(i)
    good = (y >= lo) & (y <= hi)
    return dict(dec=dec, good=good, mu=mu, sd=sd, q=q_issued, lpd=lpd, meas=meas, y=y)


def metrics(R, a, b):
    d, g = R["dec"][a:b], R["good"][a:b]; n = b - a
    cost_i = C_FA * ((d == "A") & ~g) + C_FR * ((d == "R") & g) + C_H * (d == "H")
    m = R["meas"][a:b]
    mis = float(np.mean((np.abs(R["y"][a:b] - R["mu"][a:b]) / R["sd"][a:b] > R["q"][a:b])[m])) if m.any() else float("nan")
    return dict(n=n, cost=float(cost_i.mean()), FA=int(np.sum((d == "A") & ~g)), FR=int(np.sum((d == "R") & g)),
                hold=100 * float(np.mean(d == "H")), acc=100 * float(np.mean(d == "A")), bad=100 * float(np.mean(~g)),
                miscov=100 * mis, cost_i=cost_i.tolist())


# ----------------------------------------------------------------------------- protocol 16: adaptive-discount filter bank
class DiscFilter(Filter):
    """Filter with component discounting of the entity blocks (diagonal capped at the prior variance)."""
    def __init__(self, des, s0, prior_scale=1.0, q_scale=1.0, delta_e=1.0):
        super().__init__(des, s0, prior_scale=prior_scale, q_scale=q_scale)
        self.cap = np.diag(self.P).copy(); self.f = np.ones(des.p); self.f[4:] = 1.0 / np.sqrt(delta_e); self.de = delta_e

    def _prior(self):
        P = self.P
        if self.de < 1.0:
            P = P * self.f[:, None] * self.f[None, :]
            g = np.minimum(1.0, np.sqrt(self.cap / np.maximum(np.diag(P), 1e-300))); g[:4] = 1.0
            P = P * g[:, None] * g[None, :]
        return P + np.diag(self.Q)

    def pred(self, i):
        z = self.des.z(i); return z @ self.m, z @ self._prior() @ z

    def update(self, i, r, R):
        z = self.des.z(i); P = self._prior(); Pz = P @ z; k = Pz / (z @ Pz + R)
        self.m = self.m + k * (r - z @ self.m); self.P = P - np.outer(k, Pz)


class FilterBank:
    """Online Bayesian model averaging (forgetting 0.99) over prior scales and entity discounts."""
    def __init__(self, des, s0, scales, deltas, q_scale=1.0, lam=0.99):
        self.F = [DiscFilter(des, s0, ps, q_scale, de) for ps in scales for de in deltas]; self.lw = np.zeros(len(self.F)); self.lam = lam

    def pred(self, i):
        w = np.exp(self.lw - self.lw.max()); w /= w.sum(); P = [f.pred(i) for f in self.F]
        m = np.array([p[0] for p in P]); v = np.array([p[1] for p in P]); mu = float(w @ m)
        return mu, float(w @ (v + m ** 2) - mu ** 2)

    def update(self, i, r, R):
        for j, f in enumerate(self.F):
            m, v = f.pred(i); S = v + R
            self.lw[j] = self.lam * self.lw[j] - 0.5 * (np.log(2 * np.pi * S) + (r - m) ** 2 / S)
            f.update(i, r, R)


_make_orig = make


def make(method, des, s0, par):  # noqa: F811
    if method == "adgf":
        scales, deltas = par
        return FilterBank(des, s0, scales, deltas)
    return _make_orig(method, des, s0, par)


# ----------------------------------------------------------------------------- protocol 17: ML baseline
class GBMEnt:
    def __init__(self, des, s0, every=50, window=1000, members=5, seed=0):
        import pandas as pd
        from sklearn.ensemble import GradientBoostingRegressor as G
        D = des.D; T = pd.read_csv(os.path.join(HERE, "cmp_wafers.csv")); T = T[T.AVG_REMOVAL_RATE < 300].sort_values("t_start").reset_index(drop=True)
        U = T[["USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE", "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET"]].values
        self.F = np.column_stack([D["X"], U, D["stage"], D["chamber"], D["dresser"], D["head"], D["pad"]])
        self.G = G; self.every, self.window, self.M = every, window, members; self.rng = np.random.default_rng(seed)
        self.H = []; self.n_new = 0; self.models = None; self.cache = {}

    def _fit(self):
        h = self.H[-self.window:]; idx = np.array([i for i, _ in h]); r = np.array([v for _, v in h]); n = len(idx)
        self.models = []
        for m in range(self.M):
            b = self.rng.integers(0, n, n)
            self.models.append(self.G(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=m).fit(self.F[idx[b]], r[b]))
        self.cache = {}

    def pred(self, i):
        if self.models is None:
            return 0.0, 0.0
        if i not in self.cache:
            p = np.array([m.predict(self.F[i:i + 1])[0] for m in self.models]); self.cache[i] = (float(p.mean()), float(p.var()))
        return self.cache[i]

    def update(self, i, r, R):
        self.H.append((i, float(r))); self.n_new += 1
        if (self.models is None and len(self.H) >= 100) or self.n_new >= self.every:
            self._fit(); self.n_new = 0


_make_p16 = make


def make(method, des, s0, par):  # noqa: F811
    if method == "gbm_ent":
        return GBMEnt(des, s0)
    return _make_p16(method, des, s0, par)
