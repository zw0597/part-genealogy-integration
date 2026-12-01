"""Industrial baselines for the plant-RO discrepancy (SUPPLEMENT_PROTOCOL_6.md).

ThreadedEWMA : run-to-run style correction, a global offset plus additive offsets per tool, lot,
               lathe and lubricant batch, each updated by an EWMA (LMS) step on the prediction error
               of every arriving gauged residual (Del Castillo & Hurwitz 1997; Firth et al. 2006).
RidgeEffects : periodically refitted additive effects model (intercept, tool-wear slope and
               lot/tool/lathe/lubricant indicators with a ridge penalty on the indicators, i.e. a
               Gaussian random-effects model with fixed variance ratio), refitted every `every`
               arrived residuals on the most recent `window` residuals.
Both predict the plant-RO residual y - f_R of a part from its genealogy context."""
import numpy as np


class ThreadedEWMA:
    def __init__(self, L, lam_g=0.02, lam_e=0.1):
        self.L, self.lg, self.le = L, lam_g, lam_e
        self.g = np.zeros(3)
        self.b = {t: {} for t in ("tool", "lot", "lathe", "lub")}

    def _keys(self, i):
        L = self.L
        return (("tool", int(L["tool"][i])), ("lot", int(L["lot"][i])), ("lathe", int(L["lathe"][i])),
                ("lub", int(L["lub"][i])))

    def pred(self, i):
        return self.g + sum(self.b[t].get(k, np.zeros(3)) for t, k in self._keys(i))

    def update(self, i, r):
        e = r - self.pred(i)
        self.g = self.g + self.lg * e
        for t, k in self._keys(i):
            self.b[t][k] = self.b[t].get(k, np.zeros(3)) + self.le * e


class RidgeEffects:
    def __init__(self, L, lam=10.0, every=200, window=3000):
        self.L, self.lam, self.every, self.window = L, lam, every, window
        self.cols = {}
        for t in ("tool", "lot", "lathe", "lub"):
            for k in np.unique(L[t]):
                self.cols[(t, int(k))] = 2 + len(self.cols)
        self.p = 2 + len(self.cols)
        self.beta = np.zeros((self.p, 3)); self.hist = []; self.n_new = 0

    def _x(self, i):
        L = self.L; x = np.zeros(self.p); x[0] = 1.0; x[1] = L["Xrec"][i, 9]
        for t in ("tool", "lot", "lathe", "lub"):
            x[self.cols[(t, int(L[t][i]))]] = 1.0
        return x

    def pred(self, i):
        return self._x(i) @ self.beta

    def update(self, i, r):
        self.hist.append((i, np.asarray(r, float))); self.n_new += 1
        if self.n_new >= self.every or len(self.hist) <= self.every:
            self.refit()

    def refit(self):
        h = self.hist[-self.window:]
        X = np.array([self._x(i) for i, _ in h]); R = np.array([r for _, r in h])
        P = np.full(self.p, self.lam); P[:2] = 1e-6
        A = X.T @ X + np.diag(P)
        self.beta = np.linalg.solve(A, X.T @ R); self.n_new = 0


def make(kind, L, **kw):
    return {"ewma": ThreadedEWMA, "ridge": RidgeEffects}[kind](L, **kw)


# ----------------------------------------------------------------------------- protocol 8: same design as the filter
def _design(L):
    """Regressors of the filter's discrepancy model: intercept, global wear slope, per-tool wear slopes,
    lathe, lot and lubricant indicators (DecompKF.z_delta with context)."""
    tools = {int(k): j for j, k in enumerate(np.unique(L["tool"]))}
    blocks = [("lathe", {int(k): j for j, k in enumerate(np.unique(L["lathe"]))}),
              ("lot", {int(k): j for j, k in enumerate(np.unique(L["lot"]))}),
              ("lub", {int(k): j for j, k in enumerate(np.unique(L["lub"]))})]
    off = [2 + len(tools)]
    for _, m in blocks:
        off.append(off[-1] + len(m))
    p = off[-1]

    def x(i):
        z = np.zeros(p); w = float(L["Xrec"][i, 9]); z[0] = 1.0; z[1] = w
        z[2 + tools[int(L["tool"][i])]] = w
        for (t, m), o in zip(blocks, off[:-1]):
            z[o + m[int(L[t][i])]] = 1.0
        return z
    return x, p


class SameDesignRidge:
    """Periodically refitted ridge (Gaussian random effects with a fixed variance ratio) on the filter's own
    regressors, including per-tool wear slopes; no penalty on intercept and global slope."""
    def __init__(self, L, lam=10.0, every=200, window=3000):
        self.x, self.p = _design(L); self.lam, self.every, self.window = lam, every, window
        self.beta = np.zeros((self.p, 3)); self.hist = []; self.n_new = 0

    def pred(self, i):
        return self.x(i) @ self.beta

    def update(self, i, r):
        self.hist.append((self.x(i), np.asarray(r, float))); self.n_new += 1
        if self.n_new >= self.every or len(self.hist) <= self.every:
            h = self.hist[-self.window:]
            X = np.array([a for a, _ in h]); R = np.array([b for _, b in h])
            P = np.full(self.p, self.lam); P[:2] = 1e-6
            A = X.T @ X + np.diag(P)
            self.beta = np.linalg.solve(A, X.T @ R); self.n_new = 0
            self.Ainv = np.linalg.inv(A); self.s2 = np.mean((R - X @ self.beta) ** 2, 0)

    def pred_var(self, i):
        """Predictive variance of the correction (protocol 11): x' A^-1 x times the residual variance."""
        if not hasattr(self, "Ainv"):
            return np.zeros(3)
        x = self.x(i); return float(x @ self.Ainv @ x) * self.s2


class ForgettingRLS:
    """Recursive least squares with exponential forgetting on the filter's regressors (adaptive run-to-run
    regression). Prior covariance p0 (relative to the noise variance); forgetting phi; the diagonal of the
    covariance is capped at p0 to prevent wind-up of entities that are not observed."""
    def __init__(self, L, phi=0.998, p0=10.0):
        self.x, self.p = _design(L); self.phi, self.p0 = phi, p0
        self.beta = np.zeros((self.p, 3)); self.P = np.eye(self.p) * p0

    def pred(self, i):
        return self.x(i) @ self.beta

    def pred_var(self, i):
        """Predictive variance of the correction (protocol 11): x' P x times the running innovation variance."""
        x = self.x(i); s2 = getattr(self, "s2", None)
        return np.zeros(3) if s2 is None else float(x @ self.P @ x) * s2

    def update(self, i, r):
        x = self.x(i); Px = self.P @ x
        e = np.asarray(r, float) - x @ self.beta; v = e ** 2 / (1 + x @ Px)          # innovation, scaled
        self.s2 = v if not hasattr(self, "s2") else self.phi * self.s2 + (1 - self.phi) * v
        k = Px / (self.phi + x @ Px)
        self.beta = self.beta + np.outer(k, np.asarray(r, float) - x @ self.beta)
        P = (self.P - np.outer(k, Px)) / self.phi
        s = np.minimum(1.0, np.sqrt(self.p0 / np.maximum(np.diag(P), 1e-300)))
        self.P = 0.5 * ((P * s[:, None] * s[None, :]) + (P * s[:, None] * s[None, :]).T)


def make(kind, L, **kw):      # noqa: F811  (extends the protocol-6 factory)
    if kind == "adgf":
        import adgf
        return adgf.ADGFSpinning(L, **kw)
    return {"ewma": ThreadedEWMA, "ridge": RidgeEffects, "ridge_slope": SameDesignRidge, "rls": ForgettingRLS}[kind](L, **kw)


# ----------------------------------------------------------------------------- protocol 17: machine-learning baseline
class GBMEntity:
    """Bagged gradient-boosted residual model on the recorded inputs (incl. wear) and one-hot genealogy context
    (tool, lot, lathe, lubricant batch); 5 bootstrap members (200 trees, depth 3, learning rate 0.05, subsample 0.8),
    refitted every `every` residuals on the last `window`; mean and between-member variance of the correction."""
    def __init__(self, L, every=200, window=3000, members=5, seed=0):
        from sklearn.ensemble import GradientBoostingRegressor
        self.L = L; self.every, self.window, self.M = every, window, members; self.rng = np.random.default_rng(seed)
        oh = [np.eye(int(L[t].max()) + 1)[L[t].astype(int)] for t in ("tool", "lot", "lathe", "lub")]
        self.F = np.hstack([L["Xrec"]] + oh); self.H = []; self.n_new = 0; self.models = None
        self.GBR = GradientBoostingRegressor

    def _fit(self):
        h = self.H[-self.window:]; idx = np.array([i for i, _ in h]); R = np.array([r for _, r in h]); n = len(idx)
        self.models = []
        for m in range(self.M):
            b = self.rng.integers(0, n, n)
            self.models.append([self.GBR(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=m)
                                .fit(self.F[idx[b]], R[b, q]) for q in range(R.shape[1])])
        self.cache = {}

    def _pred_all(self, i):
        if self.models is None:
            return np.zeros((1, 3))
        if i not in self.cache:
            self.cache[i] = np.array([[mq.predict(self.F[i:i + 1])[0] for mq in m] for m in self.models])
        return self.cache[i]

    def pred(self, i):
        return self._pred_all(i).mean(0)

    def pred_var(self, i):
        return self._pred_all(i).var(0)

    def update(self, i, r):
        self.H.append((i, np.asarray(r, float))); self.n_new += 1
        if (self.models is None and len(self.H) >= 100) or self.n_new >= self.every:
            self._fit(); self.n_new = 0


_make_p16 = make


def make(kind, L, **kw):  # noqa: F811
    if kind == "gbm_ent":
        return GBMEntity(L, **kw)
    return _make_p16(kind, L, **kw)
