"""Dual-channel twin operations on the simulated line.
RO channel: POD-GP field model (QoIs by Monte-Carlo through the quality functional).
HF channel: exact HF solve, FIFO queue with M servers and a release deadline.
Residual backfeeding: decomposed Kalman filter that separates the plant-HF
discrepancy delta (genealogy-contextual) from the HF-RO error epsilon, plus
RO refresh with escalated HF snapshots and adaptive conformal calibration."""
import numpy as np, pickle, warnings, copy
from scipy.stats import norm
from heapq import heappop, heappush
from observable_queue import SolverQueue
import hf_model as hm, rom, line_sim
warnings.filterwarnings("ignore")

SPEC_LO = np.array([hm.LSL_H, hm.LSL_PHI, -np.inf])
SPEC_HI = np.array([np.inf, np.inf, hm.USL_U])
C_FA, C_FR, C_H, C_HF = 50.0, 5.0, 1.5, 0.3
MEAS_SD = line_sim.MEAS_SD
EXTRA_U = line_sim.twin_extra_U()


def load_line(path="data/line_base.pkl"):
    return pickle.load(open(path, "rb"))


class ROChannel:
    """POD-GP reduced-order channel with field output."""
    def __init__(self, ntrain=200, kind="podgp", seed=0):
        D = np.load("data/hf_data.npz")
        self.X, self.h, self.e, self.s = (D["train_" + k][:ntrain].copy() for k in ("X", "h", "e", "sr"))
        self.kind = kind
        if kind == "podgp":
            self.m = rom.PODGP(nmc=48, seed=seed).fit(self.X, self.h, self.e, self.s)
        elif kind == "qoigp":
            self.m = rom.QoIGP().fit(self.X, self.h, self.e, self.s)
        elif kind == "podmlp":
            self.m = rom.PODMLP().fit(self.X, self.h, self.e, self.s)

    def predict(self, X, chunk=300):
        mu, sd = [], []
        for c in range(0, len(X), chunk):
            a, b = self.m.predict_qoi(X[c:c + chunk]); mu.append(a); sd.append(b)
        mu, sd = np.vstack(mu), np.vstack(sd)
        U0 = mu[:, 2].copy()
        mu[:, 2] = np.sqrt(U0 ** 2 + EXTRA_U ** 2)
        sd[:, 2] = sd[:, 2] * U0 / mu[:, 2]
        return mu, sd

    def refit(self, Xa, Ya_hf, Ya_ro_base, kernels=None, var_mode="min"):
        """RO refresh: GP correction of the base RO model trained on escalated
        parts (virtual-virtual residuals f_H - f_R,base), hyper-parameters re-estimated."""
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
        r = copy.copy(self)
        r.var_mode = var_mode
        D = Ya_hf - Ya_ro_base
        r.corr = []
        for k in range(3):
            sc = D[:, k].std() + 1e-12
            ker = C(1.0) * Matern(length_scale=np.ones(Xa.shape[1]), length_scale_bounds=(5e-2, 1e2), nu=2.5) \
                + WhiteKernel(0.1, (1e-6, 1.0))
            optimizer = "fmin_l_bfgs_b" if kernels is None else None
            gp = GaussianProcessRegressor(
                ker if kernels is None else kernels[k], optimizer=optimizer,
                normalize_y=False, random_state=k).fit(rom.xnorm(Xa), D[:, k] / sc)
            r.corr.append((gp, sc))
        return r

    def predict_corrected(self, X, mu0, sd0):
        if not getattr(self, "corr", None):
            return mu0, sd0
        mu, sd = mu0.copy(), sd0.copy()
        for k, (gp, sc) in enumerate(self.corr):
            a, b = gp.predict(rom.xnorm(X), return_std=True)
            mu[:, k] += a * sc
            mode = getattr(self, "var_mode", "min")
            if mode == "post":                    # posterior s.d. of f_H = f_R + Delta (protocol 5)
                sd[:, k] = b * sc
            elif mode == "add":                   # conservative: RO s.d. and correction s.d. added in quadrature
                sd[:, k] = np.sqrt(sd0[:, k] ** 2 + (b * sc) ** 2)
            else:                                 # original rule
                sd[:, k] = np.minimum(sd0[:, k], b * sc)
        return mu, sd


class DecompKF:
    """Per QoI k, state theta_k = [g, a, a_tool(1..nt), c_lathe(1..nj), b_lot(1..nl), u_lub(1..nb), eps].
    delta(z) = g + (a + a_tool) w + c_lathe + b_lot + u_lub   (plant-HF discrepancy, genealogy context)
    eps      = HF-RO systematic error.
    Observations: y - f_RO = delta + eps + v ; y - f_HF = delta + v ; f_HF - f_RO = eps + u."""
    def __init__(self, sizes, prior, q, context=True, decompose=True):
        self.nt, self.nj, self.nl, self.nb = sizes
        self.context, self.decompose = context, decompose
        self.o_t = 2; self.o_j = self.o_t + self.nt; self.o_l = self.o_j + self.nj
        self.o_b = self.o_l + self.nl; self.ie = self.o_b + self.nb; self.d = self.ie + 1
        P0 = np.zeros(self.d)
        P0[0] = prior["g"] ** 2; P0[1] = prior["w"] ** 2; P0[self.o_t:self.o_j] = prior["tool"] ** 2
        P0[self.o_j:self.o_l] = prior["lathe"] ** 2; P0[self.o_l:self.o_b] = prior["lot"] ** 2
        P0[self.o_b:self.ie] = prior["lub"] ** 2; P0[self.ie] = prior["eps"] ** 2
        sc = np.array(prior["scale"]) ** 2
        self.mu = np.zeros((3, self.d))
        self.P = np.stack([np.diag(P0 * s) for s in sc])
        self.Q = np.zeros(self.d); self.Q[0] = q["g"] ** 2; self.Q[1] = q["w"] ** 2; self.Q[self.ie] = q["eps"] ** 2
        self.sc = sc; self.P0 = P0

    def z_delta(self, ctx, global_only=False):
        tool, w, lathe, lot, lub = ctx
        z = np.zeros(self.d); z[0] = 1.0
        if self.context:
            z[1] = w
            if not global_only:
                z[self.o_t + tool] = w; z[self.o_j + lathe] = 1.0
                z[self.o_l + lot] = 1.0; z[self.o_b + lub] = 1.0
        return z

    def z_eps(self):
        z = np.zeros(self.d)
        if self.decompose: z[self.ie] = 1.0
        return z

    def pred(self, z):
        return self.mu @ z, np.einsum("i,kij,j->k", z, self.P, z)

    def update(self, z, r, R):
        for k in range(3):
            P = self.P[k]
            if getattr(self, "delta_e", 1.0) < 1.0:          # protocol 16: component discounting of the entity blocks
                f = np.ones(self.d); f[self.o_t:self.ie] = 1.0 / np.sqrt(self.delta_e)
                P = P * f[:, None] * f[None, :]
                cap = self.P0 * self.sc[k]; g = np.minimum(1.0, np.sqrt(cap / np.maximum(np.diag(P), 1e-300)))
                g[:self.o_t] = 1.0; g[self.ie] = 1.0
                P = P * g[:, None] * g[None, :]
            P = P + np.diag(self.Q * self.sc[k])
            S = z @ P @ z + R[k]
            K = P @ z / S
            self.mu[k] = self.mu[k] + K * (r[k] - self.mu[k] @ z)
            self.P[k] = P - np.outer(K, z @ P)

    def reset_eps(self, mean, var):
        """After an RO refresh the HF-RO bias of the refreshed channel is re-initialised from the
        refresh buffer itself (mean and variance of f_H - f_R,refreshed), with cross-covariances cleared."""
        for k in range(3):
            self.mu[k][self.ie] = mean[k]
            self.P[k][self.ie, :] = 0.0; self.P[k][:, self.ie] = 0.0
            self.P[k][self.ie, self.ie] = var[k]

    def inflate_eps(self, f=4.0):
        for k in range(3):
            self.P[k][self.ie, self.ie] *= f


class BankKF:
    """Protocol 16: adaptive-discount genealogy filter. A bank of decomposed filters that differ in their prior scale
    and in the discount factor of the entity blocks is combined per characteristic by online Bayesian model averaging
    with forgetting weights on the predictive log density of each assimilated observation."""
    SCALES = (0.5, 0.71, 1.0)      # frozen after development on seeds 11-14 (protocol 16)
    DELTAS = (1.0, 0.999)
    LAMBDA_W = 0.99

    def __init__(self, sizes, prior, q, context=True, decompose=True):
        self.members = []
        for ps in self.SCALES:
            pr = {k: (v if k == "scale" else v * ps) for k, v in prior.items()}
            for de in self.DELTAS:
                f = DecompKF(sizes, pr, q, context=context, decompose=decompose); f.delta_e = de; self.members.append(f)
        f0 = self.members[0]
        for a in ("nt", "nj", "nl", "nb", "context", "decompose", "o_t", "o_j", "o_l", "o_b", "ie", "d", "sc"):
            setattr(self, a, getattr(f0, a))
        self.logw = np.zeros((len(self.members), 3)); self._mom = None

    def z_delta(self, ctx, global_only=False):
        return self.members[0].z_delta(ctx, global_only)

    def z_eps(self):
        return self.members[0].z_eps()

    def w(self):
        w = np.exp(self.logw - self.logw.max(0)); return w / w.sum(0)

    def pred(self, z):
        ms = np.array([f.mu @ z for f in self.members]); vs = np.array([np.einsum("i,kij,j->k", z, f.P, z) for f in self.members])
        w = self.w(); m = (w * ms).sum(0)
        return m, (w * (vs + ms ** 2)).sum(0) - m ** 2

    def update(self, z, r, R):
        for j, f in enumerate(self.members):
            m = f.mu @ z; v = np.einsum("i,kij,j->k", z, f.P, z) + np.asarray(R)
            self.logw[j] = self.LAMBDA_W * self.logw[j] - 0.5 * (np.log(2 * np.pi * v) + (np.asarray(r) - m) ** 2 / v)
            f.update(z, r, R)
        self._mom = None

    def _moments(self):
        if self._mom is None:
            w = self.w(); mu = np.einsum("jk,jkd->kd", w, np.array([f.mu for f in self.members]))
            P = np.zeros_like(self.members[0].P)
            for j, f in enumerate(self.members):
                for k in range(3):
                    P[k] += w[j, k] * (f.P[k] + np.outer(f.mu[k], f.mu[k]))
            for k in range(3):
                P[k] -= np.outer(mu[k], mu[k])
            self._mom = (mu, P)
        return self._mom

    @property
    def mu(self):
        return self._moments()[0]

    @property
    def P(self):
        return self._moments()[1]

    def reset_eps(self, mean, var):
        for f in self.members:
            f.reset_eps(mean, var)
        self._mom = None

    def inflate_eps(self, f=4.0):
        for m in self.members:
            m.inflate_eps(f)
        self._mom = None


class ACI:
    """Adaptive conformal inference (Gibbs & Candes, 2021) on normalised max-scores."""
    def __init__(self, alpha, gamma=0.005, window=800, init=None, adaptive=True):
        self.alpha = self.at = alpha; self.gamma, self.window, self.adaptive = gamma, window, adaptive
        self.scores = list(init) if init is not None else []
        self.trace = []

    def q(self):
        s = np.asarray(self.scores[-self.window:])
        if len(s) < 20: return 3.0
        a = np.clip(self.at, 1e-4, 0.999)
        lev = min(1.0, np.ceil((len(s) + 1) * (1 - a)) / len(s))
        return float(np.quantile(s, lev))

    def update(self, score, q_used):
        err = float(score > q_used)
        if self.adaptive: self.at += self.gamma * (self.alpha - err)
        self.scores.append(score); self.trace.append(self.at)
        return err


def gate(mu, sd, q):
    lo, hi = mu - q * sd, mu + q * sd
    if np.all((lo >= SPEC_LO) & (hi <= SPEC_HI)): return "A"
    if np.any((hi < SPEC_LO) | (lo > SPEC_HI)): return "R"
    return "?"


def gate_bayes(mu, sd):
    """Bayes-risk three-way decision from the predictive distribution (protocol 6 baseline)."""
    p = p_conform(mu, sd)
    e = {"A": C_FA * (1 - p), "R": C_FR * p, "?": C_H}
    return min(e, key=e.get)


def p_conform(mu, sd):
    p = 1.0
    for k in range(3):
        if np.isfinite(SPEC_LO[k]): p *= norm.cdf((mu[k] - SPEC_LO[k]) / sd[k])
        if np.isfinite(SPEC_HI[k]): p *= norm.cdf((SPEC_HI[k] - mu[k]) / sd[k])
    return p


def p_decisive(m_hf, s_hf, half):
    """P(HF interval decisive) when the HF output is predicted ~ N(m_hf, s_hf^2)
    and the HF-channel interval half-width is `half` (per QoI)."""
    pa, pnone = 1.0, 1.0
    for k in range(3):
        s = max(s_hf[k], 1e-9)
        if np.isfinite(SPEC_LO[k]):
            pa *= norm.cdf((m_hf[k] - half[k] - SPEC_LO[k]) / s)
            pnone *= norm.cdf((m_hf[k] + half[k] - SPEC_LO[k]) / s)
        if np.isfinite(SPEC_HI[k]):
            pa *= norm.cdf((SPEC_HI[k] - half[k] - m_hf[k]) / s)
            pnone *= norm.cdf((SPEC_HI[k] + half[k] - m_hf[k]) / s)
    return float(np.clip(pa + (1 - pnone), 0, 1))


def p_decisive_split(m_hf, s_hf, half):
    pa, pnone = 1.0, 1.0
    for k in range(3):
        s = max(s_hf[k], 1e-9)
        if np.isfinite(SPEC_LO[k]):
            pa *= norm.cdf((m_hf[k] - half[k] - SPEC_LO[k]) / s)
            pnone *= norm.cdf((m_hf[k] + half[k] - SPEC_LO[k]) / s)
        if np.isfinite(SPEC_HI[k]):
            pa *= norm.cdf((SPEC_HI[k] - half[k] - m_hf[k]) / s)
            pnone *= norm.cdf((SPEC_HI[k] + half[k] - m_hf[k]) / s)
    return float(np.clip(pa, 0, 1)), float(np.clip(1 - pnone, 0, 1))


DEFAULT = dict(alpha=0.05, rho_m=0.20, delay=40, budget=0.10, S_mean=60.0, S_cv=0.30, M=1,
               deadline=150.0, eta=0.05, policy="voi", context=True, decompose=True, aci=True,
               kf=True, refresh=True, refresh_every=1000, n_commission=300, seed=11,
               hf_sd_frac=0.10, static_cal=False)

PRIOR = dict(g=1.0, w=1.0, tool=0.5, lathe=0.5, lot=0.7, lub=0.4, eps=1.0, scale=[0.012, 0.0025, 0.5])
QN = dict(g=0.01, w=0.01, eps=0.005)


def _prior(c):
    """Prior standard deviations of the filter; protocol 12 scales all of them by prior_scale (default 1)."""
    ps = c.get("prior_scale", 1.0)
    return {k: (v if k == "scale" else v * ps) for k, v in PRIOR.items()}


def run_gate(L, ro, ro_pred=None, cfg=None):
    c = dict(DEFAULT); c.update(cfg or {})
    if c.get("alpha_cost"):                       # cost-derived level: alpha/2 = c_H / c_FA (protocol 6)
        c["alpha"] = float(np.clip(2 * C_H / C_FA, 0.01, 0.30))
    if c.get("corr"):
        c["kf"] = False
    G = (lambda m_, s_, q_: gate_bayes(m_, s_)) if c.get("gate_mode") == "bayes" else gate
    corr_box = [None]
    rng = np.random.default_rng(c["seed"])
    N = len(L["i"]); nl = len(L["lots"]); n0 = c["n_commission"]
    sizes = (len(L["tools"]), 2, nl, int(L["lub"].max()) + 1)
    ctx = lambda i: (int(L["tool"][i]), float(Xr[i, 9]), int(L["lathe"][i]), int(L["lot"][i]), int(L["lub"][i]))
    Xr, Yhf, Y = L["Xrec"], L["Yhf"], L["Yplant"]
    good = hm.conform(Y)                      # conformity as judged by the reference gauge
    ro_mu, ro_sd = (ro.predict(Xr) if ro_pred is None else (ro_pred[0].copy(), ro_pred[1].copy()))
    meas = rng.random(N) < c["rho_m"]; meas[:n0] = True
    audit = rng.random(N) < c.get("audit", 0.005)
    lns = np.log(1 + c["S_cv"] ** 2)
    S_draw = c["S_mean"] * rng.lognormal(-0.5 * lns, np.sqrt(lns), N)
    kf = (BankKF if c.get("kf_bank") else DecompKF)(sizes, _prior(c), {k_: v_ * c.get("q_scale", 1.0) for k_, v_ in QN.items()}, context=c["context"], decompose=c["decompose"])
    causal = c.get("observable_events", False)
    sig_hf_floor = lambda i: c["hf_sd_frac"] * ro_sd[i]

    def predictive(i, include_hf=True):
        zd = kf.z_delta(ctx(i))
        ze = kf.z_eps()
        if c["kf"]:
            md, vd = kf.pred(zd); me, ve = kf.pred(zd + ze)
            if c.get("no_state_var"):            # protocol 12 ablation: point correction only
                vd = ve = np.zeros(3)
        elif corr_box[0] is not None:
            me = md = corr_box[0].pred(i)
            ve = vd = corr_box[0].pred_var(i) if c.get("corr_var") and hasattr(corr_box[0], "pred_var") else np.zeros(3)
        else:
            md = vd = me = ve = np.zeros(3)
        mu_ro = ro_mu[i] + me
        sd_ro = np.sqrt((ro_sd[i] ** 2 + ve + MEAS_SD ** 2 + tau2) * kap[0])
        mu_hf = Yhf[i] + md if include_hf else md
        sd_hf = np.sqrt((vd + MEAS_SD ** 2 + tau2 + sig_hf_floor(i) ** 2) * kap[1])
        return zd, ze, mu_ro, sd_ro, mu_hf, sd_hf

    # commissioning (HF + full measurement)
    tau2 = np.zeros(3); kap = np.ones((2, 3)); use_kap = c.get("scale_cal", True)
    for i in range(n0):
        zd, ze, mr, sr, mh, sh = predictive(i)
        if c["kf"]:
            kf.update(zd, Y[i] - Yhf[i], MEAS_SD ** 2 + tau2)
            kf.update(ze, Yhf[i] - ro_mu[i], ro_sd[i] ** 2)
    r0 = np.array([Y[i] - Yhf[i] - (kf.pred(kf.z_delta(ctx(i)))[0] if c["kf"] else 0)
                   for i in range(n0)])
    tau2 = np.maximum(r0.var(0) - MEAS_SD ** 2, (0.25 * MEAS_SD) ** 2) if c.get("tau", True) else np.zeros(3)
    kf = (BankKF if c.get("kf_bank") else DecompKF)(sizes, _prior(c), {k_: v_ * c.get("q_scale", 1.0) for k_, v_ in QN.items()}, context=c["context"], decompose=c["decompose"])
    s_ro, s_hf = [], []
    cache_pred = {}
    for i in range(n0):
        zd, ze, mr, sr, mh, sh = predictive(i)
        cache_pred[i] = (zd, ze, mr, sr, mh, sh)
        s_ro.append(np.max(np.abs(Y[i] - mr) / sr)); s_hf.append(np.max(np.abs(Y[i] - mh) / sh))
        if c["kf"]:
            kf.update(zd, Y[i] - Yhf[i], MEAS_SD ** 2 + tau2)
            kf.update(ze, Yhf[i] - ro_mu[i], ro_sd[i] ** 2)
    if c.get("corr"):
        import baselines_corr
        corr_box[0] = baselines_corr.make(c["corr"], L, **c.get("corr_kw", {}))
        for i in range(n0):
            corr_box[0].update(i, Y[i] - ro_mu[i])
    nb = c.get("burn", 100)
    nbin = c.get("strata", 1)
    u0 = np.max(ro_sd[:n0] / np.median(ro_sd[:n0], 0), 1)
    edges = np.quantile(u0[nb:], np.linspace(0, 1, nbin + 1)[1:-1]) if nbin > 1 else np.array([])
    strat = lambda i: int(np.searchsorted(edges, np.max(ro_sd[i] / np.median(ro_sd[:n0], 0))))
    if c.get("strat_margin"):
        # Mondrian strata by the standardised distance of the RO prediction to the nearest limit (protocol 5)
        m_edges = np.array(c.get("margin_edges", (2.0, 4.0))); nbin = len(m_edges) + 1
        def margin_bin(mr_, sr_):
            dd = np.concatenate([(mr_ - SPEC_LO)[np.isfinite(SPEC_LO)] / sr_[np.isfinite(SPEC_LO)],
                                 (SPEC_HI - mr_)[np.isfinite(SPEC_HI)] / sr_[np.isfinite(SPEC_HI)]])
            return int(np.searchsorted(m_edges, np.min(dd)))
        s_ro = np.array(s_ro); bins0 = np.array([margin_bin(cache_pred[i][2], cache_pred[i][3]) for i in range(n0)])
    else:
        s_ro = np.array(s_ro); bins0 = np.array([strat(i) for i in range(n0)])
    aci_ros = [ACI(c["alpha"] / 2, init=s_ro[nb:][bins0[nb:] == g], adaptive=c["aci"]) for g in range(nbin)]
    aci_ro = aci_ros[0]
    if c.get("sel_cal", False):
        # selection-matched calibration of the HF channel: use the commissioning parts that the
        # RO gate would have found ambiguous (the population that is actually escalated)
        q0 = np.quantile(s_ro[nb:], 1 - c["alpha"] / 2)
        amb = []
        for i in range(nb, n0):
            zd_, ze_, mr_, sr_, mh_, sh_ = cache_pred[i]
            dist = np.min(np.concatenate([np.abs(mr_ - SPEC_LO)[np.isfinite(SPEC_LO)] / sr_[np.isfinite(SPEC_LO)],
                                          np.abs(SPEC_HI - mr_)[np.isfinite(SPEC_HI)] / sr_[np.isfinite(SPEC_HI)]]))
            amb.append(dist / q0)
        amb = np.array(amb); order = np.argsort(amb)
        nsel = max(int(np.sum(amb <= 1.0)), c.get("sel_min", 60))
        init_hf = np.array(s_hf[nb:])[order[:nsel]]
        aci_hf = ACI(c["alpha"] / 2, init=init_hf, adaptive=c["aci"], window=c.get("sel_window", 300))
    else:
        aci_hf = ACI(c["alpha"] / 2, init=s_hf[nb:], adaptive=c["aci"])
    def cascade_features(mr, sr, sh, qr, qh, model_sd):
        margin = np.where(np.isfinite(SPEC_LO), mr - SPEC_LO, SPEC_HI - mr)
        return np.r_[margin / sr, np.log(sr), np.log(sh), np.log(model_sd), qr, qh]

    learned_scores = []
    if c["policy"] == "matched_learned":
        from sklearn.ensemble import GradientBoostingRegressor

        qr_initial, qh_initial = aci_ros[0].q(), aci_hf.q()
        train_x, train_y = [], []
        for j in range(nb, n0):
            _, _, mr0, sr0, mh0, sh0 = cache_pred[j]
            d0 = gate(mh0, sh0, qh_initial)
            benefit = {"A": C_H - C_FA * (not good[j]),
                       "R": C_H - C_FR * good[j], "?": 0.0}[d0]
            train_x.append(cascade_features(mr0, sr0, sh0, qr_initial, qh_initial, ro_sd[j]))
            train_y.append(benefit)
        learner = GradientBoostingRegressor(n_estimators=60, max_depth=2, min_samples_leaf=10,
                                           loss="squared_error", random_state=0)
        learner.fit(train_x, train_y)
        learned_scores = list(learner.predict(train_x))
    if c["static_cal"]:
        for a_ in aci_ros + [aci_hf]: a_.window = 10 ** 9
    lam = c.get("lam0", 0.5 * C_H); free = np.zeros(c["M"])
    pend = []
    matched_uniforms = np.random.default_rng(c["seed"] + 10000).random(N)
    discretionary_calls = 0
    O = dict(dec=np.full(N, "-", dtype="<U1"), chan=np.zeros(N, int), esc=np.zeros(N, bool),
             miss=np.zeros(N, bool), lat=np.zeros(N), mu=np.zeros((N, 3)), sd=np.zeros((N, 3)),
             q=np.zeros(N), err=np.full(N, np.nan), wait=np.zeros(N), rg=np.full((N, 3), np.nan),
             mu_ro=np.zeros((N, 3)), sd_ro=np.zeros((N, 3)), lam=np.zeros(N), score=np.zeros(N),
             eps_hat=np.zeros((N, 3)), refresh_at=[], audit=np.zeros(N, bool), strat=np.zeros(N, int),
             rf=np.full((N, 3), np.nan), rf_den=np.full((N, 3), np.nan))
    hfA_n = hfA_err = hfR_n = hfR_err = 0.0
    esc_all = list(range(n0))          # commissioning parts were evaluated by HF as well
    base_mu, base_sd = ro_mu.copy(), ro_sd.copy()
    completion = np.full(N, np.nan)
    hf_pending = np.zeros(N, dtype=bool)
    fa_set = set(int(j) for j in c.get("hf_first_article", ()))
    from collections import deque
    hold_hist = deque()   # offline first-article HF runs (new variant)
    refresh_training_times = []

    def on_completion(job, start, end):
        j, audit_job, zd, ze, arrival_ro, arrival_sd, offset, uncertainty, threshold = job
        completion[j] = end
        if audit_job:
            kf.update(ze, Yhf[j] - arrival_ro, arrival_sd ** 2)
            if c.get("refresh_audit", False):
                esc_all.append(j)
            return
        hf_pending[j] = False
        O["wait"][j] = start - L["t"][j]
        latency = end - L["t"][j]
        if latency > c["deadline"]:
            O["miss"][j] = True
            return
        hf_mean = Yhf[j] + offset
        decision = G(hf_mean, uncertainty, threshold)
        O["dec"][j] = "H" if decision == "?" else decision
        O["chan"][j], O["lat"][j] = 1, latency
        O["mu"][j], O["sd"][j], O["q"][j] = hf_mean, uncertainty, threshold
        if c.get("refresh_escalations", True):
            esc_all.append(j)
        if c["kf"] and c.get("o3_all", False):
            kf.update(ze, Yhf[j] - arrival_ro, arrival_sd ** 2)

    queue = SolverQueue(c["M"], c["S_mean"], c["S_cv"], S_draw, on_completion) if causal else None
    causal_feedback = []
    for i in range(n0, N):
        t = L["t"][i]
        if causal:
            queue.advance(t)
        ready = []
        while causal_feedback and causal_feedback[0][0] <= i:
            _, j, zd0, ze0, mr0, sr0, qr0 = heappop(causal_feedback)
            if hf_pending[j] and t < L["t"][j] + c["deadline"]:
                heappush(causal_feedback, (i + 1, j, zd0, ze0, mr0, sr0, qr0))
            else:
                ready.append((i, j, zd0, ze0, O["chan"][j], O["mu"][j], O["sd"][j], O["q"][j], mr0, sr0, qr0))
        while pend and pend[0][0] <= i:
            ready.append(pend.pop(0))
        for _, j, zd, ze, ch, mj, sj, qj, mrj, srj, qrj in ready:
            if ch == 1 and c.get("shadow", False):
                # shadow (counterfactual) RO score: the RO prediction exists for every part, so the RO
                # calibrator keeps seeing the borderline parts that were escalated
                aci_ros[O["strat"][j]].update(np.max(np.abs(Y[j] - mrj) / srj), qrj)
            if c["kf"]:
                if ch == 1: kf.update(zd, Y[j] - Yhf[j], MEAS_SD ** 2 + tau2)
                else: kf.update(zd + ze, Y[j] - ro_mu[j], ro_sd[j] ** 2 + MEAS_SD ** 2 + tau2)
            elif corr_box[0] is not None:
                corr_box[0].update(j, Y[j] - ro_mu[j])
            if c.get("tau", True) and ch == 1:
                pv = sj ** 2 - tau2
                tau2 = np.maximum((1 - 0.01) * tau2 + 0.01 * ((Y[j] - mj) ** 2 - pv), (0.25 * MEAS_SD) ** 2)
            if use_kap and ch == 0:
                zz = ((Y[j] - mj) / sj) ** 2 * kap[ch]          # squared innovation w.r.t. unscaled s.d.
                kap[ch] = np.clip((1 - 0.01) * kap[ch] + 0.01 * zz, 0.25, 9.0)
            if ch == 1 and O["dec"][j] in ("A", "R"):
                if O["dec"][j] == "A": hfA_n += 1; hfA_err += float(not good[j])
                else: hfR_n += 1; hfR_err += float(good[j])
            sc = np.max(np.abs(Y[j] - mj) / sj)
            O["err"][j] = (aci_hf if ch == 1 else aci_ros[O["strat"][j]]).update(sc, qj)
        zd, ze, mr, sr, mh, sh = predictive(i, include_hf=not causal)
        O["strat"][i] = margin_bin(mr, sr) if c.get("strat_margin") else strat(i)
        qr, qh = aci_ros[O["strat"][i]].q(), aci_hf.q()
        d = G(mr, sr, qr)
        if c.get("oracle_log") and d == "?":
            # hindsight record: decision the HF gate would take on this part, and its true conformity
            O.setdefault("oracle", []).append((int(i), G((Yhf[i] + mh) if causal else mh, sh, qh), bool(good[i])))
        ch, mu_u, sd_u, q_u, esc, lat = 0, mr, sr, qr, False, 0.003
        pol = c["policy"]
        if pol == "hf_all" or (d == "?" and pol != "ro_only"):
            if pol == "voi":
                # HF output predicted by RO + eps estimate; HF interval half-width
                s_pred = np.sqrt(ro_sd[i] ** 2 + kf.pred(ze)[1]) if c["kf"] else ro_sd[i]
                if c.get("risk_voi", False):
                    pA, pR = p_decisive_split(mr, s_pred, qh * sh)
                    rA = (hfA_err + 1.0) / (hfA_n + c.get("prior_w", 1.0 / (c["alpha"] / 2)))     # Beta-smoothed FA rate of HF accepts
                    rR = (hfR_err + 1.0) / (hfR_n + c.get("prior_w", 1.0 / (c["alpha"] / 2)))
                    score = pA * (C_H - C_FA * rA) + pR * (C_H - C_FR * rR)
                else:
                    score = C_H * p_decisive(mr, s_pred, qh * sh)   # HF centre ~ N(mr, s_pred^2); no HF output used
            elif pol == "sigma":
                score = C_H * np.max(ro_sd[i] / np.array([0.006, 0.0008, 0.2])) / 3
            elif pol == "ambig":
                pc = p_conform(mr, sr); score = C_H * 2 * min(pc, 1 - pc)
            elif pol == "random":
                score = C_H * rng.random()
            elif pol == "matched_random":
                score = float(matched_uniforms[i] < c["matched_probability"])
            elif pol == "matched_learned":
                features = cascade_features(mr, sr, sh, qr, qh, ro_sd[i])
                score = float(learner.predict(features[None, :])[0])
                cutoff = np.quantile(learned_scores[-256:], 1 - c["matched_probability"])
                learned_scores.append(score)
            else:
                score = np.inf
            O["score"][i] = score
            if causal:
                wait = queue.wait_estimate(t)
            else:
                k = int(np.argmin(free)); start = max(t, free[k])
                wait = start - t
            feas = (wait + c["S_mean"] * (1 + 2 * c["S_cv"])) <= c["deadline"]
            if c.get("adm") == "value" and pol == "voi":
                # value-weighted admission: P(wait + service <= deadline) under the lognormal service model
                room = c["deadline"] - wait
                p_on = float(norm.cdf((np.log(room) - (np.log(c["S_mean"]) - 0.5 * lns)) / np.sqrt(lns))) if room > 0 else 0.0
                score = score * p_on; O["score"][i] = score
                feas = p_on > 0.0
            if pol == "hf_all" or c.get("adm_off"): feas = True
            thr = lam + (c.get("c_hf", C_HF) if pol == "voi" else 0.0)
            if pol == "matched_random":
                thr = 0.5
                feas = feas and discretionary_calls < c["matched_calls"]
            if pol == "matched_learned":
                thr = -np.inf if c["matched_probability"] == 1 else cutoff - 1e-12
                feas = feas and discretionary_calls < c["matched_calls"]
            if "fixed_quota_rate" in c:
                available = int(c["fixed_quota_rate"] * (i - n0 + 1) + 1e-12)
                feas = feas and discretionary_calls < available
            if score > thr and feas and causal:
                discretionary_calls += 1
                esc = hf_pending[i] = True
                d, lat = "H", c["deadline"]
                queue.enqueue((i, False, zd, ze, ro_mu[i], ro_sd[i], mh, sh, qh), t)
            elif score > thr and feas:
                discretionary_calls += 1
                free[k] = start + S_draw[i]; esc = True
                O["wait"][i] = start - t; lat = start + S_draw[i] - t
                if lat <= c["deadline"]:
                    ch, mu_u, sd_u, q_u = 1, mh, sh, qh
                    d = G(mh, sh, qh)
                    if c.get("refresh_escalations", True):
                        esc_all.append(i)
                    if c["kf"] and c.get("o3_all", False):
                        kf.update(ze, Yhf[i] - ro_mu[i], ro_sd[i] ** 2)   # virtual-virtual residual (biased sample)
                    if d == "?":
                        d = "H"
                else:
                    O["miss"][i] = True; d = "H"; lat = c["deadline"]
            else:
                d = "H"
        elif d == "?":
            d = "H"
        if i in fa_set:
            completion[i] = t                       # offline first-article run, available at release time
            esc_all.append(i)
            if c["kf"]:
                kf.update(ze, Yhf[i] - ro_mu[i], ro_sd[i] ** 2)
        if causal and (not esc) and audit[i] and c["kf"]:
            if queue.wait_estimate(t) <= c["deadline"]:
                O["audit"][i] = True
                queue.enqueue((i, True, zd, ze, ro_mu[i], ro_sd[i], None, None, None), t)
        elif (not esc) and audit[i] and c["kf"]:
            k = int(np.argmin(free)); start = max(t, free[k])
            if start - t <= c["deadline"]:
                free[k] = start + S_draw[i]
                kf.update(ze, Yhf[i] - ro_mu[i], ro_sd[i] ** 2)      # O3 from the random audit stream
                O["audit"][i] = True
                if c.get("refresh_audit", False):
                    esc_all.append(i)                                # audited HF runs also feed the RO refresh
        if pol in ("voi", "sigma", "ambig", "random"):
            lam = max(0.0, lam + c["eta"] * C_H * (float(esc) + (0.0 if causal else float(O["audit"][i])) - c["budget"]))
        if c.get("hold_cap") is not None and d == "H" and not esc:
            # limited re-inspection capacity: at most hold_cap * W holds in the last W parts; beyond it the
            # part is released or rejected on the RO point prediction (protocol 6)
            Wc = c.get("hold_window", 1000)
            while hold_hist and hold_hist[0] <= i - Wc:
                hold_hist.popleft()
            if len(hold_hist) >= c["hold_cap"] * Wc:
                d = "A" if p_conform(mr, sr) >= 0.5 else "R"; O.setdefault("forced", []).append(int(i))
            else:
                hold_hist.append(i)
        O["dec"][i], O["chan"][i], O["esc"][i], O["lat"][i] = d, ch, esc, lat
        O["mu"][i], O["sd"][i], O["q"][i], O["lam"][i] = mu_u, sd_u, q_u, lam
        O["mu_ro"][i], O["sd_ro"][i] = mr, sr
        if c["kf"]: O["eps_hat"][i] = kf.pred(ze)[0]
        if c.get("freeze_at") is not None and i == c["freeze_at"]:
            frz = (kf.mu.copy(), kf.P.copy(), tau2.copy())
            O["frz"] = dict(mu=kf.mu.copy(), o_t=kf.o_t, o_j=kf.o_j, o_l=kf.o_l, o_b=kf.o_b, ie=kf.ie,
                            seen_lot=np.unique(L["lot"][:i]), seen_tool=np.unique(L["tool"][:i]), seen_lub=np.unique(L["lub"][:i]))
        if c.get("checkpoints"):
            # protocol 9: validated checkpoints on a fixed schedule; residuals of every part w.r.t. every earlier checkpoint
            if i in c["checkpoints"]:
                CK = O.setdefault("ckpt", {})
                CK[i] = dict(state=(kf.mu.copy(), kf.P.copy(), tau2.copy()),
                             rf=np.full((N, 3), np.nan), den=np.full((N, 3), np.nan))
            zf = zd + ze
            for c0, ck in O.get("ckpt", {}).items():
                fm, fP, ft2 = ck["state"]
                mf = fm @ zf; vf = np.einsum("i,kij,j->k", zf, fP, zf)
                den = np.sqrt(ro_sd[i] ** 2 + vf + MEAS_SD ** 2 + ft2)
                ck["rf"][i] = (Y[i] - ro_mu[i] - mf) / den; ck["den"][i] = den
        if c.get("freeze_at") is not None and i >= c["freeze_at"]:
            fm, fP, ft2 = frz; zf = zd + ze
            mf = fm @ zf; vf = np.einsum("i,kij,j->k", zf, fP, zf)
            O["rf"][i] = (Y[i] - ro_mu[i] - mf) / np.sqrt(ro_sd[i] ** 2 + vf + MEAS_SD ** 2 + ft2)
            O["rf_den"][i] = np.sqrt(ro_sd[i] ** 2 + vf + MEAS_SD ** 2 + ft2)
        zg = kf.z_delta(ctx(i), global_only=True)
        mg, vg = kf.pred(zg + ze) if c["kf"] else (np.zeros(3), np.zeros(3))
        O["rg"][i] = (Y[i] - ro_mu[i] - mg) / np.sqrt(ro_sd[i] ** 2 + vg + MEAS_SD ** 2)
        if not causal and c.get("sel_cal", False) and esc and ch == 1:
            meas[i] = True                         # escalated parts are always gauged
        if causal and meas[i]:
            heappush(causal_feedback, (i + c["delay"], i, zd, ze, mr, sr, qr))
        elif meas[i]:
            pend.append((i + c["delay"], i, zd, ze, ch, mu_u, sd_u, q_u, mr, sr, qr))
        if c["refresh"] and i % c["refresh_every"] == 0 and len(esc_all) >= 30 and ro is not None:
            idx = np.array(esc_all[-600:])
            if causal:
                post = idx[idx >= n0]
                assert np.all(completion[post] <= t), "Training data preceded solver completion"
                refresh_training_times.append((int(i), len(post)))
            if "refresh_kernels" in c:
                cand = ro.refit(Xr[idx], Yhf[idx], base_mu[idx], kernels=c["refresh_kernels"], var_mode=c.get("refresh_var", "min"))
            else:
                cand = ro.refit(Xr[idx], Yhf[idx], base_mu[idx], var_mode=c.get("refresh_var", "min"))
            accept = True
            if c.get("refresh_gate"):
                # hold-out check on recently gauged parts whose measurements have arrived
                H = np.array([j for j in range(n0, max(n0, i - c["delay"])) if meas[j]][-400:])
                if len(H) >= 50:
                    ref_sd = np.array([0.006, 0.0008, 0.2])
                    corr = [kf.pred(kf.z_delta(ctx(j)) + kf.z_eps()) for j in H] if c["kf"] else [(np.zeros(3), np.zeros(3))] * len(H)
                    me = np.array([a_[0] for a_ in corr]); ve = np.array([a_[1] for a_ in corr])
                    def width(model):
                        m_, s_ = model.predict_corrected(Xr[H], base_mu[H], base_sd[H])
                        sd_ = np.sqrt((s_ ** 2 + ve + MEAS_SD ** 2 + tau2) * kap[0])
                        sc_ = np.max(np.abs(Y[H] - m_ - me) / sd_, 1)
                        return np.quantile(sc_, 1 - c["alpha"] / 2) * np.median(np.mean(sd_ / ref_sd, 1))
                    accept = width(cand) < width(ro)
                O.setdefault("refresh_decisions", []).append((int(i), bool(accept)))
            if accept:
                ro = cand
            j1 = min(N, i + 1 + c["refresh_every"])
            ro_mu[i + 1:j1], ro_sd[i + 1:j1] = ro.predict_corrected(Xr[i + 1:j1], base_mu[i + 1:j1], base_sd[i + 1:j1])
            if c["kf"] and accept:
                if c.get("reset_eps", False):
                    mu_c, _ = ro.predict_corrected(Xr[idx], base_mu[idx], base_sd[idx])
                    rr = Yhf[idx] - mu_c
                    kf.reset_eps(rr.mean(0), rr.var(0) / len(idx) + (0.1 * rr.std(0)) ** 2)
                else:
                    kf.inflate_eps(4.0)
            O["refresh_at"].append(i)
        elif c["refresh"] and ro is not None and getattr(ro, "corr", None) is not None and i % c["refresh_every"] == 0:
            pass
    if causal:
        queue.advance(np.inf)
        O["completion"], O["refresh_training_times"] = completion, refresh_training_times
        assert np.all(np.isfinite(completion[O["esc"] | O["audit"]]))
    O["good"], O["meas"], O["ro_mu_final"], O["ro_sd_final"] = good, meas, ro_mu, ro_sd
    O["aci_ro_trace"], O["aci_hf_trace"] = [a_.trace for a_ in aci_ros], aci_hf.trace
    O["tau2"] = tau2
    O["metrics"] = metrics(O, n0)
    return O


def _block(ro, Xr, i0, n, mu, sd):
    i1 = min(len(Xr), i0 + n)
    a, b = ro.predict(Xr[i0:i1])
    mu = mu[i0:].copy(); sd = sd[i0:].copy(); mu[:i1 - i0] = a; sd[:i1 - i0] = b
    return mu, sd


def metrics(O, n0):
    d, g = O["dec"][n0:], O["good"][n0:]
    n = len(d); acc, rej, hold = d == "A", d == "R", d == "H"
    FA = int(np.sum(acc & ~g)); FR = int(np.sum(rej & g))
    return dict(n=n, bad=100 * (~g).mean(), acc=100 * acc.mean(), rej=100 * rej.mean(), hold=100 * hold.mean(),
                FA=FA, FR=FR, FA_ppm=1e6 * FA / n, escape_ppm=1e6 * FA / max(acc.sum(), 1),
                FRR=100 * FR / max(g.sum(), 1), esc=100 * O["esc"][n0:].mean(), miss=100 * O["miss"][n0:].mean(),
                cost=(C_FA * FA + C_FR * FR + C_H * hold.sum() + C_HF * (O["esc"][n0:].sum() + O["audit"][n0:].sum())) / n,
                cost_q=(C_FA * FA + C_FR * FR + C_H * hold.sum()) / n,
                dec_yield=100 * float(np.isin(O["dec"][n0:][O["esc"][n0:]], ["A", "R"]).mean()) if O["esc"][n0:].any() else 0.0,
                lat_mean=O["lat"][n0:].mean(), lat_p95=float(np.percentile(O["lat"][n0:][O["esc"][n0:]], 95)) if O["esc"][n0:].any() else 0.0,
                miscov=100 * np.nanmean(O["err"][n0:]),
                mae_ro=np.abs(O["mu_ro"][n0:] - (O.get("Y", None) if False else 0)).mean() if False else np.nan)
