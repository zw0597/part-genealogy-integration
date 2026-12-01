"""Dual-channel twin operations on the simulated line.
RO channel: POD-GP field model (QoIs by Monte-Carlo through the quality functional).
HF channel: exact HF solve, FIFO queue with M servers and a release deadline.
Residual backfeeding: decomposed Kalman filter that separates the plant-HF
discrepancy delta (genealogy-contextual) from the HF-RO error epsilon, plus
RO refresh with escalated HF snapshots and adaptive conformal calibration."""
import numpy as np, pickle, warnings, copy
from scipy.stats import norm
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

    def refit(self, Xa, Ya_hf, Ya_ro_base):
        """RO refresh: GP correction of the base RO model trained on escalated
        parts (virtual-virtual residuals f_H - f_R,base), hyper-parameters re-estimated."""
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
        r = copy.copy(self)
        D = Ya_hf - Ya_ro_base
        r.corr = []
        for k in range(3):
            sc = D[:, k].std() + 1e-12
            ker = C(1.0) * Matern(length_scale=np.ones(Xa.shape[1]), length_scale_bounds=(5e-2, 1e2), nu=2.5) \
                + WhiteKernel(0.1, (1e-6, 1.0))
            gp = GaussianProcessRegressor(ker, normalize_y=False, random_state=k).fit(rom.xnorm(Xa), D[:, k] / sc)
            r.corr.append((gp, sc))
        return r

    def predict_corrected(self, X, mu0, sd0):
        if not getattr(self, "corr", None):
            return mu0, sd0
        mu, sd = mu0.copy(), sd0.copy()
        for k, (gp, sc) in enumerate(self.corr):
            a, b = gp.predict(rom.xnorm(X), return_std=True)
            mu[:, k] += a * sc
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
        self.sc = sc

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
            P = self.P[k] + np.diag(self.Q * self.sc[k])
            S = z @ P @ z + R[k]
            K = P @ z / S
            self.mu[k] = self.mu[k] + K * (r[k] - self.mu[k] @ z)
            self.P[k] = P - np.outer(K, z @ P)

    def inflate_eps(self, f=4.0):
        for k in range(3):
            self.P[k][self.ie, self.ie] *= f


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


DEFAULT = dict(alpha=0.05, rho_m=0.20, delay=40, budget=0.10, S_mean=60.0, S_cv=0.30, M=1,
               deadline=150.0, eta=0.05, policy="voi", context=True, decompose=True, aci=True,
               kf=True, refresh=True, refresh_every=1000, n_commission=300, seed=11,
               hf_sd_frac=0.10, static_cal=False)

PRIOR = dict(g=1.0, w=1.0, tool=0.5, lathe=0.5, lot=0.7, lub=0.4, eps=1.0, scale=[0.012, 0.0025, 0.5])
QN = dict(g=0.01, w=0.01, eps=0.005)


def run_gate(L, ro, ro_pred=None, cfg=None):
    c = dict(DEFAULT); c.update(cfg or {})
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
    kf = DecompKF(sizes, PRIOR, QN, context=c["context"], decompose=c["decompose"])
    hfF = L["hf_fields"]
    sig_hf_floor = lambda i: c["hf_sd_frac"] * ro_sd[i]

    def predictive(i):
        zd = kf.z_delta(ctx(i))
        ze = kf.z_eps()
        if c["kf"]:
            md, vd = kf.pred(zd); me, ve = kf.pred(zd + ze)
        else:
            md = vd = me = ve = np.zeros(3)
        mu_ro = ro_mu[i] + me
        sd_ro = np.sqrt((ro_sd[i] ** 2 + ve + MEAS_SD ** 2 + tau2) * kap[0])
        mu_hf = Yhf[i] + md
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
    kf = DecompKF(sizes, PRIOR, QN, context=c["context"], decompose=c["decompose"])
    s_ro, s_hf = [], []
    for i in range(n0):
        zd, ze, mr, sr, mh, sh = predictive(i)
        s_ro.append(np.max(np.abs(Y[i] - mr) / sr)); s_hf.append(np.max(np.abs(Y[i] - mh) / sh))
        if c["kf"]:
            kf.update(zd, Y[i] - Yhf[i], MEAS_SD ** 2 + tau2)
            kf.update(ze, Yhf[i] - ro_mu[i], ro_sd[i] ** 2)
    nb = c.get("burn", 100)
    nbin = c.get("strata", 1)
    u0 = np.max(ro_sd[:n0] / np.median(ro_sd[:n0], 0), 1)
    edges = np.quantile(u0[nb:], np.linspace(0, 1, nbin + 1)[1:-1]) if nbin > 1 else np.array([])
    strat = lambda i: int(np.searchsorted(edges, np.max(ro_sd[i] / np.median(ro_sd[:n0], 0))))
    s_ro = np.array(s_ro); bins0 = np.array([strat(i) for i in range(n0)])
    aci_ros = [ACI(c["alpha"] / 2, init=s_ro[nb:][bins0[nb:] == g], adaptive=c["aci"]) for g in range(nbin)]
    aci_ro = aci_ros[0]
    aci_hf = ACI(c["alpha"] / 2, init=s_hf[nb:], adaptive=c["aci"])
    if c["static_cal"]:
        for a_ in aci_ros + [aci_hf]: a_.window = 10 ** 9
    lam = c.get("lam0", 0.5 * C_H); free = np.zeros(c["M"])
    pend = []
    O = dict(dec=np.full(N, "-", dtype="<U1"), chan=np.zeros(N, int), esc=np.zeros(N, bool),
             miss=np.zeros(N, bool), lat=np.zeros(N), mu=np.zeros((N, 3)), sd=np.zeros((N, 3)),
             q=np.zeros(N), err=np.full(N, np.nan), wait=np.zeros(N), rg=np.full((N, 3), np.nan),
             mu_ro=np.zeros((N, 3)), sd_ro=np.zeros((N, 3)), lam=np.zeros(N), score=np.zeros(N),
             eps_hat=np.zeros((N, 3)), refresh_at=[], audit=np.zeros(N, bool), strat=np.zeros(N, int),
             rf=np.full((N, 3), np.nan), rf_den=np.full((N, 3), np.nan))
    esc_all = list(range(n0))          # commissioning parts were evaluated by HF as well
    base_mu, base_sd = ro_mu.copy(), ro_sd.copy()
    for i in range(n0, N):
        t = L["t"][i]
        while pend and pend[0][0] <= i:
            _, j, zd, ze, ch, mj, sj, qj = pend.pop(0)
            if c["kf"]:
                if ch == 1: kf.update(zd, Y[j] - Yhf[j], MEAS_SD ** 2 + tau2)
                else: kf.update(zd + ze, Y[j] - ro_mu[j], ro_sd[j] ** 2 + MEAS_SD ** 2 + tau2)
            if c.get("tau", True) and ch == 1:
                pv = sj ** 2 - tau2
                tau2 = np.maximum((1 - 0.01) * tau2 + 0.01 * ((Y[j] - mj) ** 2 - pv), (0.25 * MEAS_SD) ** 2)
            if use_kap and ch == 0:
                zz = ((Y[j] - mj) / sj) ** 2 * kap[ch]          # squared innovation w.r.t. unscaled s.d.
                kap[ch] = np.clip((1 - 0.01) * kap[ch] + 0.01 * zz, 0.25, 9.0)
            sc = np.max(np.abs(Y[j] - mj) / sj)
            O["err"][j] = (aci_hf if ch == 1 else aci_ros[O["strat"][j]]).update(sc, qj)
        zd, ze, mr, sr, mh, sh = predictive(i)
        O["strat"][i] = strat(i)
        qr, qh = aci_ros[O["strat"][i]].q(), aci_hf.q()
        d = gate(mr, sr, qr)
        ch, mu_u, sd_u, q_u, esc, lat = 0, mr, sr, qr, False, 0.003
        pol = c["policy"]
        if pol == "hf_all" or (d == "?" and pol != "ro_only"):
            if pol == "voi":
                # HF output predicted by RO + eps estimate; HF interval half-width
                s_pred = np.sqrt(ro_sd[i] ** 2 + kf.pred(ze)[1]) if c["kf"] else ro_sd[i]
                score = C_H * p_decisive(mr, s_pred, qh * sh)   # HF centre ~ N(mr, s_pred^2); no HF output used
            elif pol == "sigma":
                score = C_H * np.max(ro_sd[i] / np.array([0.006, 0.0008, 0.2])) / 3
            elif pol == "ambig":
                pc = p_conform(mr, sr); score = C_H * 2 * min(pc, 1 - pc)
            elif pol == "random":
                score = C_H * rng.random()
            else:
                score = np.inf
            O["score"][i] = score
            k = int(np.argmin(free)); start = max(t, free[k])
            feas = (start - t + c["S_mean"] * (1 + 2 * c["S_cv"])) <= c["deadline"]
            if pol == "hf_all" or c.get("adm_off"): feas = True
            thr = lam + (c.get("c_hf", C_HF) if pol == "voi" else 0.0)
            if score > thr and feas:
                free[k] = start + S_draw[i]; esc = True
                O["wait"][i] = start - t; lat = start + S_draw[i] - t
                if lat <= c["deadline"]:
                    ch, mu_u, sd_u, q_u = 1, mh, sh, qh
                    d = gate(mh, sh, qh)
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
        if (not esc) and audit[i] and c["kf"]:
            k = int(np.argmin(free)); start = max(t, free[k])
            if start - t <= c["deadline"]:
                free[k] = start + S_draw[i]
                kf.update(ze, Yhf[i] - ro_mu[i], ro_sd[i] ** 2)      # O3 from the random audit stream
                O["audit"][i] = True
        if pol in ("voi", "sigma", "ambig", "random"):
            lam = max(0.0, lam + c["eta"] * C_H * (float(esc) + float(O["audit"][i]) - c["budget"]))
        O["dec"][i], O["chan"][i], O["esc"][i], O["lat"][i] = d, ch, esc, lat
        O["mu"][i], O["sd"][i], O["q"][i], O["lam"][i] = mu_u, sd_u, q_u, lam
        O["mu_ro"][i], O["sd_ro"][i] = mr, sr
        if c["kf"]: O["eps_hat"][i] = kf.pred(ze)[0]
        if c.get("freeze_at") is not None and i == c["freeze_at"]:
            frz = (kf.mu.copy(), kf.P.copy(), tau2.copy())
            O["frz"] = dict(mu=kf.mu.copy(), o_t=kf.o_t, o_j=kf.o_j, o_l=kf.o_l, o_b=kf.o_b, ie=kf.ie,
                            seen_lot=np.unique(L["lot"][:i]), seen_tool=np.unique(L["tool"][:i]), seen_lub=np.unique(L["lub"][:i]))
        if c.get("freeze_at") is not None and i >= c["freeze_at"]:
            fm, fP, ft2 = frz; zf = zd + ze
            mf = fm @ zf; vf = np.einsum("i,kij,j->k", zf, fP, zf)
            O["rf"][i] = (Y[i] - ro_mu[i] - mf) / np.sqrt(ro_sd[i] ** 2 + vf + MEAS_SD ** 2 + ft2)
            O["rf_den"][i] = np.sqrt(ro_sd[i] ** 2 + vf + MEAS_SD ** 2 + ft2)
        zg = kf.z_delta(ctx(i), global_only=True)
        mg, vg = kf.pred(zg + ze) if c["kf"] else (np.zeros(3), np.zeros(3))
        O["rg"][i] = (Y[i] - ro_mu[i] - mg) / np.sqrt(ro_sd[i] ** 2 + vg + MEAS_SD ** 2)
        if meas[i]:
            pend.append((i + c["delay"], i, zd, ze, ch, mu_u, sd_u, q_u))
        if c["refresh"] and i % c["refresh_every"] == 0 and len(esc_all) >= 30 and ro is not None:
            idx = np.array(esc_all[-600:])
            ro = ro.refit(Xr[idx], Yhf[idx], base_mu[idx])
            j1 = min(N, i + 1 + c["refresh_every"])
            ro_mu[i + 1:j1], ro_sd[i + 1:j1] = ro.predict_corrected(Xr[i + 1:j1], base_mu[i + 1:j1], base_sd[i + 1:j1])
            if c["kf"]: kf.inflate_eps(4.0)
            O["refresh_at"].append(i)
        elif c["refresh"] and ro is not None and getattr(ro, "corr", None) is not None and i % c["refresh_every"] == 0:
            pass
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
