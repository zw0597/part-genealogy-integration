"""Exp. 8: deep drawing with a third-party finite-element twin (DDACS / RDDAC configuration)."""
import numpy as np, json, sys, warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from scipy.stats import norm
from scipy.special import log_ndtr
warnings.filterwarnings("ignore")

Z = np.load(sys.argv[1] if len(sys.argv) > 1 else "_E4_ddacs_extract.npz")
PG, QG, THG = Z["P"], Z["Q"], Z["TH"]
T_LEV = np.round(np.unique(PG[:, 2]), 3); MU_LEV = np.round(np.unique(PG[:, 3]), 3)
key = {(int(p[0]), int(round(p[1] / 1e5)), round(p[2], 3), round(p[3], 3)): i for i, p in enumerate(PG)}
RATIO = THG / PG[:, 2:3]
ZONE = np.where(RATIO.min(0) < 0.95)[0]
FIELD = RATIO[:, ZONE]
YG = np.column_stack([QG[:, 0], QG[:, 4]])
LO = np.array([-np.inf, -np.inf]); HI = np.array([float(__import__("os").environ.get("USL1", 0.13)), float(__import__("os").environ.get("USL2", 2.90))])
SCAT = np.array([0.002, 0.06]); MEAS = np.array([0.001, 0.03])
C_FA, C_FR, C_H, C_HF = 50.0, 5.0, 1.5, 0.3
MU_NOM = 0.10
SETUPS = [(g, b) for g in (0, 1) for b in (1, 3, 5)]


def gidx(g, b, t, mu):
    t = T_LEV[np.argmin(np.abs(T_LEV - t))]; mu = MU_LEV[np.argmin(np.abs(MU_LEV - mu))]
    return key[(int(g), int(b), round(float(t), 3), round(float(mu), 3))]


def conform(y):
    return np.all((y >= LO) & (y <= HI), axis=-1)


def gp(X, y):
    k = C(1.0) * Matern(np.ones(X.shape[1]), (1e-2, 1e3), nu=2.5) + WhiteKernel(1e-3, (1e-6, 1e-1))
    m, sc = y.mean(), y.std() + 1e-12
    g = GaussianProcessRegressor(k, n_restarts_optimizer=1, random_state=0).fit(X, (y - m) / sc)
    def f(Zq):
        mu, sd = g.predict(Zq, return_std=True); return mu * sc + m, sd * sc
    return f


def feat(g, b, t, mu):
    return np.column_stack([g, b, (np.asarray(t) - 0.975) / 0.02, (np.asarray(mu) - 0.10) / 0.03])


class ROChannel:
    def __init__(self, tr, energy=0.999, nmc=200, seed=0):
        X = feat(PG[tr, 0], PG[tr, 1] / 1e5, PG[tr, 2], PG[tr, 3])
        F = FIELD[tr]; self.mean = F.mean(0)
        U, s, Vt = np.linalg.svd(F - self.mean, full_matrices=False)
        r = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), energy) + 1); self.V = Vt[:r]; self.r = r
        A = (F - self.mean) @ self.V.T
        self.g = [gp(X, A[:, j]) for j in range(r)]; self.gs = gp(X, YG[tr, 1])
        self.rng = np.random.default_rng(seed); self.nmc = nmc

    def predict(self, g, b, t, mu):
        X = feat(g, b, t, mu); M, S = zip(*[f(X) for f in self.g]); M, S = np.column_stack(M), np.column_stack(S)
        q = np.zeros((len(X), 2)); s = np.zeros((len(X), 2))
        for c in range(0, len(X), 40):
            sl = slice(c, c + 40)
            eps = self.rng.standard_normal((self.nmc, M[sl].shape[0], self.r))
            Fm = self.mean + (M[sl][None] + S[sl][None] * eps) @ self.V
            th = 1 - Fm.min(-1); q[sl, 0] = th.mean(0); s[sl, 0] = th.std(0)
        ms, ss = self.gs(X); q[:, 1] = ms; s[:, 1] = ss
        return q, s


def stream(N, seed, fault=None):
    rng = np.random.default_rng(seed)
    job = np.arange(N) // 60; su = rng.integers(0, 6, job.max() + 1)
    g = np.array([SETUPS[s][0] for s in su[job]]); b = np.array([SETUPS[s][1] for s in su[job]])
    coil = np.arange(N) // 40; t_coil = rng.choice(T_LEV, coil.max() + 1)
    lot = (np.arange(N) + 25) // 50; mu_lot = np.clip(np.round(rng.normal(MU_NOM, 0.01, lot.max() + 1), 2), 0.07, 0.13)
    t_lab = t_coil.copy()
    if fault is not None:
        typ, k = fault
        if typ == "lub": mu_lot[k] = 0.14
        if typ == "coil": t_coil[k] = 0.95; t_lab[k] = 1.00
    t_true = t_coil[coil]; mu = mu_lot[lot]
    t_meas = t_lab[coil] + rng.normal(0, 0.003, N)
    yt = np.array([YG[gidx(g[i], b[i], t_true[i], mu[i])] for i in range(N)]) + rng.normal(0, 1, (N, 2)) * SCAT
    hf_m = np.array([YG[gidx(g[i], b[i], t_meas[i], MU_NOM)] for i in range(N)])
    D = dict(g=g, b=b, t=t_meas, mu=mu, y=yt, hf=hf_m, coil=coil, lot=lot, job=job, tt=t_true)
    D["Jm"], D["Jt"] = sens(D)
    return D


class Filter:
    """Joint decomposed filter, theta = [g (2), d_mu per lubricant lot, d_t per coil, eps (2)].
    Lot and coil effects enter through the twin sensitivities J(x_i) (FE finite differences), so a
    single friction offset of a lot explains set-up-dependent residuals on both characteristics."""
    def __init__(self, nl, nc, scale, context=True, physics=True):
        self.nl, self.nc, self.ctx, self.phys = nl, nc, context, physics; n = 4 + nl + nc; self.n = n
        self.mu = np.zeros(n); self.scale = scale
        if physics: pl, pc = np.full(nl, 1.0), np.full(nc, 0.5)
        else: pl, pc = np.full(nl, 0.5 * scale[0] ** 2), np.full(nc, 0.5 * scale[0] ** 2)
        self.P = np.diag(np.r_[scale ** 2, pl, pc, scale ** 2])
        self.Q = np.diag(np.r_[0.002 * scale ** 2, np.zeros(nl + nc), 0.001 * scale ** 2])

    def H(self, l, c, J, eps):
        H = np.zeros((2, self.n)); H[0, 0] = H[1, 1] = 1
        if self.ctx:
            if self.phys: H[:, 2 + l] = J[0]; H[:, 2 + self.nl + c] = J[1]
            else: H[0, 2 + l] = 1; H[1, 2 + self.nl + c] = 0; H[0, 2 + self.nl + c] = 1
        if eps: H[0, -2] = H[1, -1] = 1
        return H

    def pred(self, H):
        return H @ self.mu, np.diag(H @ self.P @ H.T)

    def upd(self, H, r, Rv):
        Pm = self.P + self.Q
        S = H @ Pm @ H.T + np.diag(Rv); K = Pm @ H.T @ np.linalg.inv(S)
        self.mu = self.mu + K @ (r - H @ self.mu); self.P = Pm - K @ H @ Pm


class ACI:
    def __init__(self, a, init, gamma=0.005, window=200, adaptive=True):
        self.a = self.at = a; self.s = list(init); self.g = gamma; self.w = window; self.ad = adaptive

    def q(self):
        s = np.asarray(self.s[-self.w:]); lev = np.clip(1 - self.at, 0, 1)
        return np.inf if lev >= 1 else float(np.quantile(s, min(1.0, np.ceil((len(s) + 1) * lev) / len(s))))

    def update(self, sc, q):
        e = float(sc > q)
        if self.ad: self.at += self.g * (self.a - e)
        self.s.append(sc); return e


def gate(m, s, q):
    lo, hi = m - q * s, m + q * s
    if np.all((lo >= LO) & (hi <= HI)): return "A"
    if np.any((hi < LO) | (lo > HI)): return "R"
    return "?"


def p_split(m, s, half):
    pa, pn = 1.0, 1.0
    for k in range(2):
        pa *= norm.cdf((HI[k] - half[k] - m[k]) / s[k]); pn *= norm.cdf((HI[k] + half[k] - m[k]) / s[k])
    return float(np.clip(pa, 0, 1)), float(np.clip(1 - pn, 0, 1))


def sens(D):
    """Twin sensitivities per part: dy/d(mu) per 0.01 and dy/d(t) per 0.01 mm, FE central differences."""
    N = len(D["y"]); Jm = np.zeros((N, 2)); Jt = np.zeros((N, 2))
    for i in range(N):
        g, b, t = D["g"][i], D["b"][i], D["t"][i]
        Jm[i] = (YG[gidx(g, b, t, MU_NOM + 0.02)] - YG[gidx(g, b, t, MU_NOM - 0.02)]) / 4
        Jt[i] = (YG[gidx(g, b, 1.00, MU_NOM)] - YG[gidx(g, b, 0.95, MU_NOM)]) / 5
    return Jm, Jt




def run(D, ro_pred, n0=150, alpha=0.10, policy="voir", filt=True, aci=True, context=True, budget=0.20,
        delay=3, seed=0, static=False, gamma=0.005, ret_res=False, physics=True, seed_risk=True, kappa=True):
    rng = np.random.default_rng(seed + 99)
    Y, MH = D["y"], D["hf"]; N = len(Y)
    MR, SR = ro_pred; SH = np.full_like(MH, 1e-4)
    sr0 = np.sqrt(SR ** 2 + MEAS ** 2); sh0 = np.sqrt(SH ** 2 + MEAS ** 2)
    scale = (Y[:n0] - MR[:n0]).std(0)
    F = Filter(D["lot"].max() + 1, D["coil"].max() + 1, scale, context, physics)
    Jm, Jt = D["Jm"], D["Jt"]
    Hd = lambda i: F.H(D["lot"][i], D["coil"][i], (Jm[i], Jt[i]), False)
    He = lambda i: F.H(D["lot"][i], D["coil"][i], (Jm[i], Jt[i]), True)
    Hx = lambda i: He(i) - Hd(i)
    if filt:
        for i in range(n0):
            F.upd(Hd(i), Y[i] - MH[i], SH[i] ** 2 + MEAS ** 2 + SCAT ** 2)
            F.upd(Hx(i), MH[i] - MR[i], SR[i] ** 2 + SH[i] ** 2)
    sc_ro = np.max(np.abs(Y[:n0] - MR[:n0]) / sr0[:n0], 1); sc_hf = np.max(np.abs(Y[:n0] - MH[:n0]) / sh0[:n0], 1)
    if filt:
        rr, rh = [], []
        for i in range(n0):
            md, vd = F.pred(Hd(i)); me, ve = F.pred(He(i))
            rr.append(np.max(np.abs(Y[i] - MR[i] - me) / np.sqrt(sr0[i] ** 2 + ve + SCAT ** 2)))
            rh.append(np.max(np.abs(Y[i] - MH[i] - md) / np.sqrt(sh0[i] ** 2 + vd + SCAT ** 2)))
        sc_ro, sc_hf = np.array(rr), np.array(rh)
    kap = np.sqrt(np.mean(((MH[:n0] - MR[:n0]) / np.maximum(SR[:n0], 1e-9)) ** 2, 0)) if kappa else np.ones(2)
    A_tmp = ACI(alpha / 2, sc_hf, gamma, adaptive=False); qh0 = A_tmp.q()
    nA = eA = nR = eR = 0.0
    if seed_risk:   # the HF channel is also evaluated on the gauged commissioning parts: seeds the risk counters
        for i in range(n0):
            md, vd = F.pred(Hd(i)) if filt else (np.zeros(2), np.zeros(2))
            dh = gate(MH[i] + md, np.sqrt(sh0[i] ** 2 + vd + SCAT ** 2), qh0)
            if dh == "A": nA += 1; eA += float(not conform(Y[i]))
            if dh == "R": nR += 1; eR += float(conform(Y[i]))
    A_ro = ACI(alpha / 2, sc_ro, gamma, adaptive=aci and not static); A_hf = ACI(alpha / 2, sc_hf, gamma, adaptive=aci and not static)
    if static: A_ro.w = A_hf.w = 10 ** 9
    lam, pend = 0.0, []
    out = dict(dec=[], chan=[], err=[], good=[], esc=[])
    RES = np.full((N, 2), np.nan)
    for i in range(n0, N):
        while pend and pend[0][0] <= i:
            _, j, ch, mj, sj, qj, mrj, srj, qrj = pend.pop(0)
            gauged = out["dec"][j - n0] == "H" or ch == 1
            if filt and gauged:
                if ch == 1:
                    F.upd(Hd(j), Y[j] - MH[j], SH[j] ** 2 + MEAS ** 2 + SCAT ** 2); F.upd(Hx(j), MH[j] - MR[j], SR[j] ** 2 + SH[j] ** 2)
                else:
                    F.upd(He(j), Y[j] - MR[j], SR[j] ** 2 + MEAS ** 2 + SCAT ** 2)
            sc = np.max(np.abs(Y[j] - mj) / sj)
            out["err"].append((A_hf if ch == 1 else A_ro).update(sc, qj))
            if ch == 1 and policy == "voir":
                A_ro.update(np.max(np.abs(Y[j] - mrj) / srj), qrj)   # shadow RO score
                dj = out["dec"][j - n0]
                if dj == "A": nA += 1; eA += float(not conform(Y[j]))
                if dj == "R": nR += 1; eR += float(conform(Y[j]))
        if filt: md, vd = F.pred(Hd(i)); me, ve = F.pred(He(i))
        else: md = vd = me = ve = np.zeros(2)
        RES[i] = (Y[i] - MH[i] - md) / np.sqrt(sh0[i] ** 2 + vd + SCAT ** 2)
        mr = MR[i] + me; sr = np.sqrt(sr0[i] ** 2 + ve + SCAT ** 2)
        mh = MH[i] + md; sh = np.sqrt(sh0[i] ** 2 + vd + SCAT ** 2)
        qr, qh = A_ro.q(), A_hf.q()
        d = gate(mr, sr, qr); ch, mu, sd, q, esc = 0, mr, sr, qr, False
        if d == "?" and policy != "ro_only":
            if policy == "voi":
                pa, pr = p_split(mr, np.sqrt((kap * SR[i]) ** 2 + ve), qh * sh); v = C_H * (pa + pr)
            elif policy == "voir":
                pa, pr = p_split(mr, np.sqrt((kap * SR[i]) ** 2 + ve), qh * sh)
                rA = (eA + 1) / (nA + 2 / alpha); rR = (eR + 1) / (nR + 2 / alpha)
                v = pa * (C_H - C_FA * rA) + pr * (C_H - C_FR * rR)
            elif policy == "random": v = C_H * rng.random()
            else:
                v = np.inf; pa, pr = p_split(mr, np.sqrt((kap * SR[i]) ** 2 + ve), qh * sh)
            if v > lam + (C_HF if policy in ("voi", "voir") else 0.0):
                esc = True; ch, mu, sd, q = 1, mh, sh, qh; d = gate(mh, sh, qh)
            if d == "?": d = "H"
            lam = max(0.0, lam + 0.05 * C_H * (float(esc) - budget))
        elif d == "?": d = "H"
        out["dec"].append(d); out["chan"].append(ch); out["good"].append(bool(conform(Y[i]))); out["esc"].append(esc)
        pend.append((i + delay, i, ch, mu, sd, q, mr, sr, qr))
    dec = np.array(out["dec"]); g = np.array(out["good"]); esc = np.array(out["esc"]); n = len(dec)
    FA = int(np.sum((dec == "A") & ~g)); FR = int(np.sum((dec == "R") & g)); H = int(np.sum(dec == "H"))
    r = dict(n=n, bad=float(100 * (~g).mean()), acc=float(100 * (dec == "A").mean()), hold=float(100 * H / n),
             FA=FA, FR=FR, esc=float(100 * esc.mean()), miscov=float(100 * np.mean(out["err"])),
             cost=float((C_FA * FA + C_FR * FR + C_H * H + C_HF * esc.sum()) / n),
             dec_yield=float(100 * np.isin(dec[esc], ["A", "R"]).mean()) if esc.any() else 0.0)
    return (r, RES) if ret_res else r


TAU = 1.0


def log_bf_sig(S, n, tau=TAU):
    v = 1 + n * tau ** 2
    return -0.5 * np.log(v) + 0.5 * tau ** 2 * S ** 2 / v + np.log(2.0) + log_ndtr(tau * S / np.sqrt(v))


def log_bf_iso(Svec, n, tau=TAU):
    v = 1 + n * tau ** 2; d = len(Svec)
    return -0.5 * d * np.log(v) + 0.5 * tau ** 2 * float(Svec @ Svec) / v


def signatures(D):
    U = {"lub": np.zeros((len(D["y"]), 2)), "coil": np.zeros((len(D["y"]), 2))}
    for i in range(len(D["y"])):
        g, b, t = D["g"][i], D["b"][i], D["t"][i]
        y0 = YG[gidx(g, b, t, MU_NOM)]
        du = YG[gidx(g, b, t, MU_NOM + 0.04)] - y0
        dt = YG[gidx(g, b, 0.95, MU_NOM)] - YG[gidx(g, b, 1.00, MU_NOM)]
        for k, d in (("lub", du), ("coil", dt)):
            u = d / SCAT; nn = np.linalg.norm(u); U[k][i] = u / nn if nn > 0 else 0
    return U


def trace(D, RES, U, start, method):
    av = np.isfinite(RES[:, 0]); av[:start] = False
    cands = [("lub", k) for k in np.unique(D["lot"][av])] + [("coil", k) for k in np.unique(D["coil"][av])]
    Rr = (D["y"] - D["y"][av].mean(0)) / D["y"][av].std(0) if method == "raw" else RES
    sc = []
    for typ, k in cands:
        mem = (D["lot"] if typ == "lub" else D["coil"]) == k
        d = np.where(mem & av)[0]
        if len(d) < 3: sc.append(-np.inf); continue
        c = np.where(av & ~mem)[0]; c = c[c < d[0]][-len(d):]
        if method in ("raw", "iso"):
            sc.append(log_bf_iso(Rr[d].sum(0), len(d))); continue
        if len(c) < 3:
            S = float((Rr[d] * U[typ][d]).sum()); n = len(d)
        else:
            nd, nc = len(d), len(c); ne = nd * nc / (nd + nc)
            S = ne * float((Rr[d] * U[typ][d]).sum(1).mean() - (Rr[c] * U[typ][c]).sum(1).mean()); n = ne
        sc.append(log_bf_sig(S, n))
    return cands, np.array(sc)


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else "gate"
    seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2,3,4").split(",")]
    out = {}
    if mode == "prep":
        for s in seeds:
            NTR = int(sys.argv[4]) if len(sys.argv) > 4 else 48; N = 1500
            rng = np.random.default_rng(1000 + s); tr = rng.choice(len(PG), NTR, replace=False)
            ro = ROChannel(tr, seed=s); D = stream(N, s)
            MR, SR = ro.predict(D["g"], D["b"], D["t"], np.full(N, MU_NOM))
            np.savez(f"prep_{s}_{NTR}.npz", MR=MR, SR=SR, rank=ro.r, **D)
        sys.exit()
    if mode == "pol":
        import pickle
        NTR = int(sys.argv[4]); z = np.load(f"prep_{seeds[0]}_{NTR}.npz"); D = {k: z[k] for k in z.files}
        pr = (D["MR"], D["SR"])
        V = dict([("Static RO gate", dict(policy="ro_only", filt=False, aci=False, static=True)),
             ("RO + ACI", dict(policy="ro_only", filt=False)),
             ("RO + ACI + residual filter", dict(policy="ro_only", context=False)),
             ("RO + ACI + contextual filter (no physics)", dict(policy="ro_only", physics=False)),
             ("RO + ACI + physics-informed filter", dict(policy="ro_only")),
             ("Escalate all ambiguous", dict(policy="all", budget=1.0)),
             ("Random escalation", dict(policy="random")),
             ("Hold-only VoI", dict(policy="voi")),
             ("Full framework (VoI-R)", dict(policy="voir")),
             ("Hold-only VoI b=0.5", dict(policy="voi", budget=0.5)),
             ("VoI-R b=0.5", dict(policy="voir", budget=0.5)),
             ("Random b=0.5", dict(policy="random", budget=0.5))])
        names = list(V)[int(sys.argv[5].split(":")[0]):int(sys.argv[5].split(":")[1])]
        acc = dict(ro_mae=np.abs(D["y"] - D["MR"]).mean(0).tolist(), hf_mae=np.abs(D["y"] - D["hf"]).mean(0).tolist(),
                   ro_hf_mae=np.abs(D["hf"] - D["MR"]).mean(0).tolist(), rank=int(D["rank"]),
                   ro_cov90=(np.abs(D["y"] - D["MR"]) <= 1.645 * np.sqrt(D["SR"] ** 2 + MEAS ** 2 + SCAT ** 2)).mean(0).tolist())
        res = {"accuracy": acc}
        for nm in names:
            res[nm] = dict(seed=seeds[0], **run(D, pr, seed=seeds[0], **V[nm]))
        json.dump(res, open(f"pol_{seeds[0]}_{NTR}_{sys.argv[5].replace(':','-')}.json", "w"), indent=1)
        sys.exit()
    if mode == "gate":
        N, NTR = 1500, int(sys.argv[4]) if len(sys.argv) > 4 else 48
        V = [("Static RO gate", dict(policy="ro_only", filt=False, aci=False, static=True)),
             ("RO + ACI", dict(policy="ro_only", filt=False)),
             ("RO + ACI + residual filter", dict(policy="ro_only", context=False)),
             ("RO + ACI + contextual filter (no physics)", dict(policy="ro_only", physics=False)),
             ("RO + ACI + physics-informed filter", dict(policy="ro_only")),
             ("Escalate all ambiguous", dict(policy="all", budget=1.0)),
             ("Random escalation", dict(policy="random")),
             ("Hold-only VoI", dict(policy="voi")),
             ("Full framework (VoI-R)", dict(policy="voir")),
             ("Hold-only VoI b=0.5", dict(policy="voi", budget=0.5)),
             ("VoI-R b=0.5", dict(policy="voir", budget=0.5)),
             ("Random b=0.5", dict(policy="random", budget=0.5))]
        for s in seeds:
            rng = np.random.default_rng(1000 + s)
            tr = rng.choice(len(PG), NTR, replace=False)
            ro = ROChannel(tr, seed=s)
            D = stream(N, s)
            pr = ro.predict(D["g"], D["b"], D["t"], np.full(N, MU_NOM))
            acc = dict(ro_mae=np.abs(D["y"] - pr[0]).mean(0).tolist(), hf_mae=np.abs(D["y"] - D["hf"]).mean(0).tolist(),
                       ro_hf_mae=np.abs(D["hf"] - pr[0]).mean(0).tolist(), rank=ro.r, zone=int(len(ZONE)))
            out.setdefault("accuracy", []).append(acc); print(s, acc, flush=True)
            for name, cfg in V:
                m = run(D, pr, seed=s, **cfg); out.setdefault(name, []).append(dict(seed=s, **m))
                print(s, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    else:
        N, NTR = 900, 48
        for typ in ("lub", "coil"):
            for s in seeds:
                rng = np.random.default_rng(2000 + s)
                tr = rng.choice(len(PG), NTR, replace=False); ro = ROChannel(tr, seed=s, nmc=100)
                k = 9 if typ == "lub" else 12
                D = stream(N, 500 + s, fault=(typ, k))
                pr = ro.predict(D["g"], D["b"], D["t"], np.full(N, MU_NOM))
                _, RES = run(D, pr, seed=s, policy="ro_only", ret_res=True, context=False)
                U = signatures(D)
                mem = (D["lot"] if typ == "lub" else D["coil"]) == k
                start = int(np.where(mem)[0][0])
                for meth in ("raw", "iso", "ours"):
                    cands, sc = trace(D, RES, U, start, meth)
                    rank = 1 + int(np.sum(sc > sc[cands.index((typ, k))]))
                    out.setdefault(meth, []).append(dict(type=typ, seed=s, rank=rank, n=len(cands)))
                print(typ, s, [(m, out[m][-1]["rank"]) for m in ("raw", "iso", "ours")], flush=True)
    json.dump(out, open(sys.argv[5] if len(sys.argv) > 5 else f"exp8_{mode}.json", "w"), indent=1)
