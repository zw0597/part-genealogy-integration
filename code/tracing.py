"""Exp. 5: inverse genealogy tracing of injected latent faults.
Evidence: twin-standardised residuals of measured parts (global correction only).
Methods: defect-rate join, raw-quality Bayes factor, covariate-adjusted Lasso,
twin-residual BF without change-point, ours (twin-residual BF + onset profiling)."""
import numpy as np, pickle, json, time, copy, sys, os
from scipy.stats import binom
from sklearn.linear_model import Lasso
import hf_model as hm, line_sim, twin_ops as T

TAU = 1.0
TYPES = ["lot", "tool", "lathe", "lub"]


def entity_table(L):
    """Candidate entities with member index arrays and whether they are time-scoped."""
    ents = []
    for l in range(len(L["lots"])): ents.append(("lot", l, np.where(L["lot"] == l)[0], False))
    for k in range(len(L["tools"])): ents.append(("tool", k, np.where(L["tool"] == k)[0], True))
    for m in range(2): ents.append(("spin", m, np.where(L["spin"] == m)[0], True))
    for m in range(2): ents.append(("lathe", m, np.where(L["lathe"] == m)[0], True))
    for b in range(L["lub"].max() + 1): ents.append(("lub", b, np.where(L["lub"] == b)[0], False))
    for r in range(3): ents.append(("rev", r, np.where(L["rev"] == r)[0], False))
    for c in range(3): ents.append(("crew", c, np.where(L["crew"] == c)[0], False))
    return ents


def log_bf(S, n, tau=TAU, vs=None):
    """Closed-form log Bayes factor for unit-variance residuals with sum S over n parts:
    H1: entity effect beta ~ N(0, vs + tau^2)  vs  H0: beta ~ N(0, vs) (in-control heterogeneity vs),
    summed over QoIs. vs = 0 gives the plain mean-shift Bayes factor."""
    n = np.maximum(n, 0)[..., None] * np.ones(3)
    v0 = np.zeros(3) if vs is None else np.asarray(vs)
    v1 = v0 + tau ** 2
    out = -0.5 * np.log((1 + n * v1) / (1 + n * v0)) + 0.5 * S ** 2 * (v1 / (1 + n * v1) - v0 / (1 + n * v0))
    return np.sum(out, -1)


from scipy.special import log_ndtr
SIG = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/fault_signatures.pkl"), "rb"))
SIG_TYPE = dict(lot="lot", tool="tool", lathe="lathe", lub="lub", spin="tool")


def log_bf_sig_h(S, n, v0, tau=TAU):
    """Signed signature factor with in-control heterogeneity v0 of entity effects along the signature."""
    n = np.maximum(n, 1e-9); v1 = v0 + tau ** 2
    a1, a0 = n * (1 + n * v1), n * (1 + n * v0)
    return (-0.5 * np.log(a1 / a0) - 0.5 * S ** 2 * (1 / a1 - 1 / a0) + np.log(2.0)
            + log_ndtr(S * np.sqrt(v1) / np.sqrt(n * (1 + n * v1)) * np.sqrt(n)))


def log_bf_sig(S, n, tau=TAU):
    """Signed signature Bayes factor: residual mean = a*u with a ~ half-normal(0, tau^2) on the
    physically admissible side; S = sum_i r_i.u, unit noise along u.  Closed form."""
    n = np.maximum(n, 0)
    v = 1 + n * tau ** 2
    return -0.5 * np.log(v) + 0.5 * tau ** 2 * S ** 2 / v + np.log(2.0) + log_ndtr(tau * S / np.sqrt(v))


def signatures_R(scale):
    """Unit fault signatures in the space of the studentised residuals."""
    U = {}
    for t, d in SIG.items():
        u = np.asarray(d) / scale; U[t] = u / np.linalg.norm(u)
    return U


def score_sig(ents, R, avail, U, profile=True):
    """Ours (signature): typed entities are scored along their twin-derived fault signature with a
    signed prior; untyped entities (cell, revision, crew) use the isotropic factor."""
    out = []
    for typ, k, idx, scoped in ents:
        idx = idx[avail[idx]]
        if len(idx) == 0: out.append(-np.inf); continue
        if typ in SIG_TYPE:
            u = U[SIG_TYPE[typ]]; r = R[idx] @ u; cs = np.cumsum(r)
            if scoped and profile:
                G = max(1, len(idx) // 10); starts = np.arange(0, len(idx), G)
                S = cs[-1] - np.concatenate([[0.0], cs[starts[1:] - 1]]); n = len(idx) - starts
                out.append(float(np.max(log_bf_sig(S, n)) - np.log(len(starts))))
            else:
                out.append(float(log_bf_sig(cs[-1], len(idx))))
        else:
            cs = np.cumsum(R[idx], 0)
            if scoped and profile:
                G = max(1, len(idx) // 10); starts = np.arange(0, len(idx), G)
                S = cs[-1][None] - np.vstack([np.zeros(3), cs[starts[1:] - 1]]); n = len(idx) - starts
                out.append(float(np.max(log_bf(S, n)) - np.log(len(starts))))
            else:
                out.append(float(log_bf(cs[-1][None], np.array([len(idx)]))[0]))
    return np.array(out)


def _two_sample(rd, rc):
    """Sufficient statistic of a two-sample mean contrast in unit-variance residual units."""
    nd, nc = len(rd), len(rc)
    neff = nd * nc / (nd + nc)
    diff = rd.mean(0) - rc.mean(0)
    return neff * diff, neff          # 'sum' and 'count' of an equivalent one-sample problem


def score_contrast(ents, R, avail, U, profile=True, min_c=20, vs=None, vsp=None):
    """Ours (matched-contrast signature BF): the descendants of v after onset are contrasted with the
    contemporaneous non-descendants (or, for time-exclusive entities, with the immediately preceding
    window of the same length).  Common-mode drift cancels; typed entities are scored along their
    twin-derived fault signature with a signed prior."""
    N = len(R); out = []
    idx_av = np.where(avail)[0]
    for typ, k, idx, scoped in ents:
        mem = np.zeros(N, bool); mem[idx] = True
        d_all = idx[avail[idx]]
        if len(d_all) < 3: out.append(-np.inf); continue
        if typ == "crew":
            # a crew effect is identifiable only through recurrence over at least two shifts
            seg = np.sum(np.diff(d_all) > 200) + 1
            if seg < 2: out.append(-np.inf); continue
        if scoped and profile:
            G = max(1, len(d_all) // 10); starts = np.arange(0, len(d_all), G)
        else:
            starts = np.array([0])
        best = -np.inf
        for st in starts:
            d = d_all[st:]
            t0, t1 = d[0], d[-1]
            c = idx_av[(idx_av >= t0) & (idx_av <= t1)]; c = c[~mem[c]]
            if len(c) < min_c:                                  # time-exclusive entity: preceding window
                span = t1 - t0 + 1
                c = idx_av[(idx_av >= t0 - span) & (idx_av < t0)]; c = c[~mem[c]]
            if len(c) < min_c: continue
            S, n = _two_sample(R[d], R[c])
            if typ in SIG_TYPE:
                if vsp is not None and vsp.get(typ, 0) > 0 and typ in ("lot", "lub"):
                    val = float(log_bf_sig_h(S @ U[SIG_TYPE[typ]], n, vsp[typ]))
                else:
                    val = float(log_bf_sig(S @ U[SIG_TYPE[typ]], n))
            else:
                val = float(log_bf(S[None], np.array([n]), vs=None if vs is None else vs.get(typ))[0])
            best = max(best, val)
        out.append(best - np.log(len(starts)))
    return np.array(out)


def heterogeneity_sig(ents, R, ref_mask, U, min_n=10):
    """In-control variance of entity effects along each type's signature (method of moments)."""
    out = {}
    for typ, st in SIG_TYPE.items():
        u = U[st]; m, inv = [], []
        for t, k, idx, sc in ents:
            if t != typ: continue
            j = idx[ref_mask[idx]]
            if len(j) >= min_n: m.append(float(R[j] @ u @ np.ones(1)) if False else float((R[j] @ u).mean())); inv.append(1.0 / len(j))
        out[typ] = max(float(np.var(m) - np.mean(inv)), 0.0) if len(m) >= 2 else 0.0
    return out


def heterogeneity(ents, R, ref_mask, min_n=20):
    """Method-of-moments in-control variance of entity effects, per entity type and QoI."""
    vs = {}
    for typ in set(e[0] for e in ents):
        m, inv = [], []
        for t, k, idx, sc in ents:
            if t != typ: continue
            j = idx[ref_mask[idx]]
            if len(j) >= min_n: m.append(R[j].mean(0)); inv.append(1.0 / len(j))
        vs[typ] = np.maximum(np.var(m, 0) - np.mean(inv), 0) if len(m) >= 2 else np.zeros(3)
    return vs


def score_bf(ents, R, avail, onset_grid=None, profile=True, vs=None):
    """R: (N,3) standardised residuals; avail: boolean mask of usable evidence;
    vs: dict type -> in-control heterogeneity (None: plain mean-shift BF)."""
    out = []
    for typ, k, idx, scoped in ents:
        v0 = None if vs is None else vs[typ]
        idx = idx[avail[idx]]
        if len(idx) == 0: out.append(-np.inf); continue
        cs = np.cumsum(R[idx], 0)
        if scoped and profile:
            # onset profiling: evidence from parts after onset tau (suffix sums), penalised by log #grid
            G = max(1, len(idx) // 10)
            starts = np.arange(0, len(idx), G)
            tot = cs[-1]
            S = tot[None] - np.vstack([np.zeros(3), cs[starts[1:] - 1]])
            n = len(idx) - starts
            out.append(float(np.max(log_bf(S, n, vs=v0)) - np.log(len(starts))))
        else:
            out.append(float(log_bf(cs[-1][None], np.array([len(idx)]), vs=v0)[0]))
    return np.array(out)


def score_defect_rate(ents, bad, avail):
    p0 = max(bad[avail].mean(), 1e-4); out = []
    for typ, k, idx, scoped in ents:
        idx = idx[avail[idx]]
        if len(idx) == 0: out.append(0.0); continue
        x = bad[idx].sum()
        out.append(-binom.logsf(x - 1, len(idx), p0) if x > 0 else 0.0)
    return np.array(out)


def score_lasso(ents, Y, X, avail, alpha=0.01):
    idx = np.where(avail)[0]
    D = np.zeros((len(idx), len(ents)))
    pos = {v: j for j, v in enumerate(idx)}
    for e, (typ, k, mem, scoped) in enumerate(ents):
        m = mem[avail[mem]]
        D[[pos[v] for v in m], e] = 1.0
    Xs = (X[idx] - X[idx].mean(0)) / (X[idx].std(0) + 1e-9)
    A = np.hstack([Xs, D])
    sc = np.zeros(len(ents))
    for q in range(3):
        y = (Y[idx, q] - Y[idx, q].mean()) / (Y[idx, q].std() + 1e-12)
        co = Lasso(alpha=alpha, max_iter=5000).fit(A, y).coef_[X.shape[1]:]
        sc += np.abs(co)
    return sc


def twin_heterogeneity(O, scale):
    """In-control heterogeneity of entity effects from the checkpoint state of the twin,
    in units of the studentised residual (scale = residual denominator * s_ref)."""
    F = O["frz"]; mu = F["mu"]
    lot = mu[:, F["o_l"] + F["seen_lot"]]; tool = mu[:, F["o_t"] + F["seen_tool"]]
    lub = mu[:, F["o_b"] + F["seen_lub"]]; lat = mu[:, F["o_j"]:F["o_l"]]
    v = dict(lot=lot.var(1), tool=tool.var(1) / 3.0, lub=lub.var(1), lathe=lat.var(1))
    out = {k: vv / scale ** 2 for k, vv in v.items()}
    for k in ("spin", "rev", "crew"): out[k] = np.zeros(3)
    return out


def ranks(score, true_e, same=None):
    """Rank of the true entity; entities whose evidence set coincides with the
    true entity's (indistinguishable by Proposition) are merged with it."""
    better = score > score[true_e]
    if same is not None: better &= ~same
    return int(better.sum()) + 1


def inject(L, ftype, rng, plant_cache):
    """Return a modified copy of the plant output and (entity type, id, onset index)."""
    Lf = dict(L); Y = L["Yplant"].copy()
    hp, ep, sp = plant_cache
    if ftype == "lot":
        l = int(rng.integers(4, len(L["lots"]) - 2)); idx = np.where(L["lot"] == l)[0]
        Xt = L["Xtrue"][idx].copy(); Xt[:, 5] *= (1 - rng.uniform(0.06, 0.09)); Xt[:, 6] -= 0.010
        h, e, s = line_sim.batch_fields(Xt, L["wg"][idx], nproc=2, chunk=150)
        Y[idx] = line_sim.plant_qoi(Xt, L["wg"][idx], L["el"][idx], L["ecc"][idx], L["meas_noise"][idx], h, e, s)
        return Y, ("lot", l), idx[0]
    if ftype == "tool":
        k = int(rng.integers(2, len(L["tools"]) - 2)); idx = np.where(L["tool"] == k)[0]
        on = int(rng.integers(len(idx) // 5, len(idx) // 2)); sel = idx[on:]
        amp = np.full(len(sel), rng.uniform(0.010, 0.016))
        Y[sel] = line_sim.plant_qoi(L["Xtrue"][sel], L["wg"][sel], L["el"][sel], L["ecc"][sel], L["meas_noise"][sel],
                                    hp[sel].astype(float), ep[sel].astype(float), sp[sel].astype(float), ripple=amp)
        return Y, ("tool", k), sel[0]
    if ftype == "lathe":
        m = int(rng.integers(0, 2)); on = int(rng.integers(2000, 9000))
        sel = np.where((L["lathe"] == m) & (L["i"] >= on))[0]
        el = L["el"].copy(); el[sel] = rng.uniform(0.022, 0.030)
        Y[sel] = line_sim.plant_qoi(L["Xtrue"][sel], L["wg"][sel], el[sel], L["ecc"][sel], L["meas_noise"][sel],
                                    hp[sel].astype(float), ep[sel].astype(float), sp[sel].astype(float))
        return Y, ("lathe", m), sel[0]
    if ftype == "lub":
        b = int(rng.integers(2, L["lub"].max() - 1)); idx = np.where(L["lub"] == b)[0]
        Xt = L["Xtrue"][idx].copy(); Xt[:, 7] += rng.uniform(0.02, 0.03)
        h, e, s = line_sim.batch_fields(Xt, L["wg"][idx], nproc=2, chunk=450)
        Y[idx] = line_sim.plant_qoi(Xt, L["wg"][idx], L["el"][idx], L["ecc"][idx], L["meas_noise"][idx], h, e, s)
        return Y, ("lub", b), idx[0]


def run(nrep=25, H=600, seed=5, types=None, out="results/exp5_tracing.json"):
    L = T.load_line(); ro, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    ents = entity_table(L); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng(seed)
    plant_cache = L["plant_fields"]
    res = {m: {t: [] for t in TYPES} for m in ["Defect-rate join", "Raw-quality BF", "Covariate Lasso",
                                               "Twin-residual BF (no onset)", "Twin-residual BF (isotropic)", "Ours"]}
    delays = {m: {t: [] for t in TYPES} for m in ["Raw-quality BF", "Twin-residual BF (isotropic)", "Ours"]}
    example = None
    rngs = {t: np.random.default_rng([seed, j]) for j, t in enumerate(TYPES)}
    for t in (types or TYPES):
        rng = rngs[t]
        for rep in range(nrep):
            Y, (ft, fid), on = inject(L, t, rng, plant_cache)
            Lf = dict(L); Lf["Yplant"] = Y
            fz = max(300, int(1000 * np.floor((on - 100) / 1000)))
            O = T.run_gate(Lf, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=rep, freeze_at=fz))
            meas_ = O["meas"].copy(); meas_[:300] = False
            Rf = np.nan_to_num(O["rf"]); m1 = meas_.copy(); m1[:fz] = False; m1[on:] = False
            if m1.sum() < 30: m1 = meas_.copy(); m1[:fz] = False; m1[fz + 400:] = False
            R = (Rf - Rf[m1].mean(0)) / Rf[m1].std(0)
            postfz = np.arange(len(Y)) >= fz          # checkpoint residuals exist only after the checkpoint
            vsT = twin_heterogeneity(O, np.nanmedian(O["rf_den"][m1], 0) * Rf[m1].std(0))
            Rg = np.nan_to_num(O["rg"]); m0 = meas_.copy(); m0[fz:] = False
            Rg = (Rg - Rg[m0].mean(0)) / Rg[m0].std(0)
            te = key[(ft, fid)]
            ref = np.arange(300, min(on, 2300))
            ref = ref[O["meas"][ref]] if len(ref) > 50 else np.where(O["meas"])[0][:1000]
            Z = (Y - Y[ref].mean(0)) / Y[ref].std(0)
            bad = ~hm.conform(Y)
            av = O["meas"].copy(); av[:300] = False; av[on + H:] = False
            refm = O["meas"].copy(); refm[:300] = False; refm[on:] = False
            vsR = heterogeneity(ents, Rg, m0); vsZ = heterogeneity(ents, Z, refm)
            win = av.copy(); win[:on] = False
            tset = set(np.where(win)[0][np.isin(np.where(win)[0], ents[te][2])])
            same = np.array([set(np.where(win)[0][np.isin(np.where(win)[0], e[2])]) == tset for e in ents])
            def avail_at(h, fz=fz):
                a = O["meas"].copy(); a[:300] = False; a[on + h:] = False; return a
            res["Defect-rate join"][t].append(ranks(score_defect_rate(ents, bad, av), te, same))
            res["Raw-quality BF"][t].append(ranks(score_bf(ents, Z, av, vs=vsZ), te, same))
            res["Covariate Lasso"][t].append(ranks(score_lasso(ents, Y, L["Xrec"][:, :10], av), te, same))
            res["Twin-residual BF (no onset)"][t].append(ranks(score_bf(ents, R, av & postfz, profile=False), te, same))
            res["Twin-residual BF (isotropic)"][t].append(ranks(score_bf(ents, R, av & postfz), te, same))
            Usig = signatures_R(np.nanmedian(O["rf_den"][m1], 0) * Rf[m1].std(0))
            refC = meas_ & (np.arange(len(Y)) < on) & (np.arange(len(Y)) >= 300)
            vsC = heterogeneity(ents, R, m1 | refC, min_n=10)
            ours = lambda a_: score_contrast(ents, R, a_, Usig, vs=vsC)
            res["Ours"][t].append(ranks(ours(av & postfz), te, same))
            if os.environ.get("ALT"): print("  alt(no vs)", ranks(score_bf(ents, R, av), te, same), {k: np.round(v, 2) for k, v in vsT.items()})
            # detection delay: first horizon at which true entity is top-1 with posterior > 0.9 and stays
            for m, Rm, vv in [("Raw-quality BF", Z, vsZ), ("Twin-residual BF (isotropic)", R, None), ("Ours", R, None)]:
                dl = np.nan; hist = []
                for h in range(50, 1501, 50):
                    if m == "Ours":
                        s = ours(avail_at(h) & postfz)
                    else:
                        s = score_bf(ents, Rm, avail_at(h) & (postfz if m != "Raw-quality BF" else True), vs=vv)
                    pst = np.exp(s - s.max()); pst /= pst.sum()
                    pg = pst[same | (np.arange(len(pst)) == te)].sum()
                    ok = (ranks(s, te, same) == 1) and (pg > 0.9); hist.append((h, float(pg), ok))
                for jj in range(len(hist)):
                    if all(x[2] for x in hist[jj:]): dl = hist[jj][0]; break
                delays[m][t].append(dl)
                if example is None and m == "Ours" and t == "tool":
                    pass
            if t == "tool" and rep == 0:
                # posterior trajectories of the top candidates for the example figure
                traj = []
                for h in range(25, 1201, 25):
                    s = ours(avail_at(h) & postfz); pst = np.exp(s - s.max()); pst /= pst.sum()
                    traj.append(pst)
                traj = np.array(traj); top = np.argsort(-traj.max(0))[:6]
                example = dict(h=list(range(25, 1201, 25)), post={"%s-%d" % (ents[j][0], ents[j][1]): traj[:, j].tolist() for j in top},
                               true="%s-%d" % (ft, fid), onset=int(on))
                sraw = []
                for h in range(25, 1201, 25):
                    s = score_bf(ents, Z, avail_at(h), vs=vsZ); pst = np.exp(s - s.max()); pst /= pst.sum(); sraw.append(pst[te])
                example["raw_true"] = sraw
            print(t, rep, {m: res[m][t][-1] for m in res}, "delay", {m: delays[m][t][-1] for m in delays}, flush=True)
    json.dump(dict(ranks=res, delays=delays, example=example, n_entities=len(ents)), open(out, "w"), indent=1)


def scalability():
    """Query latency of incremental-aggregate tracing vs naive recomputation."""
    import pandas as pd
    out = []
    rng = np.random.default_rng(0)
    for N in [10 ** 4, 3 * 10 ** 4, 10 ** 5, 3 * 10 ** 5, 10 ** 6]:
        n_lot, n_tool, n_lub = N // 250, N // 600, N // 900
        lot = np.arange(N) // 250; tool = (np.arange(N) // 600); lub = np.arange(N) // 900
        R = rng.standard_normal((N, 3)); meas = rng.random(N) < 0.2
        t0 = time.perf_counter()
        # incremental aggregates: per-entity prefix sums of residuals over measured parts (maintained online)
        agg = {}
        for name, lab in [("lot", lot), ("tool", tool), ("lub", lub)]:
            m = meas
            order = np.argsort(lab[m], kind="stable")
            agg[name] = (lab[m][order], np.cumsum(R[m][order], 0))
        t_build = time.perf_counter() - t0
        # query: 50 nonconforming parts at the end -> ancestors -> score candidates
        q = rng.choice(np.arange(N - 3000, N), 50, replace=False)
        reps = 20; t0 = time.perf_counter()
        for _ in range(reps):
            cands = {("lot", int(v)) for v in lot[q]} | {("tool", int(v)) for v in tool[q]} | {("lub", int(v)) for v in lub[q]}
            sc = []
            for (name, v) in cands:
                lab, cs = agg[name]
                a, b = np.searchsorted(lab, v), np.searchsorted(lab, v, side="right")
                if b > a:
                    S = cs[b - 1] - (cs[a - 1] if a > 0 else 0); sc.append(log_bf(S[None], np.array([b - a]))[0])
        t_inc = (time.perf_counter() - t0) / reps
        df = pd.DataFrame(dict(lot=lot, tool=tool, lub=lub, r0=R[:, 0], r1=R[:, 1], r2=R[:, 2], m=meas))
        t0 = time.perf_counter()
        for _ in range(3):
            d = df[df.m]
            for name in ["lot", "tool", "lub"]:
                g = d.groupby(name)[["r0", "r1", "r2"]].agg(["sum", "count"])
        t_naive = (time.perf_counter() - t0) / 3
        out.append(dict(N=N, nodes=int(N + n_lot + n_tool + n_lub), build_s=t_build, query_ms=1e3 * t_inc, naive_ms=1e3 * t_naive))
        print(out[-1], flush=True)
    json.dump(out, open("results/exp5_scal.json", "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "scal":
        scalability()
    else:
        tp = sys.argv[2].split(",") if len(sys.argv) > 2 else None
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 25, types=tp,
            out=sys.argv[3] if len(sys.argv) > 3 else "results/exp5_tracing.json")
