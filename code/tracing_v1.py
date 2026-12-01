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


def run(nrep=25, H=600, seed=5):
    L = T.load_line(); ro, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    ents = entity_table(L); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng(seed)
    plant_cache = L["plant_fields"]
    res = {m: {t: [] for t in TYPES} for m in ["Defect-rate join", "Raw-quality BF", "Covariate Lasso",
                                               "Twin-residual BF (no onset)", "Ours"]}
    delays = {m: {t: [] for t in TYPES} for m in ["Raw-quality BF", "Ours"]}
    example = None
    for t in TYPES:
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
            res["Ours"][t].append(ranks(score_bf(ents, R, av & postfz), te, same))
            if os.environ.get("ALT"): print("  alt(no vs)", ranks(score_bf(ents, R, av), te, same), {k: np.round(v, 2) for k, v in vsT.items()})
            # detection delay: first horizon at which true entity is top-1 with posterior > 0.9 and stays
            for m, Rm, vv in [("Raw-quality BF", Z, vsZ), ("Ours", R, None)]:
                dl = np.nan; hist = []
                for h in range(50, 1501, 50):
                    s = score_bf(ents, Rm, avail_at(h) & (postfz if m == "Ours" else True), vs=vv); pst = np.exp(s - s.max()); pst /= pst.sum()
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
                    s = score_bf(ents, R, avail_at(h) & postfz); pst = np.exp(s - s.max()); pst /= pst.sum()
                    traj.append(pst)
                traj = np.array(traj); top = np.argsort(-traj.max(0))[:6]
                example = dict(h=list(range(25, 1201, 25)), post={"%s-%d" % (ents[j][0], ents[j][1]): traj[:, j].tolist() for j in top},
                               true="%s-%d" % (ft, fid), onset=int(on))
                sraw = []
                for h in range(25, 1201, 25):
                    s = score_bf(ents, Z, avail_at(h), vs=vsZ); pst = np.exp(s - s.max()); pst /= pst.sum(); sraw.append(pst[te])
                example["raw_true"] = sraw
            print(t, rep, {m: res[m][t][-1] for m in res}, "delay", {m: delays[m][t][-1] for m in delays}, flush=True)
    json.dump(dict(ranks=res, delays=delays, example=example, n_entities=len(ents)), open("results/exp5_tracing.json", "w"), indent=1)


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
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
