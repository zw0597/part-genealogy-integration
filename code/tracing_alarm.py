"""Protocol 9 (SUPPLEMENT_PROTOCOL_9.md): tracing without knowledge of the fault onset.
(Alarm by a scan of the isotropic matched-contrast factor; see the protocol amendment.)

The twin keeps validated checkpoints on a fixed schedule (part 300, then every 1000 parts). Every 100
parts a scan computes the largest isotropic matched-contrast log Bayes factor over all candidate entities
on the residuals of the last checkpoint that is at least 1000 parts old; an alarm is raised when it exceeds
a threshold calibrated on no-fault streams. Tracing then uses the same checkpoint, standardises with its
out-of-sample validation statistics, takes the reference data of the baselines from the parts before the
checkpoint, and scores the evidence up to the query time t_q = t_alarm + Hq. The true onset is used only to
score the result (rank of the true entity, detection delay, merging of entities whose evidence coincides
with that of the true entity).
"""
import json
import pickle
import sys

import numpy as np

import tracing as TR
import tracing_bb as BB
import twin_ops as T

CKPT = (300,) + tuple(range(1000, 12000, 1000))
K_CUSUM = 0.5
GUARD = 100
METHODS = ("Raw-quality BF", "Black-box residual BF (GBM)", "Twin-residual BF (isotropic)",
           "Twin-residual BF (isotropic, contrast)", "Ours")


# ----------------------------------------------------------------------------- monitoring
def validation_stats(O, c):
    """Out-of-sample residual mean and s.d. used to standardise the residuals of checkpoint c: those of the
    previous checkpoint over the period that ends at c (for c = 300, the first 400 gauged parts after it)."""
    meas = O["meas"]; ks = sorted(O["ckpt"])
    j = ks.index(c)
    if j == 0:
        idx = np.where(meas)[0]; idx = idx[idx >= c][:400]; r = O["ckpt"][c]["rf"][idx]
    else:
        p = ks[j - 1]; idx = np.where(meas)[0]; idx = idx[(idx >= p) & (idx < c)]; r = O["ckpt"][p]["rf"][idx]
    return r.mean(0), r.std(0)


def ckpt_for(t, lag=1000):
    """Checkpoint used at time t: the last one at least `lag` parts old (part 300 before that)."""
    cs = [c for c in CKPT if c <= t - lag]
    return cs[-1] if cs else CKPT[0]


def standardised(O, c):
    m, s = validation_stats(O, c)
    return np.nan_to_num((O["ckpt"][c]["rf"] - m) / s)


def validation_heterogeneity(O, ents, c):
    """In-control heterogeneity of entity effects at checkpoint c, from the out-of-sample residuals of the
    previous checkpoint over the period ending at c (natural lot, tool and batch scatter)."""
    ks = sorted(O["ckpt"]); j = ks.index(c); N = len(O["meas"]); ar = np.arange(N)
    if j == 0:
        mask = O["meas"] & (ar >= c) & (ar < c + 700); p = c
    else:
        p = ks[j - 1]; mask = O["meas"] & (ar >= p) & (ar < c)
    return TR.heterogeneity(ents, standardised(O, p), mask, min_n=10)


def scan(O, ents, h=None, step=100, start=1100, lag=1000):
    """Monitor: every `step` parts, the largest isotropic matched-contrast log Bayes factor over all candidate
    entities, on the gauged residuals of the checkpoint ckpt_for(t) from that checkpoint to t. Drift common
    to all parts cancels in the contrast. Returns the trajectory, or the first alarm (t, checkpoint) if h is given."""
    N = len(O["meas"]); ar = np.arange(N); cache = {}; traj = []
    for t in range(start, N + 1, step):
        c = ckpt_for(t, lag)
        if c not in cache:
            cache[c] = (standardised(O, c), validation_heterogeneity(O, ents, c))
        av = O["meas"] & (ar >= c) & (ar < t)
        v = float(np.max(score_contrast_iso(ents, cache[c][0], av, vs=cache[c][1])))
        traj.append((t, c, v))
        if h is not None and v > h:
            return traj, (t, c)
    return traj, None


# ----------------------------------------------------------------------------- scoring
def score_contrast_iso(ents, R, avail, vs=None, min_c=20):
    """Ablation: matched contrast with the isotropic factor for every entity (no signatures)."""
    saved = dict(TR.SIG_TYPE); TR.SIG_TYPE.clear()
    try:
        return TR.score_contrast(ents, R, avail, None, vs=vs, min_c=min_c)
    finally:
        TR.SIG_TYPE.update(saved)


def posterior_top(score):
    """Posterior of the best candidate with H0 (prior 1/2) and a uniform prior over the candidates."""
    s = np.where(np.isfinite(score), score, -np.inf); K = int(np.isfinite(score).sum())
    m = max(0.0, float(s.max()))
    w = np.exp(s - m) / K
    return float(w.max() / (0.5 * np.exp(-m) * 2 + w.sum()))   # P(top | D) with P(H0)=P(H1)=1/2


def trace_at(L, O, Y, ents, ta, c, Hq):
    """All tracing scores for an alarm at ta raised with checkpoint c; evidence up to ta + Hq."""
    N = len(Y); meas = O["meas"]; ar = np.arange(N)
    tq = min(N, ta + Hq)
    R = standardised(O, c)
    av = meas & (ar >= 300) & (ar < tq)
    post = ar >= c
    refm = meas & (ar >= 300) & (ar < c)                      # reference before the checkpoint
    ref = np.where(refm)[0]
    if len(ref) < 50:
        ref = np.where(meas)[0][:1000]; refm = np.zeros(N, bool); refm[ref] = True
    Z = (Y - Y[ref].mean(0)) / Y[ref].std(0)
    vsZ = TR.heterogeneity(ents, Z, refm)
    den = O["ckpt"][c]["den"]; Rf = O["ckpt"][c]["rf"]
    sel = meas & (ar >= c) & (ar < min(tq, c + 400))
    Usig = TR.signatures_R(np.nanmedian(den[sel], 0) * np.nanstd(Rf[sel], 0))
    vsC = TR.heterogeneity(ents, R, refm, min_n=10)
    Rb = BB.blackbox_residuals(Y, L["Xrec"], ref)
    vsB = TR.heterogeneity(ents, Rb, refm)
    sc = {"Raw-quality BF": TR.score_bf(ents, Z, av, vs=vsZ),
          "Black-box residual BF (GBM)": TR.score_bf(ents, Rb, av, vs=vsB),
          "Twin-residual BF (isotropic)": TR.score_bf(ents, R, av & post),
          "Twin-residual BF (isotropic, contrast)": score_contrast_iso(ents, R, av & post, vs=vsC),
          "Ours": TR.score_contrast(ents, R, av & post, Usig, vs=vsC)}
    return sc, dict(ckpt=int(c), tq=int(tq))


def alarms(O, ents, h, step=100):
    """All alarms of a stream: after an alarm (investigated, then closed) the scan restarts 1000 parts later."""
    out = []; start = 1100; N = len(O["meas"])
    while start <= N:
        _, a = scan(O, ents, h, step=step, start=start)
        if a is None:
            break
        out.append(a); start = a[0] + 1000
    return out


def calibrate(L, P, seeds):
    """Threshold h: 90th percentile over no-fault streams of the maximal scan statistic."""
    ents = TR.entity_table(L); mx = []
    for s_ in seeds:
        O = T.run_gate(L, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=s_, checkpoints=CKPT))
        traj, _ = scan(O, ents); mx.append(max(v for _, _, v in traj))
    return float(np.quantile(mx, 0.9)), mx


def run_type(t, nrep, seed, h, line="data/line_base.pkl", ro_path="data/ro_podgp200.pkl", Hqs=(0, 300)):
    L = T.load_line(line)
    if line == "data/line_base.pkl":
        ro, P = pickle.load(open(ro_path, "rb"))
    else:
        ro, _ = pickle.load(open(ro_path, "rb")); P = ro.predict(L["Xrec"])
    ents = TR.entity_table(L); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng([seed, TR.TYPES.index(t)])
    out = []
    for rep in range(nrep):
        Y, (ft, fid), on = TR.inject(L, t, rng, L["plant_fields"])
        Lf = dict(L); Lf["Yplant"] = Y
        O = T.run_gate(Lf, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=rep, checkpoints=CKPT))
        al = alarms(O, ents, h)
        pre = [x for x in al if x[0] <= on]; post = [x for x in al if x[0] > on]
        rec = dict(type=t, rep=rep, onset=int(on), false_alarms_before=len(pre), detected=bool(post))
        if post:
            ta, c = post[0]
            rec.update(alarm=int(ta), delay=int(ta - on))
            te = key[(ft, fid)]
            for Hq in Hqs:
                sc, info = trace_at(L, O, Y, ents, ta, c, Hq)
                meas = O["meas"]; ar = np.arange(len(Y))
                win = meas & (ar >= max(on, 300)) & (ar < info["tq"])
                wi = np.where(win)[0]
                tset = set(wi[np.isin(wi, ents[te][2])])
                same = np.array([set(wi[np.isin(wi, e[2])]) == tset for e in ents])
                rec["Hq%d" % Hq] = dict(ckpt=info["ckpt"], ckpt_after_onset=bool(info["ckpt"] > on),
                                        ranks={m: TR.ranks(sc[m], te, same) for m in METHODS},
                                        p_top={m: posterior_top(sc[m]) for m in ("Ours", "Twin-residual BF (isotropic)")},
                                        top_true={m: bool(np.argmax(np.where(np.isfinite(sc[m]), sc[m], -np.inf)) == te
                                                          or same[np.argmax(np.where(np.isfinite(sc[m]), sc[m], -np.inf))])
                                                  for m in ("Ours", "Twin-residual BF (isotropic)")})
        out.append(rec)
        print(t, rep, rec.get("delay"), {k: v["ranks"] for k, v in rec.items() if k.startswith("Hq")}, flush=True)
    return out


def run_null(seeds, h, line="data/line_base.pkl", ro_path="data/ro_podgp200.pkl"):
    """No-fault streams: false alarms per stream and the attribution that tracing would make after each."""
    L = T.load_line(line)
    if line == "data/line_base.pkl":
        ro, P = pickle.load(open(ro_path, "rb"))
    else:
        ro, _ = pickle.load(open(ro_path, "rb")); P = ro.predict(L["Xrec"])
    ents = TR.entity_table(L); out = []
    for s in seeds:
        O = T.run_gate(L, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=s, checkpoints=CKPT))
        al = alarms(O, ents, h); rec = dict(seed=s, alarms=[int(a[0]) for a in al], attributions=[])
        for ta, c in al:
            sc, info = trace_at(L, O, L["Yplant"], ents, ta, c, 300)
            rec["attributions"].append({m: posterior_top(sc[m]) for m in ("Ours", "Twin-residual BF (isotropic)")})
        out.append(rec); print("null", s, rec, flush=True)
    return out
