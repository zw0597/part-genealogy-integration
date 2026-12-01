"""Protocol 23, part T23: runs of gauged nonconforming parts as investigation triggers, with null investigations."""
import numpy as np
import hf_model as hm
import tracing as TR
import tracing_alarm as TA
import tracing_cal as TC
import twin_ops as T

WIN, START, RESTART = 200, 300, 1000


def triggers(O, Y, cstar):
    nc = (~hm.conform(Y)) & O["meas"]; cs = np.concatenate([[0], np.cumsum(nc)]); out = []; t = START + WIN
    N = len(Y)
    while t < N:
        if cs[t] - cs[t - WIN] >= cstar:
            out.append(int(t)); t += RESTART
        else:
            t += 1
    return out


def max_count(O, Y):
    nc = (~hm.conform(Y)) & O["meas"]; cs = np.concatenate([[0], np.cumsum(nc)])
    return int(max(cs[t] - cs[t - WIN] for t in range(START + WIN, len(Y))))


def counts_profile(O, Y, cmax=40):
    """Number of trigger episodes per stream for every candidate threshold c (for calibrating c*)."""
    return {c: len(triggers(O, Y, c)) for c in range(1, cmax + 1)}


def query(L, O, Y, ents, tq, te=None, on=None):
    c = TA.ckpt_for(tq); sc, info = TA.trace_at(L, O, Y, ents, tq, c, 0)
    rec = dict(tq=int(tq), ckpt=int(c), scores={m: TC._vec(v) for m, v in sc.items()})
    if te is not None:
        meas = O["meas"]; ar = np.arange(len(Y)); win = meas & (ar >= max(on, 300)) & (ar < info["tq"])
        wi = np.where(win)[0]; tset = set(wi[np.isin(wi, ents[te][2])])
        rec["same"] = [j for j, e in enumerate(ents) if set(wi[np.isin(wi, e[2])]) == tset]; rec["true"] = int(te)
        rec["ranks"] = {m: TR.ranks(v, te, np.isin(np.arange(len(ents)), rec["same"])) for m, v in sc.items()}
    return rec


def run_null(seed, cstars):
    L, P = TC.load("base"); ents = TR.entity_table(L); Y = L["Yplant"]
    O = T.run_gate(L, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=seed, checkpoints=TA.CKPT))
    prof = counts_profile(O, Y)
    qs = {c: [query(L, O, Y, ents, t) for t in triggers(O, Y, c)] for c in cstars}
    return dict(seed=seed, profile=prof, queries={str(c): v for c, v in qs.items()})


def run_fault(t, m, sseed, nrep, cstars):
    L, P = TC.load("base"); ents = TR.entity_table(L); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng([sseed, TR.TYPES.index(t), int(10 * m)]); out = []
    for rep in range(nrep):
        Y, (ft, fid), on = TC.inject_scaled(L, t, rng, m)
        Lf = dict(L); Lf["Yplant"] = Y; te = key[(ft, fid)]
        O = T.run_gate(Lf, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=rep, checkpoints=TA.CKPT))
        rec = dict(type=t, m=m, rep=rep, onset=int(on), by_c={})
        for c in cstars:
            tr = triggers(O, Y, c); pre = [x for x in tr if x < on]; post = [x for x in tr if x >= on]
            rec["by_c"][str(c)] = dict(null=[query(L, O, Y, ents, x) for x in pre],
                                       fault=(query(L, O, Y, ents, post[0], te, on) if post else None),
                                       delay=(post[0] - on if post else None))
        out.append(rec); print("F", t, m, rep, {c: v["delay"] for c, v in rec["by_c"].items()}, flush=True)
    return out
