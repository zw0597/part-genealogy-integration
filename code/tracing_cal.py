"""Protocol 21 (paper B), parts C21 and D21: complaint-triggered tracing with stored score vectors (for posterior
calibration and conformal candidate sets) and detection power of the onset-free scan versus fault magnitude."""
import pickle
import numpy as np
import line_sim
import tracing as TR
import tracing_alarm as TA
import twin_ops as T

LINES = {"base": "data/line_base.pkl", "s71": "data/line_s71.pkl", "s72": "data/line_s72.pkl", "s73": "data/line_s73.pkl",
         "s74": "data/line_s74.pkl", "s75": "data/line_s75.pkl", "s76": "data/line_s76.pkl"}


def load(line):
    L = T.load_line(LINES[line])
    if line == "base":
        _, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    else:
        ro, _ = pickle.load(open("data/ro_podgp200.pkl", "rb")); P = ro.predict(L["Xrec"])
    return L, P


def inject_scaled(L, ftype, rng, m=1.0):
    """Fault generator of tracing.inject with the injected change multiplied by m (m = 1 reproduces it)."""
    Y = L["Yplant"].copy(); hp, ep, sp = L["plant_fields"]
    if ftype == "lot":
        l = int(rng.integers(4, len(L["lots"]) - 2)); idx = np.where(L["lot"] == l)[0]
        Xt = L["Xtrue"][idx].copy(); Xt[:, 5] *= (1 - m * rng.uniform(0.06, 0.09)); Xt[:, 6] -= m * 0.010
        h, e, s = line_sim.batch_fields(Xt, L["wg"][idx], nproc=2, chunk=150)
        Y[idx] = line_sim.plant_qoi(Xt, L["wg"][idx], L["el"][idx], L["ecc"][idx], L["meas_noise"][idx], h, e, s)
        return Y, ("lot", l), idx[0]
    if ftype == "tool":
        k = int(rng.integers(2, len(L["tools"]) - 2)); idx = np.where(L["tool"] == k)[0]
        on = int(rng.integers(len(idx) // 5, len(idx) // 2)); sel = idx[on:]
        amp = np.full(len(sel), m * rng.uniform(0.010, 0.016))
        Y[sel] = line_sim.plant_qoi(L["Xtrue"][sel], L["wg"][sel], L["el"][sel], L["ecc"][sel], L["meas_noise"][sel],
                                    hp[sel].astype(float), ep[sel].astype(float), sp[sel].astype(float), ripple=amp)
        return Y, ("tool", k), sel[0]
    if ftype == "lathe":
        mm = int(rng.integers(0, 2)); on = int(rng.integers(2000, 9000))
        sel = np.where((L["lathe"] == mm) & (L["i"] >= on))[0]
        el = L["el"].copy(); el0 = el[sel].copy(); el[sel] = el0 + m * (rng.uniform(0.022, 0.030) - el0)
        Y[sel] = line_sim.plant_qoi(L["Xtrue"][sel], L["wg"][sel], el[sel], L["ecc"][sel], L["meas_noise"][sel],
                                    hp[sel].astype(float), ep[sel].astype(float), sp[sel].astype(float))
        return Y, ("lathe", mm), sel[0]
    if ftype == "lub":
        b = int(rng.integers(2, L["lub"].max() - 1)); idx = np.where(L["lub"] == b)[0]
        Xt = L["Xtrue"][idx].copy(); Xt[:, 7] += m * rng.uniform(0.02, 0.03)
        h, e, s = line_sim.batch_fields(Xt, L["wg"][idx], nproc=2, chunk=450)
        Y[idx] = line_sim.plant_qoi(Xt, L["wg"][idx], L["el"][idx], L["ecc"][idx], L["meas_noise"][idx], h, e, s)
        return Y, ("lub", b), idx[0]


def _vec(s):
    return [None if not np.isfinite(x) else float(x) for x in s]


def run_C(line, t, sseed, nrep):
    """Complaint-triggered queries: t_q = onset + U{300..900}; checkpoint by the onset-free rule of protocol 9."""
    L, P = load(line); ents = TR.entity_table(L); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng([sseed, TR.TYPES.index(t)]); out = []
    for rep in range(nrep):
        Y, (ft, fid), on = TR.inject(L, t, rng, L["plant_fields"])
        lat = int(rng.integers(300, 901)); tq = min(len(Y) - 1, int(on) + lat)
        Lf = dict(L); Lf["Yplant"] = Y
        O = T.run_gate(Lf, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=rep, checkpoints=TA.CKPT))
        c = TA.ckpt_for(tq); sc, info = TA.trace_at(L, O, Y, ents, tq, c, 0)
        meas = O["meas"]; ar = np.arange(len(Y)); win = meas & (ar >= max(on, 300)) & (ar < info["tq"])
        wi = np.where(win)[0]; te = key[(ft, fid)]; tset = set(wi[np.isin(wi, ents[te][2])])
        same = [j for j, e in enumerate(ents) if set(wi[np.isin(wi, e[2])]) == tset]
        out.append(dict(line=line, type=t, rep=rep, onset=int(on), tq=int(tq), latency=lat, ckpt=int(c), true=te, same=same,
                        n_evidence=int(len(tset)), scores={m: _vec(v) for m, v in sc.items()},
                        ranks={m: TR.ranks(v, te, np.isin(np.arange(len(ents)), same)) for m, v in sc.items()},
                        p_top_ours=TA.posterior_top(sc["Ours"]), p_top_iso=TA.posterior_top(sc["Twin-residual BF (isotropic)"])))
        print("C", line, t, rep, out[-1]["ranks"], flush=True)
    return out


def run_D(t, m, sseed, nrep, h):
    L, P = load("base"); ents = TR.entity_table(L)
    rng = np.random.default_rng([sseed, TR.TYPES.index(t), int(10 * m)]); out = []
    for rep in range(nrep):
        Y, (ft, fid), on = inject_scaled(L, t, rng, m)
        Lf = dict(L); Lf["Yplant"] = Y
        O = T.run_gate(Lf, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=rep, checkpoints=TA.CKPT))
        al = TA.alarms(O, ents, h); post = [a for a in al if a[0] > on]
        out.append(dict(type=t, m=m, rep=rep, onset=int(on), n_parts=len(Y), false_alarms_before=sum(a[0] <= on for a in al),
                        delay=(int(post[0][0] - on) if post else None)))
        print("D", t, m, rep, out[-1]["delay"], flush=True)
    return out
