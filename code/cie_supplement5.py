"""Fifth pre-specified protocol (SUPPLEMENT_PROTOCOL_5.md). Run from code/:
python cie_supplement5.py [Q|Q2|Q3|Rt|Re|S ...] [--workers N]   (resumable; Re needs Rt)"""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import twin_ops as twin

OUT = Path("results/supp5")
BASE = dict(budget=0.05, refresh=True, refresh_audit=True, shadow=True, risk_voi=True, policy="voi",
            observable_events=True, adm="value")
ARMS = {"norefresh": dict(refresh=False), "ung_min": dict(refresh_var="min"),
        "ung_post": dict(refresh_var="post"), "ung_add": dict(refresh_var="add"),
        "safe_post": dict(refresh_var="post", refresh_gate=True), "safe_add": dict(refresh_var="add", refresh_gate=True)}
QGRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
FILTERS = {"global_kf": dict(context=False, decompose=False), "contextual_kf": dict(context=True, decompose=False),
           "decomposed": dict(context=True, decompose=True)}


def costs():
    twin.C_FA, twin.C_FR, twin.C_H, twin.C_HF = 50.0, 5.0, 1.5, 0.3


def stats(O, L, n0, seg_start=None):
    import cie_supplement4 as S4
    m = S4.summarise(O, L, n0, seg_start)
    Y = L["Yplant"]; sel = O["meas"].copy(); sel[:n0] = False; sel &= O["chan"] == 0
    z = (Y[sel] - O["mu_ro"][sel]) / O["sd_ro"][sel]
    m["lpd"] = float(np.mean(np.sum(-0.5 * z ** 2 - np.log(O["sd_ro"][sel]) - 0.5 * np.log(2 * np.pi), 1)))
    err = O["err"]; g = ~np.isnan(err) & (O["chan"] == 0); g[:n0] = False
    m["miscov_by_stratum"] = {int(s): float(100 * np.mean(err[g & (O["strat"] == s)])) for s in np.unique(O["strat"][g])}
    return m


_LINE = {}


def dev_line():
    if "dev" not in _LINE:
        _LINE["dev"] = twin.load_line()
    return _LINE["dev"]


def model(nt):
    m, p = pickle.load(open("data/ro_podgp%d.pkl" % nt, "rb"))
    return m, p


# ----------------------------------------------------------------------------- Q
def task_Q(seed):
    costs(); L = dev_line(); res = dict(part="Q", seed=seed)
    for nt in (40, 200):
        mdl, pred = model(nt)
        for a, opt in ARMS.items():
            O = twin.run_gate(L, mdl, (pred[0].copy(), pred[1].copy()), dict(BASE, seed=seed, **opt))
            res["n%d_%s" % (nt, a)] = stats(O, L, 300)
    return res


def task_Q2(seed):
    import cie_supplement4 as S4
    costs(); line = S4.variant_line(seed); res = dict(part="Q2", seed=seed)
    for nt in (40, 200):
        mdl, _ = model(nt); mdl.m.rng = np.random.default_rng(1729); pred = mdl.predict(line["Xrec"])
        for a, opt in ARMS.items():
            O = twin.run_gate(line, mdl, (pred[0].copy(), pred[1].copy()),
                              dict(BASE, seed=1000 + seed, n_commission=300, hf_first_article=list(range(1600, 1630)), **opt))
            res["n%d_%s" % (nt, a)] = stats(O, line, 300, 1600)
    return res


_KERN = None


def task_Q3(regime, seed):
    import cie_transfer as CT
    global _KERN
    costs()
    if _KERN is None:
        _KERN = CT.development_kernels()
    line = CT.make_line(regime, seed); mdl, _ = CT.base_model(); mdl.m.rng = np.random.default_rng(1729)
    pred = mdl.predict(line["Xrec"]); rows = []
    common = dict(CT.REGIMES[regime][1], seed=1000 + seed, observable_events=True, refresh=True, refresh_audit=True,
                  shadow=True, risk_voi=True, n_commission=CT.START, refresh_kernels=_KERN, policy="voi", adm="value")
    arms = {a: o for a, o in ARMS.items() if a != "ung_min"}
    for q in CT.QUOTAS:
        k = int(q * (CT.N - CT.START))
        for a, opt in arms.items():
            o = twin.run_gate(line, mdl, pred, dict(common, **opt, budget=q, matched_calls=k, fixed_quota_rate=q))
            m = o["metrics"]
            rows.append(dict(regime=regime, seed=seed, quota=q, arm=a, calls=int(o["esc"][CT.START:].sum()),
                             accepted=sum(x for _, x in o.get("refresh_decisions", [])), cand=len(o.get("refresh_decisions", [])),
                             **{z: m[z] for z in ("cost", "FA", "FR", "hold", "acc", "n")}))
    return dict(part="Q3", regime=regime, seed=seed, rows=rows)


# ----------------------------------------------------------------------------- R
def task_Rt(seed, filt, q):
    costs(); L = dev_line(); mdl, pred = model(200)
    O = twin.run_gate(L, mdl, (pred[0].copy(), pred[1].copy()), dict(BASE, seed=seed, refresh=False, q_scale=q, **FILTERS[filt]))
    return dict(part="Rt", seed=seed, filt=filt, q=q, m=stats(O, L, 300))


def best_q():
    from collections import defaultdict
    acc = defaultdict(list)
    for p in OUT.glob("Rt_*.json"):
        r = json.loads(p.read_text()); acc[(r["filt"], r["q"])].append(r["m"]["lpd"])
    out = {}
    for f in FILTERS:
        cand = {q: np.mean(acc[(f, q)]) for q in QGRID if len(acc[(f, q)]) == 4}
        assert len(cand) == len(QGRID), (f, cand)
        out[f] = max(cand, key=cand.get)
    return out


def task_Re(seed, variant):
    costs(); L = dev_line(); mdl, pred = model(200)
    if variant == "static_aci":
        opt = dict(kf=False, aci=True, tau=False)
    else:
        opt = dict(FILTERS[variant], q_scale=best_q()[variant])
    O = twin.run_gate(L, mdl, (pred[0].copy(), pred[1].copy()), dict(BASE, seed=seed, refresh=False, **opt))
    return dict(part="Re", seed=seed, variant=variant, q=opt.get("q_scale"), m=stats(O, L, 300))


# ----------------------------------------------------------------------------- S
def task_S(seed, stratified):
    costs(); L = dev_line(); mdl, pred = model(200)
    O = twin.run_gate(L, mdl, (pred[0].copy(), pred[1].copy()),
                      dict(BASE, seed=seed, refresh=False, strat_margin=bool(stratified)))
    return dict(part="S", seed=seed, stratified=bool(stratified), m=stats(O, L, 300))


def tasks(parts):
    T = []
    if "Rt" in parts:
        T += [("Rt_%s_q%g_s%02d" % (f, q, s), task_Rt, (s, f, q)) for f in FILTERS for q in QGRID for s in range(11, 15)]
    if "S" in parts:
        T += [("S_%d_s%02d" % (k, s), task_S, (s, k)) for k in (0, 1) for s in range(91, 99)]
    if "Re" in parts:
        T += [("Re_%s_s%02d" % (v, s), task_Re, (s, v)) for v in ("static_aci",) + tuple(FILTERS) for s in range(91, 99)]
    if "Q3" in parts:
        import cie_transfer as CT
        T += [("Q3_%s_%d" % (r, s), task_Q3, (r, s)) for r, ss in CT.LINE_SEEDS.items() for s in ss]
    if "Q2" in parts:
        T += [("Q2_s%d" % s, task_Q2, (s,)) for s in range(211, 219)]
    if "Q" in parts:
        T += [("Q_s%02d" % s, task_Q, (s,)) for s in range(71, 91)]
    return T


def execute(name, fn, args):
    path = OUT / (name + ".json")
    if path.is_file():
        return name, "skipped"
    t0 = time.monotonic(); res = fn(*args)
    res["task"], res["wall_s"] = name, time.monotonic() - t0
    path.write_text(json.dumps(res, indent=1, allow_nan=True, default=float))
    return name, "%.0f s" % res["wall_s"]


if __name__ == "__main__":
    argv = sys.argv[1:]; workers = 14
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    parts = argv or ["Rt", "S", "Q3", "Q2", "Q"]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks(parts) if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            try:
                print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "FAILED", repr(e), flush=True)
    print("all done", flush=True)
