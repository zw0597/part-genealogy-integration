"""Supplementary event-based experiments (see SUPPLEMENT_PROTOCOL.md). Run from code/.

usage: python cie_supplement.py [A|B|C|D ...] [--workers N]
Each task writes results/supp/<task>.json and is skipped if that file exists,
so an interrupted run can be resumed.
"""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import twin_ops as twin

OUT = Path("results/supp")
DEFAULT_COSTS = (twin.C_FA, twin.C_FR, twin.C_H, twin.C_HF)
BASE = dict(budget=0.05, refresh=True, refresh_audit=True, shadow=True, risk_voi=True,
            policy="voi", observable_events=True)
RANDOM_P = (0.025, 0.05, 0.10, 0.25, 1.00)          # as in cie_paired.py
LEARNED_F = (0.10, 0.25, 0.50, 1.00)                 # as in cie_paired.py
_LINE = None
_MODELS = {}


def line():
    global _LINE
    if _LINE is None:
        _LINE = twin.load_line()
    return _LINE


def model(ntrain):
    if ntrain not in _MODELS:
        with open("data/ro_podgp%d.pkl" % ntrain, "rb") as handle:
            _MODELS[ntrain] = pickle.load(handle)
    return _MODELS[ntrain]


def set_costs(c_fa=None, c_hf=None):
    twin.C_FA, twin.C_FR, twin.C_H, twin.C_HF = DEFAULT_COSTS
    if c_fa is not None:
        twin.C_FA = float(c_fa)
    if c_hf is not None:
        twin.C_HF = float(c_hf)


def run(seed, ntrain, keep=False, **options):
    mdl, pred = model(ntrain)
    cfg = dict(BASE, seed=seed)
    cfg.update(options)
    t0 = time.monotonic()
    O = twin.run_gate(line(), mdl, (pred[0].copy(), pred[1].copy()), cfg)
    n0 = 300
    m = {k: v for k, v in O["metrics"].items() if k != "mae_ro"}
    m.update(calls=int(O["esc"][n0:].sum()), audits=int(O["audit"][n0:].sum()),
             hf_gauged=int((O["chan"][n0:] & O["meas"][n0:]).sum()),
             hf_feedback=int(sum(O["chan"][n0:] & ~np.isnan(O["err"][n0:]))),
             refresh_checks=len(O["refresh_training_times"]), wall_s=time.monotonic() - t0)
    L = line()
    m["mae_ro"] = np.abs(O["mu_ro"][n0:] - L["Yplant"][n0:]).mean(0).tolist()
    m["ro_hf_mae"] = np.abs(O["ro_mu_final"][n0:] - L["Yhf"][n0:]).mean(0).tolist()
    kept = None
    if keep:
        kept = dict(mu_ro=O["mu_ro"], sd_ro=O["sd_ro"], q=O["q"], chan=O["chan"], err=O["err"], dec=O["dec"],
                    esc=O["esc"], lam=O["lam"], wait=O["wait"], lat=O["lat"], ro_mu=O["ro_mu_final"],
                    eps_hat=O["eps_hat"], refresh_at=O["refresh_at"], good=O["good"], meas=O["meas"])
    return m, kept


def matched(seed, ntrain, target, policy, grid, **options):
    """Comparator matched to VoI-R's discretionary call count (cap enforced online)."""
    last = None
    for p in grid:
        m, _ = run(seed, ntrain, policy=policy, matched_calls=target, matched_probability=p, **options)
        last = (p, m)
        if m["calls"] == target:
            return dict(m, matched=True, matched_probability=p)
    p, m = last
    return dict(m, matched=False, matched_probability=p)


# ----------------------------------------------------------------------------- tasks
def task_A(seed):
    set_costs()
    voi, _ = run(seed, 40)
    t = voi["calls"]
    return dict(part="A", seed=seed, cold_voi=voi,
                cold_random=matched(seed, 40, t, "matched_random", RANDOM_P),
                cold_learned=matched(seed, 40, t, "matched_learned", LEARNED_F),
                cold_audit_refresh=run(seed, 40, refresh_escalations=False)[0],
                cold_ro=run(seed, 40, policy="ro_only")[0],
                mature_voi=run(seed, 200, refresh=False)[0],
                mature_ro=run(seed, 200, policy="ro_only", refresh=False)[0])


def task_B(seed, c_fa, c_hf):
    set_costs(c_fa, c_hf)
    try:
        voi, _ = run(seed, 40)
        out = dict(part="B", seed=seed, c_fa=c_fa, c_hf=c_hf, cold_voi=voi,
                   cold_random=matched(seed, 40, voi["calls"], "matched_random", RANDOM_P),
                   cold_ro=run(seed, 40, policy="ro_only")[0],
                   mature_voi=run(seed, 200, refresh=False)[0],
                   mature_ro=run(seed, 200, policy="ro_only", refresh=False)[0])
    finally:
        set_costs()
    return out


def task_C(seed, w):
    set_costs()
    voi, _ = run(seed, 40, prior_w=float(w))
    return dict(part="C", seed=seed, prior_w=w, cold_voi=voi,
                cold_random=matched(seed, 40, voi["calls"], "matched_random", RANDOM_P))


D_VARIANTS = [
    # Exp. 3 (exp23.py)
    ("Static twin", dict(kf=False, aci=False, static_cal=True, refresh=False, tau=False)),
    ("Static + ACI", dict(kf=False, aci=True, refresh=False, tau=False)),
    ("Global KF", dict(context=False, decompose=False, refresh=False)),
    ("Contextual KF", dict(context=True, decompose=False, refresh=False)),
    ("Decomposed contextual KF", dict(context=True, decompose=True, refresh=False)),
    ("Full backfeeding (ours)", dict(context=True, decompose=True, refresh=True)),
    # Exp. 6 (exp23.py); "Full framework" is identical to "Full backfeeding (ours)"
    ("w/o VoI score (RO-variance)", dict(policy="sigma")),
    ("w/o deadline-aware admission", dict(adm_off=True)),
    ("Full, tight deadline (90 s)", dict(deadline=90.0)),
    ("w/o admission, tight deadline (90 s)", dict(deadline=90.0, adm_off=True)),
    ("w/o eps/delta decomposition", dict(decompose=False)),
    ("w/o genealogy context", dict(context=False)),
    ("w/o adaptive conformal", dict(aci=False, static_cal=True)),
    ("w/o RO refresh", dict(refresh=False)),
    ("w/o irreducible-variance term", dict(tau=False)),
    ("RO-only", dict(policy="ro_only")),
]
D_KEEP = {"Static twin", "Global KF", "Contextual KF", "Decomposed contextual KF", "Full backfeeding (ours)"}


def task_D(seed, k):
    set_costs()
    name, opts = D_VARIANTS[k]
    keep = seed == 11 and name in D_KEEP
    m, kept = run(seed, 200, keep=keep, **opts)
    if kept is not None:
        with open(OUT / ("D_keep_%02d.pkl" % k), "wb") as handle:
            pickle.dump(dict(name=name, keep=kept), handle)
    return dict(part="D", seed=seed, variant=name, m=m)


def tasks(parts):
    T = []
    if "A" in parts:
        T += [("A_s%02d" % s, task_A, (s,)) for s in range(11, 31)]
    if "D" in parts:
        T += [("D_v%02d_s%02d" % (k, s), task_D, (s, k)) for k in range(len(D_VARIANTS)) for s in range(11, 19)]
    if "B" in parts:
        for fa in (15, 50, 150):
            for hf in (0.1, 0.3, 0.9):
                if (fa, hf) == (50, 0.3):
                    continue          # default cell comes from Part A
                T += [("B_fa%g_hf%g_s%02d" % (fa, hf, s), task_B, (s, fa, hf)) for s in range(11, 19)]
    if "C" in parts:
        for w in (10, 20, 80):        # w = 40 is the default and comes from Part A
            T += [("C_w%g_s%02d" % (w, s), task_C, (s, w)) for s in range(11, 19)]
    return T


def execute(name, fn, args):
    path = OUT / (name + ".json")
    if path.is_file():
        return name, "skipped"
    t0 = time.monotonic()
    res = fn(*args)
    res["task"], res["wall_s"] = name, time.monotonic() - t0
    path.write_text(json.dumps(res, indent=1, allow_nan=False))
    return name, "%.0f s" % res["wall_s"]


if __name__ == "__main__":
    argv = sys.argv[1:]
    workers = 14
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    parts = argv or ["A", "B", "C", "D"]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks(parts) if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
    print("all done", flush=True)
