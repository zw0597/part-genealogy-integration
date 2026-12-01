"""Fourth pre-specified protocol (SUPPLEMENT_PROTOCOL_4.md), Parts M, N (incl. tracing) and P.
Run from code/:  python cie_supplement4.py [M|N|T ...] [--workers N]   (resumable)
Part O (measured replays) is run by measured_v2.py from the archive root."""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import twin_ops as twin
import misspec

OUT = Path("results/supp4")
VARIANT_B2 = [0.65, 720., 8.5, 0.962, 1.00, 0.95, 0.90, 0.85, -0.005, 0.000]
N_LINE, START, SWITCH = 4800, 300, 1600
BASE = dict(budget=0.05, refresh=True, refresh_audit=True, shadow=True, risk_voi=True, policy="voi",
            observable_events=True)
PLUS = dict(refresh_gate=True, adm="value")


def summarise(O, L, n0, seg_start=None):
    m = {k: v for k, v in O["metrics"].items() if k != "mae_ro"}
    m.update(calls=int(O["esc"][n0:].sum()), audits=int(O["audit"][n0:].sum()),
             refresh_decisions=O.get("refresh_decisions", []))
    good = twin.hm.conform(L["Yplant"])
    err = O["err"]; ro = O["chan"] == 0; gauged = ~np.isnan(err)
    sel = gauged & ro; sel[:n0] = False
    amb = sel & (O["dec"] == "H") & ~O["esc"]
    m["miscov_ro"] = float(100 * np.nanmean(err[sel])) if sel.any() else float("nan")
    m["miscov_ro_ambiguous"] = float(100 * np.nanmean(err[amb])) if amb.any() else float("nan")
    m["n_ambiguous_gauged"] = int(amb.sum())
    if seg_start is not None:
        s = np.arange(len(good)) >= seg_start
        dec = O["dec"]; n = int(s.sum())
        FA = int(np.sum((dec == "A") & ~good & s)); FR = int(np.sum((dec == "R") & good & s)); H = int(np.sum((dec == "H") & s))
        hf = int(O["esc"][s].sum() + O["audit"][s].sum())
        m["seg"] = dict(n=n, FA=FA, FR=FR, hold=100 * H / n, acc=100 * float(np.mean(dec[s] == "A")),
                        cost=(twin.C_FA * FA + twin.C_FR * FR + twin.C_H * H + twin.C_HF * hf) / n,
                        calls=int(O["esc"][s].sum()), bad=100 * float(np.mean(~good[s])))
    return m


# ----------------------------------------------------------------------------- M: new product variant
def variant_line(seed):
    import hf_model as hf
    import line_sim as sim
    keep = dict(sim.RECIPES)
    sim.RECIPES.clear(); sim.RECIPES.update({"RCP-PK6-A.01": keep["RCP-PK6-A.01"], "RCP-PK6-B2": VARIANT_B2})
    try:
        line = sim.simulate(seed=seed, nparts=N_LINE, recipe_starts=(0, SWITCH))
    finally:
        sim.RECIPES.clear(); sim.RECIPES.update(keep)
    ty, py = [], []
    for a in range(0, N_LINE, 400):
        sl = slice(a, a + 400); x, xt = line["Xrec"][sl], line["Xtrue"][sl]
        ty.append(hf.qoi(x, *hf.fields(x), extra_U=sim.twin_extra_U()))
        h, e, s = hf.fields(xt, line["wg"][sl])
        py.append(sim.plant_qoi(xt, line["wg"][sl], line["el"][sl], line["ecc"][sl], line["meas_noise"][sl], h, e, s))
    line.update(Yhf=np.vstack(ty), Yplant=np.vstack(py))
    return line


def task_M(seed):
    twin.C_FA, twin.C_FR, twin.C_H, twin.C_HF = 50.0, 5.0, 1.5, 0.3
    line = variant_line(seed)
    res = dict(part="M", seed=seed, bad_variant=100 * float(np.mean(~twin.hm.conform(line["Yplant"][SWITCH:]))))
    for nt in (40, 200):
        model, _ = pickle.load(open("data/ro_podgp%d.pkl" % nt, "rb"))
        model.m.rng = np.random.default_rng(1729)
        pred = model.predict(line["Xrec"])
        common = dict(BASE, seed=1000 + seed, n_commission=START, adm="value",
                      hf_first_article=list(range(SWITCH, SWITCH + 30)))
        for arm, opt in (("norefresh", dict(refresh=False)), ("unguarded", {}), ("safeguarded", dict(refresh_gate=True))):
            O = twin.run_gate(line, model, (pred[0].copy(), pred[1].copy()), dict(common, **opt))
            res["n%d_%s" % (nt, arm)] = summarise(O, line, START, SWITCH)
    return res


# ----------------------------------------------------------------------------- N: misspecified plants
_BASE_LINE = None
VARIANTS_N = {
    "static_aci": dict(kf=False, aci=True, refresh=False, tau=False),
    "global_kf": dict(context=False, decompose=False, refresh=False),
    "contextual_kf": dict(context=True, decompose=False, refresh=False),
    "final": dict(context=True, decompose=True, **PLUS),
}


def task_N(kind, seed, variant):
    global _BASE_LINE
    twin.C_FA, twin.C_FR, twin.C_H, twin.C_HF = 50.0, 5.0, 1.5, 0.3
    if _BASE_LINE is None:
        _BASE_LINE = twin.load_line()
    L = misspec.misspecified_line(_BASE_LINE, kind, seed)
    model, pred = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    O = twin.run_gate(L, model, (pred[0].copy(), pred[1].copy()), dict(BASE, seed=seed, **VARIANTS_N[variant]))
    return dict(part="N", kind=kind, seed=seed, variant=variant, m=summarise(O, L, 300))


# ----------------------------------------------------------------------------- T: tracing under Mall
def task_T(t):
    import tracing_bb
    return dict(part="T", **tracing_bb.run_type(t, misspec_kind="Mall"))


def tasks(parts):
    T = []
    if "T" in parts:
        T += [("T_%s" % t, task_T, (t,)) for t in ("lot", "tool", "lathe", "lub")]
    if "M" in parts:
        T += [("M_s%d" % s, task_M, (s,)) for s in range(201, 209)]
    if "N" in parts:
        T += [("N_%s_%s_s%02d" % (k, v, s), task_N, (k, s, v)) for k in misspec.KINDS for v in VARIANTS_N
              for s in range(61, 69)]
    return T


def execute(name, fn, args):
    path = OUT / (name + ".json")
    if path.is_file():
        return name, "skipped"
    t0 = time.monotonic()
    res = fn(*args)
    res["task"], res["wall_s"] = name, time.monotonic() - t0
    path.write_text(json.dumps(res, indent=1, allow_nan=True))
    return name, "%.0f s" % res["wall_s"]


if __name__ == "__main__":
    argv = sys.argv[1:]; workers = 14
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    parts = argv or ["T", "M", "N"]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks(parts) if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
    print("all done", flush=True)
