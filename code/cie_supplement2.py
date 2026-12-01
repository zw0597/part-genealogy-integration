"""Second set of pre-specified experiments (SUPPLEMENT_PROTOCOL_2.md). Run from code/.

usage: python cie_supplement2.py [E|F|G|H ...] [--workers N]
Each task writes results/supp2/<task>.json and is skipped if it exists (resumable).
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import cie_supplement as S
import twin_ops as twin

OUT = Path("results/supp2")
PLUS = dict(refresh_gate=True, adm="value")          # VoI-R+ (protocol 2, F1 + F2)


def run_full(seed, ntrain, **options):
    """Like cie_supplement.run but also returns the oracle log and refresh decisions."""
    mdl, pred = S.model(ntrain)
    cfg = dict(S.BASE, seed=seed); cfg.update(options)
    O = twin.run_gate(S.line(), mdl, (pred[0].copy(), pred[1].copy()), cfg)
    n0 = 300
    m = {k: v for k, v in O["metrics"].items() if k != "mae_ro"}
    m.update(calls=int(O["esc"][n0:].sum()), audits=int(O["audit"][n0:].sum()),
             refresh_decisions=O.get("refresh_decisions", []))
    return m, O.get("oracle", [])


# ----------------------------------------------------------------------------- E: oracle logs
def task_L(seed, k):
    S.set_costs()
    name, opts = S.D_VARIANTS[k]
    m, _ = run_full(seed, 200, refresh_gate=True, **opts)
    return dict(part="L", seed=seed, variant=name, m=m)


def task_K(seed, ntrain):
    S.set_costs()
    m, orc = run_full(seed, ntrain, policy="ro_only", oracle_log=True, refresh=False)
    return dict(part="K", seed=seed, ntrain=ntrain, ro=m, oracle=orc)


def task_E(seed, ntrain):
    S.set_costs()
    opts = dict(policy="ro_only", oracle_log=True)
    if ntrain == 200:
        opts["refresh"] = False
    m, orc = run_full(seed, ntrain, **opts)
    return dict(part="E", seed=seed, ntrain=ntrain, ro=m, oracle=orc)


# ----------------------------------------------------------------------------- F: VoI-R+ on new seeds
def task_F(seed):
    S.set_costs()
    r = {}
    r["cold_voi"], _ = run_full(seed, 40)
    r["cold_plus"], _ = run_full(seed, 40, **PLUS)
    r["cold_ro"], _ = run_full(seed, 40, policy="ro_only")
    r["cold_random_vs_plus"] = S.matched(seed, 40, r["cold_plus"]["calls"], "matched_random", S.RANDOM_P)
    r["mature_voi_refresh"], _ = run_full(seed, 200)
    r["mature_plus"], _ = run_full(seed, 200, **PLUS)
    r["mature_voi_norefresh"], _ = run_full(seed, 200, refresh=False)
    r["mature_ro_norefresh"], _ = run_full(seed, 200, policy="ro_only", refresh=False)
    r["tight_voi"], _ = run_full(seed, 200, refresh=False, deadline=90.0)
    r["tight_plus"], _ = run_full(seed, 200, refresh=False, deadline=90.0, adm="value")
    return dict(part="F", seed=seed, **r)


# ----------------------------------------------------------------------------- I: gated comparators (protocol 3)
def task_I(seed):
    S.set_costs()
    plus = json.loads((OUT / ("F_s%02d.json" % seed)).read_text())["cold_plus"]
    r = {}
    r["cold_ro_gate"], _ = run_full(seed, 40, policy="ro_only", refresh_gate=True)
    r["cold_ro_norefresh"], _ = run_full(seed, 40, policy="ro_only", refresh=False)
    r["cold_random_gate"] = S.matched(seed, 40, plus["calls"], "matched_random", S.RANDOM_P, refresh_gate=True)
    return dict(part="I", seed=seed, **r)


# ----------------------------------------------------------------------------- G: transport lines
_KERNELS = None


def task_G(regime, seed, gated_only=False):
    import cie_transfer as CT
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = CT.development_kernels()
    line = CT.make_line(regime, seed)
    model, _ = CT.base_model()
    model.m.rng = np.random.default_rng(1729)
    predicted = model.predict(line["Xrec"])
    common = dict(CT.REGIMES[regime][1], seed=1000 + seed, observable_events=True, refresh=True,
                  refresh_audit=True, shadow=True, risk_voi=True, n_commission=CT.START,
                  refresh_kernels=_KERNELS)
    arms = dict(CT.ARM, voir_plus=dict(policy="voi", **PLUS))
    if gated_only:
        arms = {a + "_gate": dict(o, refresh_gate=True) for a, o in CT.ARM.items() if a != "voir"}
    rows = []
    for quota in CT.QUOTAS:
        k = int(quota * (CT.N - CT.START))
        for arm, options in arms.items():
            o = twin.run_gate(line, model, predicted, dict(common, **options, budget=quota, matched_calls=k,
                                                           fixed_quota_rate=quota))
            path = np.cumsum(o["esc"][CT.START:])
            assert np.all(path <= np.floor(quota * np.arange(1, CT.N - CT.START + 1) + 1e-12))
            m = o["metrics"]
            rows.append(dict(regime=regime, seed=seed, quota=quota, limit=k, arm=arm, calls=int(path[-1]),
                             audits=int(o["audit"][CT.START:].sum()), misses=int(o["miss"][CT.START:].sum()),
                             **{z: m[z] for z in ("cost", "FA", "FR", "hold", "acc", "dec_yield", "bad", "n")}))
    return dict(part="J" if gated_only else "G", regime=regime, seed=seed, rows=rows)


# ----------------------------------------------------------------------------- H: tracing
def task_H(t):
    import tracing_bb
    return dict(part="H", **tracing_bb.run_type(t))


def tasks(parts):
    T = []
    if "H" in parts:
        T += [("H_%s" % t, task_H, (t,)) for t in ("lot", "tool", "lathe", "lub")]
    if "G" in parts:
        import cie_transfer as CT
        T += [("G_%s_%d" % (r, s), task_G, (r, s)) for r, seeds in CT.LINE_SEEDS.items() for s in seeds]
    if "L" in parts:
        T += [("L_v%02d_s%02d" % (k, s), task_L, (s, k)) for k in range(len(S.D_VARIANTS))
              if S.D_VARIANTS[k][1].get("refresh", True) for s in range(11, 19)]
    if "K" in parts:
        T += [("K_n%d_s%02d" % (n, s), task_K, (s, n)) for n in (40, 200) for s in range(31, 51)]
    if "J" in parts:
        import cie_transfer as CT
        T += [("J_%s_%d" % (r, s), task_G, (r, s, True)) for r, seeds in CT.LINE_SEEDS.items() for s in seeds]
    if "I" in parts:
        T += [("I_s%02d" % s, task_I, (s,)) for s in range(31, 51)]
    if "F" in parts:
        T += [("F_s%02d" % s, task_F, (s,)) for s in range(31, 51)]
    if "E" in parts:
        T += [("E_n%d_s%02d" % (n, s), task_E, (s, n)) for n in (40, 200) for s in range(11, 31)]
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
    workers = 15
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    parts = argv or ["H", "G", "F", "E"]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks(parts) if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
    print("all done", flush=True)
