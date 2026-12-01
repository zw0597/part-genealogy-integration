"""Protocol 23 driver (paper B), parts T23 and P23. Run from code/: python paperB_supplement23.py"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
OUT = Path("results/supp23")


def tProf(seed):
    import tracing_trig as TT, tracing_cal as TC, twin_ops as T, tracing_alarm as TA
    L, P = TC.load("base"); Y = L["Yplant"]
    O = T.run_gate(L, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=seed, checkpoints=TA.CKPT))
    return dict(seed=seed, profile=TT.counts_profile(O, Y))


def tNull(seed, cstar):
    import tracing_trig as TT
    return TT.run_null(seed, [cstar])


def tFault(t, m, sseed, nrep, cstar):
    import tracing_trig as TT
    return dict(type=t, m=m, rows=TT.run_fault(t, m, sseed, nrep, [cstar]))


def tPsi(src, cond, seed, pens):
    import paperB_supplement20 as P20
    return P20.task(src, cond, seed, pens)


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); p = OUT / (name + ".json")
    if p.is_file():
        return
    t0 = time.monotonic(); r = fn(*args); r["wall_s"] = time.monotonic() - t0; p.write_text(json.dumps(r, default=float))


def run(T, w=12):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]; print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=w) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                f.result()
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    import paperB_supplement20 as P20
    T = [("prof_%d" % s, tProf, (s,)) for s in range(2311, 2341)]
    T += [("psi_dev_tab_%s_s%d" % (c, s), tPsi, ("tab", c, s, (12.0, 15.0, 18.0, 24.0, 36.0))) for c in P20.TAB for s in range(1901, 1906)]
    T += [("psi_dev_base_%s_s%d" % (c, s), tPsi, ("base", c, s, (12.0, 15.0, 18.0, 24.0, 36.0))) for c in ("interleave_q0.05", "interleave_q0.1") for s in (200, 201, 202)]
    T += [("psi_dev_base_orig_p0.3_s%d" % s, tPsi, ("base", "orig_p0.3", s, (12.0, 15.0, 18.0, 24.0, 36.0))) for s in (100, 101, 102)]
    run(T)
    prof = [json.loads((OUT / ("prof_%d.json" % s)).read_text())["profile"] for s in range(2311, 2341)]
    cstar = min(int(c) for c in prof[0] if np.mean([p[c] for p in prof]) <= 0.5)
    D = [json.loads(p.read_text()) for p in OUT.glob("psi_dev_*.json")]
    sc = {pen: float(np.mean([d["f1"]["ret%g" % pen] for d in D])) for pen in (12.0, 15.0, 18.0, 24.0, 36.0)}
    sel = max(sc, key=lambda k: sc[k])
    (OUT / "selected.json").write_text(json.dumps(dict(cstar=cstar, psi_dev=sc, psi_selected=sel)))
    print("cstar", cstar, "psi", sc, sel, flush=True)
    T = [("null_cal_%d" % s, tNull, (s, cstar)) for s in range(2311, 2341)] + [("null_test_%d" % s, tNull, (s, cstar)) for s in range(2341, 2381)]
    for t in ("lot", "tool", "lathe", "lub"):
        for m, ss in ((1.0, 2301), (1.5, 2302)):
            T += [("fault_%s_m%g_%d_%d" % (t, m, ss, k), tFault, (t, m, ss * 10 + k, n, cstar)) for k, n in enumerate((9, 8, 8))]
    if sel != 18.0:
        T += [("psi_eval_tab_%s_s%d" % (c, s), tPsi, ("tab", c, s, (18.0, sel))) for c in P20.TAB for s in range(2411, 2416)]
        T += [("psi_eval_%s_%s_s%d" % (l, c, s), tPsi, (l, c, s, (18.0, sel))) for l in P20.LINES for c in P20.SPIN for s in (2401, 2402, 2403)]
    run(T)
    print("all done", flush=True)
