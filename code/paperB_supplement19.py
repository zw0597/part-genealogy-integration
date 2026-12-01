"""Protocol 19 driver (paper B). Run from code/: python paperB_supplement19.py"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

OUT = Path("results/supp19"); _C = {}


def rec_data(rec):
    import tracing_real as TR
    if rec not in _C:
        _C[rec] = TR.load(rec)
    return _C[rec]


def link_task(regime, mode, p, seed):
    import linkage_real as LR
    t, lm = LR.genealogy(); rng = np.random.default_rng(seed)
    lots, mes = LR.records(t, lm, rng, p, mode, regime)
    return dict(part="L", regime=regime, mode=mode, p=p, seed=seed, res=LR.evaluate(lots, mes))


def trace_task(rec, delta, seeds):
    import tracing_real as TR
    R0 = rec_data(rec); cf = TR.CFG[rec]; el = TR.eligible(R0, rec); rows = []
    types = cf["inject"]
    for s in seeds:
        rng = np.random.default_rng(s)
        if delta > 0:
            typ = types[rng.integers(len(types))]; pool = [e for e in el if R0["ents"][e][0] == typ]
            inj = pool[rng.integers(len(pool))]; on = int(R0["ents"][inj][2][0])
            r = TR.window(R0, rec, on, inj, delta, rng); r.update(type=typ, onset=on)
        else:
            c = int(rng.integers(cf["lo"], cf["hi"] + 1)); r = TR.window(R0, rec, c)
        r["seed"] = s; rows.append(r)
    return dict(part="T", rec=rec, delta=delta, rows=rows)


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return
    t0 = time.monotonic(); r = fn(*args); r["wall_s"] = time.monotonic() - t0
    p.write_text(json.dumps(r, default=float))


def run(T, w=10):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=w) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                f.result()
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    T = []
    for regime in ("W", "G"):
        for mode, p in (("orig", 0.1), ("orig", 0.3), ("unseen", 0.3)):
            T += [("L_%s_%s_p%g_s%d" % (regime, mode, p, s), link_task, (regime, mode, p, s)) for s in range(1901, 1906)]
    for rec in ("tab", "cmp"):
        for delta in (1.0, 2.0):
            T += [("T_%s_d%g_c%d" % (rec, delta, c), trace_task, (rec, delta, list(range(1 + 20 * c, 21 + 20 * c)))) for c in range(10)]
        T += [("T_%s_null_c%d" % (rec, c), trace_task, (rec, 0.0, list(range(1001 + 20 * c, 1021 + 20 * c)))) for c in range(10)]
    run(T)
    print("all done", flush=True)
