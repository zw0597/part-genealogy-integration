"""Protocol 21 driver (paper B). Run from code/: python paperB_supplement21.py"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

OUT = Path("results/supp21")
H = json.load(open("results/supp9/C9_base.json"))["h"]
TYPES = ("lot", "tool", "lathe", "lub")


def tC(line, t, sseed, nrep):
    import tracing_cal as TC
    return dict(part="C", line=line, type=t, sseed=sseed, rows=TC.run_C(line, t, sseed, nrep))


def tD(t, m, sseed, nrep):
    import tracing_cal as TC
    return dict(part="D", type=t, m=m, sseed=sseed, rows=TC.run_D(t, m, sseed, nrep, H))


def tL(src, cond, seed):
    import numpy as np, linkage_amb as LA, twin_ops as T
    rng = np.random.default_rng(seed)
    r, c, inter = {"R2": (0.02, 0, 0), "R5": (0.05, 0, 0), "X2": (0, 0.02, 0), "X5": (0, 0.05, 0), "RX": (0.05, 0.05, 0.05)}[cond]
    if src == "tabW" or src == "tabG":
        lots, mes = LA.tab_records(rng, r, c, src[-1])
    else:
        import tracing_cal as TC
        L = T.load_line(TC.LINES[src]); lots, mes, _ = LA.spin_records(L, rng, r, c, inter)
    res, _ = LA.evaluate(lots, mes)
    return dict(part="N", src=src, cond=cond, seed=seed, res=res)


def tA(method):
    import tracing_amb as TA
    return dict(part="A", method=method, **TA.run(method))


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); p = OUT / (name + ".json")
    if p.is_file():
        return
    t0 = time.monotonic(); r = fn(*args); r["wall_s"] = time.monotonic() - t0
    p.write_text(json.dumps(r, default=float))


def run(T, w=12):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]; print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=w) as pool:
        fs = [pool.submit(execute, *t) for t in T]
        for f in as_completed(fs):
            try:
                f.result()
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); T = []
    # C21: split each (line,type) cell in chunks of 5 scenarios for parallelism (seeds are per chunk-independent rng streams)
    for t in TYPES:
        for sseed, line, n in ((2101, "base", 25), (2102, "base", 25), (2103, "s71", 15), (2103, "s72", 15), (2103, "s73", 15)):
            T.append(("C_%s_%s_%d" % (line, t, sseed), tC, (line, t, sseed, n)))
        for m in (1.0, 1.5, 2.0):
            for k, ss in enumerate((2111, 2112, 2113)):
                n = (9, 8, 8)[k]
                T.append(("D_%s_m%g_%d" % (t, m, ss), tD, (t, m, ss, n)))
    for src in ("base", "s71", "s72", "s73"):
        for cond in ("R2", "R5", "X2", "X5", "RX"):
            T += [("N_%s_%s_%d" % (src, cond, s), tL, (src, cond, s)) for s in (2121, 2122, 2123)]
    for src in ("tabW", "tabG"):
        for cond in ("R2", "R5", "X2", "X5"):
            T += [("N_%s_%s_%d" % (src, cond, s), tL, (src, cond, s)) for s in range(2121, 2126)]
    T += [("A_%s" % m, tA, (m,)) for m in ("true", "fs", "ret")]
    T.sort(key=lambda x: (x[0][0] not in "CA", x[0]))   # long tracing tasks first
    run(T)
    print("all done", flush=True)
