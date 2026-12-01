"""Ninth pre-specified protocol (SUPPLEMENT_PROTOCOL_9.md). Run from code/:
python cie_supplement9.py [--workers N]   (resumable)"""
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

OUT = Path("results/supp9")
LINES = {"base": "data/line_base.pkl", "s71": "data/line_s71.pkl", "s72": "data/line_s72.pkl", "s73": "data/line_s73.pkl"}


def _LP(line):
    import twin_ops as T
    L = T.load_line(LINES[line])
    ro, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    if line != "base":
        P = ro.predict(L["Xrec"])
    return L, P


def threshold(line):
    p = OUT / ("C9_%s.json" % line)
    return json.loads(p.read_text())["h"]


def task_C9(line):
    import tracing_alarm as TA
    L, P = _LP(line)
    h, mx = TA.calibrate(L, P, range(601, 621))
    return dict(part="C9", line=line, h=h, max_stats=mx)


def task_T9(line, t, sseed, nrep):
    import tracing_alarm as TA
    return dict(part="T9", line=line, type=t, stream_seed=sseed,
                scen=TA.run_type(t, nrep, sseed, threshold(line), line=LINES[line]))


def task_N9(line, seeds):
    import tracing_alarm as TA
    return dict(part="N9", line=line, streams=TA.run_null(list(seeds), threshold(line), line=LINES[line]))


def tasks(phase):
    T = []
    if phase == "C":
        T += [("C9_%s" % l, task_C9, (l,)) for l in LINES]
    else:
        T += [("T9_base_%s_s%d" % (t, s), task_T9, ("base", t, s, 25)) for t in ("lot", "tool", "lathe", "lub") for s in (91, 92, 93, 94)]
        T += [("T9_%s_%s_s95" % (l, t), task_T9, (l, t, 95, 25)) for l in ("s71", "s72", "s73") for t in ("lot", "tool", "lathe", "lub")]
        T += [("N9_base_%d" % a, task_N9, ("base", range(a, a + 10))) for a in (621, 631, 641, 651)]
        T += [("N9_%s_%d" % (l, a), task_N9, (l, range(a, a + 10))) for l in ("s71", "s72", "s73") for a in (621, 631)]
    return T


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    path = OUT / (name + ".json")
    if path.is_file():
        return name, "skipped"
    t0 = time.monotonic(); res = fn(*args)
    res["task"], res["wall_s"] = name, time.monotonic() - t0
    path.write_text(json.dumps(res, indent=1, allow_nan=True, default=float))
    return name, "%.0f s" % res["wall_s"]


def run_phase(phase, workers):
    todo = [t for t in tasks(phase) if not (OUT / (t[0] + ".json")).is_file()]
    todo = [t for t in todo if Path(LINES[t[2][0]]).is_file() and (phase == "C" or (OUT / ("C9_%s.json" % t[2][0])).is_file())]
    print("phase", phase, "tasks to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            try:
                print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
            except Exception as e:
                import traceback
                print(time.strftime("%H:%M:%S"), "FAILED", repr(e), traceback.format_exc(), flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]; workers = 12
    if "--workers" in argv:
        i = argv.index("--workers"); workers = int(argv[i + 1]); del argv[i:i + 2]
    OUT.mkdir(parents=True, exist_ok=True)
    if "smoke" in argv:
        import tracing_alarm as TA
        L, P = _LP("base")
        h, mx = TA.calibrate(L, P, [601, 602]); print("h", h, mx, flush=True)
        print(TA.run_type("lot", 1, 99, h), flush=True)
        sys.exit()
    run_phase("C", workers)
    run_phase("T", workers)
    print("all done", flush=True)
