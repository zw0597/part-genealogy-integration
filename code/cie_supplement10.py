"""Tenth protocol driver. Run from code/: python cie_supplement10.py [--workers N]"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT = Path("results/supp10")


def task_dd(t):
    import tracing_p10 as P
    return dict(part="DD", type=t, ranks=P.run_ddtwin(t))


def task_link(method, mode):
    import tracing_p10 as P
    return dict(part="LINK", method=method, mode=mode, **P.run_link(method, mode, 0.30))


def tasks():
    T = [("DD_%s" % t, task_dd, (t,)) for t in ("lot", "tool", "lathe", "lub")]
    T += [("LINK_%s_%s" % (m, md), task_link, (m, md)) for m in ("fs", "dec") for md in ("orig", "unseen")]
    return T


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = OUT / (name + ".json")
    if p.is_file():
        return name, "skipped"
    t0 = time.monotonic(); r = fn(*args); r["task"], r["wall_s"] = name, time.monotonic() - t0
    p.write_text(json.dumps(r, indent=1, default=float)); return name, "%.0f s" % r["wall_s"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks() if not (OUT / (t[0] + ".json")).is_file()]
    print("tasks", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(execute, *t) for t in todo]
        for f in as_completed(futs):
            try:
                print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
            except Exception as e:
                import traceback
                print("FAILED", repr(e), traceback.format_exc(), flush=True)
    print("all done", flush=True)
