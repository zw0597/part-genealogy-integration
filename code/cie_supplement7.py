"""Seventh pre-specified protocol (SUPPLEMENT_PROTOCOL_7.md). Run from code/:  python cie_supplement7.py"""
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT = Path("results/supp7")


def task_T(t, cond):
    import tracing_bb
    if cond == "hf_seed7":
        r = tracing_bb.run_type(t, seed=7)
    elif cond == "randomdir_seed7":
        r = tracing_bb.run_type(t, seed=7, fault_mode="random_dir")
    else:   # strong signature misspecification on the original scenarios
        r = tracing_bb.run_type(t, seed=5, pert=(0.5, 60.0))
    return dict(part="T7", cond=cond, **r)


def task_L():
    out = subprocess.run([sys.executable, "linkage_stress.py"], capture_output=True, text=True)
    return dict(part="L7", stdout=out.stdout[-4000:], returncode=out.returncode)


def execute(name, fn, args):
    path = OUT / (name + ".json")
    if path.is_file():
        return name, "skipped"
    t0 = time.monotonic(); res = fn(*args)
    res["task"], res["wall_s"] = name, time.monotonic() - t0
    path.write_text(json.dumps(res, indent=1, default=float))
    return name, "%.0f s" % res["wall_s"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    T = [("T7_%s_%s" % (c, t), task_T, (t, c)) for c in ("hf_seed7", "randomdir_seed7", "strongpert_seed5")
         for t in ("lot", "tool", "lathe", "lub")] + [("L7_run", task_L, ())]
    todo = [x for x in T if not (OUT / (x[0] + ".json")).is_file()]
    print("tasks to run:", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=13) as pool:
        futs = [pool.submit(execute, *x) for x in todo]
        for f in as_completed(futs):
            try:
                print(time.strftime("%H:%M:%S"), *f.result(), flush=True)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "FAILED", repr(e), flush=True)
    print("all done", flush=True)
