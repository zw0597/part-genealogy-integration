"""Protocol 22 driver (paper B). Run from code/: python paperB_supplement22.py"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
OUT = Path("results/supp22")


def tC(line, t, sseed, nrep):
    import tracing_cal as TC
    return dict(part="C", line=line, type=t, sseed=sseed, rows=TC.run_C(line, t, sseed, nrep))


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); p = OUT / (name + ".json")
    if p.is_file():
        return
    t0 = time.monotonic(); r = fn(*args); r["wall_s"] = time.monotonic() - t0; p.write_text(json.dumps(r, default=float))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); T = []
    for t in ("lot", "tool", "lathe", "lub"):
        T.append(("C_base_%s_2201" % t, tC, ("base", t, 2201, 25)))
        T += [("C_%s_%s_2202" % (l, t), tC, (l, t, 2202, 15)) for l in ("s74", "s75", "s76")]
    T = [x for x in T if not (OUT / (x[0] + ".json")).is_file()]; print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for f in as_completed([pool.submit(execute, *x) for x in T]):
            try:
                f.result()
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)
    print("all done", flush=True)
