"""Protocol 20 driver (paper B): decoder with lot returns. Run from code/: python paperB_supplement20.py"""
import json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

OUT = Path("results/supp20"); PENS = (18.0, 24.0, 36.0)
LINES = {"base": "data/line_base.pkl", "s71": "data/line_s71.pkl", "s72": "data/line_s72.pkl", "s73": "data/line_s73.pkl"}


def make_records(src, cond, seed):
    import linkage as LK, linkage_stress as LS, linkage9 as L9, linkage_real as LR
    rng = np.random.default_rng(seed)
    if src == "tab":
        regime, mode, p = cond.split("_"); t, lm = LR.genealogy()
        return LR.records(t, lm, rng, float(p), mode, regime)
    L = pickle.load(open(LINES[src], "rb"))
    if cond == "orig_p0.3":
        return LK.build_records(L, 0.3, rng)
    if cond == "unseen_p0.3":
        return LS.records(L, rng, 0.3, "unseen", L["lot"].copy())
    if cond.startswith("interleave"):
        q = float(cond.split("_q")[1]); tl = LS.interleave(L, q, rng)
        return LS.records(L, rng, 0.2, "orig", tl)
    if cond == "realistic_p0.3":
        return L9.records_realistic(L, rng, 0.3, "orig")
    raise ValueError(cond)


def task(src, cond, seed, pens):
    import linkage as LK, linkage9 as L9, linkage_ret as LRt
    lots, mes = make_records(src, cond, seed); true = np.array([r["true_lot"] for r in mes])
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G); est = L9.order_from_records(lots, mes)
    res = {"fs": LK.prf(fsk, true)[2], "mono": LK.prf(LK.link_genealogy(est, mes, llr)[0], true)[2]}
    for pen in pens:
        res["ret%g" % pen] = LK.prf(LRt.link_genealogy_ret(est, mes, llr, return_pen=pen), true)[2]
    return dict(src=src, cond=cond, seed=seed, f1={k: float(v) for k, v in res.items()})


def execute(name, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); p = OUT / (name + ".json")
    if p.is_file():
        return
    t0 = time.monotonic(); r = task(*args); r["wall_s"] = time.monotonic() - t0; p.write_text(json.dumps(r))


def run(T, w=10):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]; print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=w) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try:
                f.result()
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


TAB = ["%s_%s_%s" % (r, m, p) for r in ("W", "G") for m, p in (("orig", "0.1"), ("orig", "0.3"), ("unseen", "0.3"))]
SPIN = ["orig_p0.3", "unseen_p0.3", "interleave_q0.02", "interleave_q0.05", "interleave_q0.1", "realistic_p0.3"]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dev = [("dev_tab_%s_s%d" % (c, s), ("tab", c, s, PENS)) for c in TAB for s in range(1901, 1906)]
    dev += [("dev_base_%s_s%d" % (c, s), ("base", c, s, PENS)) for c in ("interleave_q0.05", "interleave_q0.1") for s in (200, 201, 202)]
    dev += [("dev_base_orig_p0.3_s%d" % s, ("base", "orig_p0.3", s, PENS)) for s in (100, 101, 102)]
    run(dev)
    D = [json.loads(p.read_text()) for p in OUT.glob("dev_*.json")]
    score = {pen: float(np.mean([d["f1"]["ret%g" % pen] for d in D])) for pen in PENS}
    pen = max(PENS, key=lambda k: score[k]); (OUT / "selected.json").write_text(json.dumps(dict(score=score, return_pen=pen)))
    print("dev F1", score, "selected", pen, flush=True)
    ev = [("eval_tab_%s_s%d" % (c, s), ("tab", c, s, (pen,))) for c in TAB for s in range(1911, 1916)]
    ev += [("eval_%s_%s_s%d" % (src, c, s), (src, c, s, (pen,))) for src in LINES for c in SPIN for s in (2001, 2002, 2003)]
    run(ev)
    print("all done", flush=True)
