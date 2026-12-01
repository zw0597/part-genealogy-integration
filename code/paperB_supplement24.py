"""Protocol 24 driver (paper B), part S24. Run from code/: python paperB_supplement24.py"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
OUT = Path("results/supp24"); HS = (2, 5, 10)


def t_link(src, cond, seed):
    import linkage as LK, linkage9 as L9, linkage_ret as LRt, linkage_seq as LS, paperB_supplement20 as P20
    lots, mes = P20.make_records(src, cond, seed); true = np.array([r["true_lot"] for r in mes])
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G); est = L9.order_from_records(lots, mes)
    P = {"fs": fsk, "mono": LK.link_genealogy(est, mes, llr)[0], "ret12": LRt.link_genealogy_ret(est, mes, llr, return_pen=12.0)}
    P.update(LS.baselines(mes, fsk, HS))
    return dict(src=src, cond=cond, seed=seed, f1={k: float(LK.prf(v, true)[2]) for k, v in P.items()})


def t_amb(src, cond, seed):
    import linkage as LK, linkage_amb as LA, linkage9 as L9, linkage_ret as LRt, linkage_seq as LS, twin_ops as T, tracing_cal as TC
    rng = np.random.default_rng(seed)
    r, c, inter = {"R2": (0.02, 0, 0), "R5": (0.05, 0, 0), "X2": (0, 0.02, 0), "X5": (0, 0.05, 0), "RX": (0.05, 0.05, 0.05)}[cond]
    if src in ("tabW", "tabG"):
        lots, mes = LA.tab_records(rng, r, c, src[-1])
    else:
        L = T.load_line(TC.LINES[src]); lots, mes, _ = LA.spin_records(L, rng, r, c, inter)
    true = np.array([x["true_lot"] for x in mes]); ptrue = {x["serial"]: x["true_lot"] for x in mes}
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G); est = L9.order_from_records(lots, mes)
    P = {"fs": fsk, "mono": LK.link_genealogy(est, mes, llr)[0], "ret12": LRt.link_genealogy_ret(est, mes, llr, return_pen=12.0)}
    P.update(LS.baselines(mes, fsk, HS)); res = {}
    for k, pr in P.items():
        lab = LA.part_labels(mes, pr); res[k] = dict(f1=float(LK.prf(pr, true)[2]), part_acc=float(np.mean([lab[s] == ptrue[s] for s in lab])))
    return dict(src=src, cond=cond, seed=seed, res=res)


def execute(name, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1"); p = OUT / (name + ".json")
    if p.is_file(): return
    t0 = time.monotonic(); r = fn(*args); r["wall_s"] = time.monotonic() - t0; p.write_text(json.dumps(r))


def run(T, w=12):
    T = [t for t in T if not (OUT / (t[0] + ".json")).is_file()]; print("tasks", len(T), flush=True)
    with ProcessPoolExecutor(max_workers=w) as pool:
        for f in as_completed([pool.submit(execute, *t) for t in T]):
            try: f.result()
            except Exception as e:
                import traceback; print("FAILED", repr(e), traceback.format_exc(), flush=True)


if __name__ == "__main__":
    import paperB_supplement20 as P20
    OUT.mkdir(parents=True, exist_ok=True)
    dev = [("dev_tab_%s_s%d" % (c, s), t_link, ("tab", c, s)) for c in P20.TAB for s in range(1901, 1906)]
    dev += [("dev_base_%s_s%d" % (c, s), t_link, ("base", c, s)) for c in ("interleave_q0.05", "interleave_q0.1") for s in (200, 201, 202)]
    dev += [("dev_base_orig_p0.3_s%d" % s, t_link, ("base", "orig_p0.3", s)) for s in (100, 101, 102)]
    run(dev)
    D = [json.loads(p.read_text()) for p in OUT.glob("dev_*.json")]
    sel = {}
    for fam in ("vote", "ffvote"):
        sc = {h: float(np.mean([d["f1"]["%s%d" % (fam, h)] for d in D])) for h in HS}; sel[fam] = dict(score=sc, h=max(sc, key=lambda k: sc[k]))
    (OUT / "selected.json").write_text(json.dumps(sel)); print("selected", sel, flush=True)
    ev = [("eval_tab_%s_s%d" % (c, s), t_link, ("tab", c, s)) for c in P20.TAB for s in range(2411, 2416)]
    ev += [("eval_%s_%s_s%d" % (l, c, s), t_link, (l, c, s)) for l in P20.LINES for c in P20.SPIN for s in (2401, 2402, 2403)]
    for src in ("base", "s71", "s72", "s73"):
        for cond in ("R2", "R5", "X2", "X5", "RX"):
            ev += [("amb_%s_%s_%d" % (src, cond, s), t_amb, (src, cond, s)) for s in (2121, 2122, 2123)]
    for src in ("tabW", "tabG"):
        for cond in ("R2", "R5", "X2", "X5"):
            ev += [("amb_%s_%s_%d" % (src, cond, s), t_amb, (src, cond, s)) for s in range(2121, 2126)]
    run(ev); print("all done", flush=True)
