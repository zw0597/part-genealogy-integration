"""Protocol 21 (paper B), N21 tracing: lot faults traced on part-level genealogies resolved from ambiguous records.
The physical lot of each part is the interleaved lot (tl); faults are injected on it, and the true genealogy is tl."""
import numpy as np, pickle
import linkage as LK
import linkage_amb as LA
import tracing as TR
import tracing_p10 as TP
import twin_ops as T


def lines(L, method, seed=2121):
    rng = np.random.default_rng(seed); lots, mes, tl = LA.spin_records(L, rng, 0.05, 0.05, 0.05)
    Lt = dict(L); Lt["lot"] = tl.astype(int)                         # physical truth
    if method == "true":
        return Lt, Lt, 1.0
    _, P = LA.evaluate(lots, mes); lab = LA.part_labels(mes, P[method])
    nl = len(L["lots"]); arr = np.array([lab[LK.serial(i)] for i in range(len(L["t"]))])
    arr = np.where(arr < 0, nl, arr)
    L2 = dict(L); L2["lot"] = arr.astype(int); L2["lots"] = list(L["lots"]) + [dict(L["lots"][0])]
    return Lt, L2, float(np.mean(arr == tl))


def run(method, nrep=25):
    L = T.load_line(); _, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    Lt, L2, acc = lines(L, method)
    ents = TR.entity_table(L2); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng([TP.SEED, TR.TYPES.index("lot")]); out = []
    for rep in range(nrep):
        Y, (ft, fid), on = TR.inject(Lt, "lot", rng, L["plant_fields"])
        Lf = dict(L2); Lf["Yplant"] = Y
        fz = max(300, int(1000 * np.floor((on - 100) / 1000)))
        O = T.run_gate(Lf, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=rep, freeze_at=fz))
        sc, av = TP.score_all(L2, O, Y, ents, on, fz); te = key[("lot", fid)]
        same = TP.same_set(ents, te, av, on)
        out.append({m: TR.ranks(v, te, same) for m, v in sc.items()})
        print("amb", method, rep, out[-1], flush=True)
    return dict(part_accuracy=acc, scen=out)
