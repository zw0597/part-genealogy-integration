"""Protocol 10 (SUPPLEMENT_PROTOCOL_10.md, paper B), known-onset set-up of protocol 7 (seed-7 scenarios).

(a) Data-driven twin: the RO channel is replaced by gradient-boosted regressors of the characteristics on the
    recorded inputs, trained on the gauged parts before the checkpoint; the residual filter, checkpoint and
    Bayes factors are unchanged. Isolates the contribution of the HF model.
(b) End-to-end: lot faults traced on genealogies whose lot links come from identity resolution of corrupted
    records (Fellegi-Sunter or the decoder) instead of the true links.
"""
import json
import pickle
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

import linkage as LK
import linkage_stress as LS
import tracing as TR
import twin_ops as T

SEED = 7


def gauged_mask(N, rep):
    rng = np.random.default_rng(rep)
    meas = rng.random(N) < T.DEFAULT["rho_m"]; meas[:T.DEFAULT["n_commission"]] = True
    return meas


def ddtwin_pred(L, Y, train):
    """Data-driven RO channel: GBM per characteristic; s.d. from a 20% hold-out of the training parts."""
    rng = np.random.default_rng(0); tr = train.copy(); rng.shuffle(tr); k = int(0.8 * len(tr))
    mu = np.zeros_like(Y); sd = np.zeros_like(Y)
    for q in range(Y.shape[1]):
        g = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      random_state=q).fit(L["Xrec"][tr[:k]], Y[tr[:k], q])
        sd[:, q] = np.std(Y[tr[k:], q] - g.predict(L["Xrec"][tr[k:]]))
        g.fit(L["Xrec"][tr], Y[tr, q]); mu[:, q] = g.predict(L["Xrec"])
    return mu, sd


def score_all(L, O, Y, ents, on, fz, H=600):
    """Twin-residual factors of tracing_bb.run_type for one gate run (same reference segments)."""
    meas_ = O["meas"].copy(); meas_[:300] = False; N = len(Y); ar = np.arange(N)
    Rf = np.nan_to_num(O["rf"]); m1 = meas_.copy(); m1[:fz] = False; m1[on:] = False
    if m1.sum() < 30:
        m1 = meas_.copy(); m1[:fz] = False; m1[fz + 400:] = False
    R = (Rf - Rf[m1].mean(0)) / Rf[m1].std(0)
    postfz = ar >= fz
    av = O["meas"].copy(); av[:300] = False; av[on + H:] = False
    Usig = TR.signatures_R(np.nanmedian(O["rf_den"][m1], 0) * Rf[m1].std(0))
    refC = meas_ & (ar < on) & (ar >= 300)
    vsC = TR.heterogeneity(ents, R, m1 | refC, min_n=10)
    import tracing_alarm as TA
    return {"Twin-residual BF (isotropic)": TR.score_bf(ents, R, av & postfz),
            "Twin-residual BF (isotropic, contrast)": TA.score_contrast_iso(ents, R, av & postfz, vs=vsC),
            "Signature factor": TR.score_contrast(ents, R, av & postfz, Usig, vs=vsC)}, av


def same_set(ents, te, av, on):
    win = av.copy(); win[:on] = False; wi = np.where(win)[0]
    tset = set(wi[np.isin(wi, ents[te][2])])
    return np.array([set(wi[np.isin(wi, e[2])]) == tset for e in ents])


def run_ddtwin(t, nrep=25):
    L = T.load_line(); ents = TR.entity_table(L); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng([SEED, TR.TYPES.index(t)]); out = []
    for rep in range(nrep):
        Y, (ft, fid), on = TR.inject(L, t, rng, L["plant_fields"])
        Lf = dict(L); Lf["Yplant"] = Y
        fz = max(300, int(1000 * np.floor((on - 100) / 1000)))
        meas = gauged_mask(len(Y), rep); train = np.where(meas & (np.arange(len(Y)) < fz))[0]
        mu, sd = ddtwin_pred(L, Y, train)
        O = T.run_gate(Lf, None, (mu, sd), dict(policy="ro_only", refresh=False, seed=rep, freeze_at=fz))
        assert np.array_equal(O["meas"], meas)
        sc, av = score_all(L, O, Y, ents, on, fz); te = key[(ft, fid)]; same = same_set(ents, te, av, on)
        out.append({m: TR.ranks(v, te, same) for m, v in sc.items()})
        print("dd", t, rep, out[-1], flush=True)
    return out


def linked_line(L, method, mode, p, seed):
    rng = np.random.default_rng(seed)
    lots, mes = LS.records(L, rng, p, mode, L["lot"])
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G)
    lab = fsk if method == "fs" else LK.link_genealogy(lots, mes, llr)[0]
    nl = len(L["lots"]); lab = np.where(lab < 0, nl, lab)           # unlinked records: one 'unknown lot'
    L2 = dict(L); L2["lot"] = lab.astype(int); L2["lots"] = list(L["lots"]) + [dict(L["lots"][0])]
    return L2, float(np.mean(lab == L["lot"]))


def run_link(method, mode, p, nrep=25):
    L = T.load_line(); ro, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    L2, acc = linked_line(L, method, mode, p, 400)
    ents = TR.entity_table(L2); key = {(e[0], e[1]): j for j, e in enumerate(ents)}
    rng = np.random.default_rng([SEED, TR.TYPES.index("lot")]); out = []
    for rep in range(nrep):
        Y, (ft, fid), on = TR.inject(L, "lot", rng, L["plant_fields"])     # fault on the true lot
        Lf = dict(L2); Lf["Yplant"] = Y
        fz = max(300, int(1000 * np.floor((on - 100) / 1000)))
        O = T.run_gate(Lf, None, (P[0].copy(), P[1].copy()), dict(policy="ro_only", refresh=False, seed=rep, freeze_at=fz))
        sc, av = score_all(L2, O, Y, ents, on, fz); te = key[("lot", fid)]
        true_members = set(np.where(L["lot"] == fid)[0])
        same = same_set(ents, te, av, on)
        out.append(dict(ranks={m: TR.ranks(v, te, same) for m, v in sc.items()},
                        member_recall=float(len(true_members & set(ents[te][2])) / len(true_members))))
        print("link", method, mode, rep, out[-1], flush=True)
    return dict(link_accuracy=acc, scen=out)
