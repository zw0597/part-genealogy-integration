"""Exp. 2 (arbitration), Exp. 3 (residual backfeeding under drift), Exp. 6 (ablation/sensitivity)."""
import numpy as np, pickle, json, sys, time
from multiprocessing import Pool
import twin_ops as T

L = T.load_line()
RO, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
n0 = 300


def one(args):
    name, cfg = args
    t0 = time.time()
    O = T.run_gate(L, RO, (P[0].copy(), P[1].copy()), cfg)
    m = O["metrics"]; m["wall_s"] = time.time() - t0
    Y = L["Yplant"]
    m["mae_ro"] = np.abs(O["mu_ro"][n0:] - Y[n0:]).mean(0).tolist()
    m["ro_hf_mae"] = np.abs(O["ro_mu_final"][n0:] - L["Yhf"][n0:]).mean(0).tolist()
    m["width_ro"] = np.mean(O["q"][n0:][O["chan"][n0:] == 0])
    keep = None
    if cfg.get("keep"):
        keep = dict(mu_ro=O["mu_ro"], sd_ro=O["sd_ro"], q=O["q"], chan=O["chan"], err=O["err"], dec=O["dec"],
                    esc=O["esc"], lam=O["lam"], wait=O["wait"], lat=O["lat"], ro_mu=O["ro_mu_final"],
                    eps_hat=O["eps_hat"], refresh_at=O["refresh_at"], good=O["good"], meas=O["meas"])
    return name, cfg, m, keep


def exp2():
    jobs = [("RO-only (conformal)", dict(policy="ro_only", refresh=False))]
    jobs.append(("HF-for-all (M=1)", dict(policy="hf_all", refresh=False)))
    jobs.append(("HF unlimited (M=100)", dict(policy="voi", M=100, lam0=0.0, eta=0.0, c_hf=0.0, refresh=False)))
    for b in [0.01, 0.02, 0.03, 0.05, 0.08]:
        for pol, lab in [("random", "Random"), ("sigma", "RO-variance"), ("ambig", "Ambiguity"), ("voi", "VoI (ours)")]:
            for s in range(3):
                jobs.append((lab, dict(policy=pol, budget=b, refresh=False, seed=11 + s)))
    # HF service-time sensitivity (fixed budget)
    for b in [0.01, 0.03, 0.05, 0.08]:
        for s in range(3):
            jobs.append(("VoI, c_HF=0", dict(policy="voi", budget=b, c_hf=0.0, refresh=False, seed=11 + s)))
    for S in [30.0, 60.0, 120.0]:
        for pol, lab in [("sigma", "RO-variance"), ("voi", "VoI (ours)"), ("random", "Random")]:
            jobs.append((lab + "|S=%g" % S, dict(policy=pol, budget=0.05, S_mean=S, refresh=False)))
    jobs.append(("VoI (ours)|keep", dict(policy="voi", budget=0.05, refresh=False, keep=True)))
    with Pool(2) as p:
        res = p.map(one, jobs)
    json.dump([dict(name=a, cfg={k: v for k, v in b.items()}, m=c) for a, b, c, d in res], open("results/exp2.json", "w"), indent=1)
    for a, b, c, d in res:
        if d is not None: pickle.dump(d, open("results/exp2_keep.pkl", "wb"))
        print(a, b.get("budget"), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k in ("acc", "hold", "FA", "FR", "esc", "miss", "cost", "cost_q", "dec_yield", "lat_p95")})


def exp3():
    base = dict(policy="voi", budget=0.05, keep=True)
    V = [("Static twin", dict(kf=False, aci=False, static_cal=True, refresh=False, tau=False)),
         ("Static + ACI", dict(kf=False, aci=True, refresh=False, tau=False)),
         ("Global KF", dict(context=False, decompose=False, refresh=False)),
         ("Contextual KF", dict(context=True, decompose=False, refresh=False)),
         ("Decomposed contextual KF", dict(context=True, decompose=True, refresh=False)),
         ("Full backfeeding (ours)", dict(context=True, decompose=True, refresh=True))]
    jobs = []
    for n, c in V:
        cc = dict(base); cc.update(c); jobs.append((n, cc))
    with Pool(2) as p:
        res = p.map(one, jobs)
    json.dump([dict(name=a, m=c) for a, b, c, d in res], open("results/exp3.json", "w"), indent=1)
    pickle.dump({a: d for a, b, c, d in res}, open("results/exp3_keep.pkl", "wb"))
    for a, b, c, d in res:
        print(a, {k: (np.round(v, 4).tolist() if isinstance(v, (list, float)) else v) for k, v in c.items()
                  if k in ("acc", "hold", "FA", "FR", "esc", "cost", "miscov", "mae_ro", "ro_hf_mae", "width_ro")})


def exp6():
    full = dict(policy="voi", budget=0.05, refresh=True)
    A = [("Full framework", {}),
         ("w/o VoI score (RO-variance)", dict(policy="sigma")),
         ("w/o deadline-aware admission", dict(adm_off=True)),
         ("Full, tight deadline (90 s)", dict(deadline=90.0)),
         ("w/o admission, tight deadline (90 s)", dict(deadline=90.0, adm_off=True)),
         ("w/o eps/delta decomposition", dict(decompose=False)),
         ("w/o genealogy context", dict(context=False)),
         ("w/o adaptive conformal", dict(aci=False, static_cal=True)),
         ("w/o RO refresh", dict(refresh=False)),
         ("w/o irreducible-variance term", dict(tau=False))]
    jobs = []
    for n, c in A:
        cc = dict(full); cc.update(c); jobs.append((n, cc))
    for rho in [0.05, 0.10, 0.20, 0.50]:
        cc = dict(full); cc.update(rho_m=rho); jobs.append(("rho_m=%g" % rho, cc))
    for au in [0.0, 0.0025, 0.01]:
        cc = dict(full); cc.update(audit=au); jobs.append(("audit=%g" % au, cc))
    cc = dict(full); cc.update(o3_all=True); jobs.append(("O3 from all escalations", cc))
    for dl in [0, 40, 200]:
        cc = dict(full); cc.update(delay=dl); jobs.append(("delay=%d" % dl, cc))
    for al in [0.02, 0.05, 0.10]:
        cc = dict(full); cc.update(alpha=al); jobs.append(("alpha=%g" % al, cc))
    with Pool(2) as p:
        res = p.map(one, jobs)
    json.dump([dict(name=a, m=c) for a, b, c, d in res], open("results/exp6.json", "w"), indent=1)
    for a, b, c, d in res:
        print(a, {k: (np.round(v, 4).tolist() if isinstance(v, (list, float)) else v) for k, v in c.items()
                  if k in ("acc", "hold", "FA", "FR", "esc", "miss", "cost", "cost_q", "miscov")})


if __name__ == "__main__":
    {"2": exp2, "3": exp3, "6": exp6}[sys.argv[1]]()
