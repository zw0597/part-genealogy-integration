"""Discrete spinning-turning line simulator with part-level genealogy.
Produces recorded inputs (what SAP/PLM/MES store), hidden plant states, HF-twin
fields/QoIs at recorded inputs and plant QoIs at hidden true inputs."""
import numpy as np
import hf_model as hm
from multiprocessing import Pool

NPARTS = 12000
TAKT = 15.0                      # s between parts at the gate
TOOL_LIFE = 1200                 # parts per roller tool
LUB_BATCH = 900
SHIFT = 1920                     # parts per 8-h shift
EL_NOM = 0.012                   # nominal lathe runout [mm]
U_TURN_GAIN, U_ECC_GAIN, ECC_SD = 90.0, 30.0, 0.02
MEAS_SD = np.array([0.002, 0.0008, 0.05])
RECIPES = {  # f, n, r, c, k1..k4, d3, d4
    "RCP-PK6-A.01": [0.78, 620., 7.0, 0.952, 1.10, 1.00, 0.92, 0.85, 0.000, -0.005],
    "RCP-PK6-A.02": [0.74, 600., 7.5, 0.957, 1.05, 1.00, 0.95, 0.85, 0.005, -0.010],
    "RCP-PK6-A.03": [0.80, 640., 7.0, 0.950, 1.12, 1.02, 0.90, 0.82, 0.000, 0.000],
}
REV_START = [0, 4000, 8000]


def _chunk_fields(args):
    X, wg = args
    return hm.fields(X, wg)


def batch_fields(X, wg=None, nproc=2, chunk=1500):
    if wg is None: wg = np.ones(len(X))
    parts = [(X[i:i + chunk], wg[i:i + chunk]) for i in range(0, len(X), chunk)]
    with Pool(nproc) as p:
        res = p.map(_chunk_fields, parts)
    return tuple(np.concatenate([r[k] for r in res]) for k in range(3))


def simulate(seed=7, nparts=NPARTS, *, takt=TAKT, tool_life=TOOL_LIFE,
             lot_sizes=(220, 280), lubrication_life=LUB_BATCH, lubrication_sd=0.008,
             material_sd=0.010, recipe_starts=REV_START):
    rng = np.random.default_rng(seed)
    i = np.arange(nparts)
    t = i * takt
    spin = i % 2                                   # S1 / S2 alternate
    lathe = rng.integers(0, 2, nparts)
    # material lots: per spin machine sequence of coils
    lot = np.empty(nparts, int); lots = []
    for m in range(2):
        idx = np.where(spin == m)[0]; k = 0
        while k < len(idx):
            size = int(rng.integers(lot_sizes[0], lot_sizes[1] + 1))
            lid = len(lots)
            lots.append(dict(id=lid, machine=m, Kc=rng.uniform(495, 545), nc=rng.uniform(0.195, 0.245),
                             dK=rng.normal(0, material_sd), dn=rng.normal(0, 0.003), t0=rng.normal(2.50, 0.01),
                             size=size))
            lot[idx[k:k + size]] = lid; k += size
    # roller tools
    tool = np.empty(nparts, int); w = np.empty(nparts); tools = []
    for m in range(2):
        idx = np.where(spin == m)[0]
        for k0 in range(0, len(idx), tool_life):
            tid = len(tools); seg = idx[k0:k0 + tool_life]
            tools.append(dict(id=tid, machine=m, wg=rng.uniform(1.2, 2.0)))
            tool[seg] = tid; w[seg] = np.arange(len(seg)) / tool_life
    lub = i // lubrication_life
    lub_mu = rng.normal(0.10, lubrication_sd, lub.max() + 1)
    shift = i // SHIFT; crew = shift % 3
    rev = np.searchsorted(recipe_starts, i, side="right") - 1
    revnames = list(RECIPES)
    R = np.array([RECIPES[revnames[r]] for r in rev])
    f = R[:, 0] + rng.normal(0, 0.015, nparts)
    n = R[:, 1] + rng.normal(0, 10, nparts)
    T = 22 + 6 * np.sin(2 * np.pi * t / 86400.) + rng.normal(0, 1, nparts)
    Lt = np.array([[lots[l][k] for k in ("Kc", "nc", "dK", "dn", "t0")] for l in lot])
    t0_true = Lt[:, 4] + rng.normal(0, 0.008, nparts)
    t0_meas = t0_true + rng.normal(0, 0.003, nparts)
    Xrec = np.column_stack([f, n, R[:, 2], R[:, 3], t0_meas, Lt[:, 0], Lt[:, 1], np.full(nparts, 0.10),
                            T, w, R[:, 4:10]])
    Xtrue = Xrec.copy()
    Xtrue[:, 4] = t0_true
    Xtrue[:, 5] = Lt[:, 0] * (1 + Lt[:, 2]); Xtrue[:, 6] = Lt[:, 1] + Lt[:, 3]
    Xtrue[:, 7] = lub_mu[lub]
    wg = np.array([tools[k]["wg"] for k in tool])
    el = np.where(lathe == 0, 0.010, 0.014)
    ecc = np.abs(rng.normal(0, ECC_SD, nparts))
    meas_noise = rng.standard_normal((nparts, 3)) * MEAS_SD
    return dict(i=i, t=t, spin=spin, lathe=lathe, lot=lot, tool=tool, lub=lub, crew=crew, shift=shift,
                rev=rev, Xrec=Xrec, Xtrue=Xtrue, wg=wg, el=el, ecc=ecc, meas_noise=meas_noise,
                lots=lots, tools=tools, revnames=revnames)


def twin_extra_U():
    return np.sqrt((U_TURN_GAIN * EL_NOM) ** 2 + (U_ECC_GAIN * ECC_SD) ** 2)


def plant_qoi(Xtrue, wg, el, ecc, noise, h=None, e=None, sr=None, ripple=None):
    if h is None:
        h, e, sr = batch_fields(Xtrue, wg)
    h = h + 0.010                                      # unmodelled springback (thickness)
    if ripple is not None:                             # chipped-roller ripple
        h = h - np.abs(ripple[:, None] * np.sin(2 * np.pi * hm.S / 2.2)[None, :]) * hm.zone_s[None, :]
    extra = np.sqrt((U_TURN_GAIN * el) ** 2 + (U_ECC_GAIN * ecc) ** 2)
    Y = hm.qoi(Xtrue, h, e, sr, extra_U=extra)
    Y[:, 1] -= 0.002                                   # unmodelled under-fill bias
    return Y + noise


if __name__ == "__main__":
    import time, pickle
    L = simulate()
    t0 = time.time()
    ht, et, st = batch_fields(L["Xrec"])
    print("twin HF", time.time() - t0)
    t0 = time.time()
    hp, ep, sp = batch_fields(L["Xtrue"], L["wg"])
    print("plant HF", time.time() - t0)
    L["Yhf"] = hm.qoi(L["Xrec"], ht, et, st, extra_U=np.full(len(ht), twin_extra_U()))
    L["Yplant"] = plant_qoi(L["Xtrue"], L["wg"], L["el"], L["ecc"], L["meas_noise"], hp, ep, sp)
    L["plant_fields"] = (hp.astype(np.float32), ep.astype(np.float32), sp.astype(np.float32))
    L["hf_fields"] = (ht.astype(np.float32), et.astype(np.float32), st.astype(np.float32))
    pickle.dump(L, open("data/line_base.pkl", "wb"))
    Y = L["Yplant"]; print("plant conf", hm.conform(Y).mean(), "HF conf", hm.conform(L["Yhf"]).mean())
    print("discrepancy mean", (Y - L["Yhf"]).mean(0), "sd", (Y - L["Yhf"]).std(0))
