"""Protocol 22: three further lines (simulator seeds 74-76), same generator as gen_lines9.py. Run from code/."""
import sys
from concurrent.futures import ProcessPoolExecutor
import gen_lines9 as G9


def one(seed):
    import pickle, time, numpy as np, hf_model as hm, line_sim as ls
    t0 = time.time(); L = ls.simulate(seed=seed)
    ht, et, st = ls.batch_fields(L["Xrec"]); hp, ep, sp = ls.batch_fields(L["Xtrue"], L["wg"])
    L["Yhf"] = hm.qoi(L["Xrec"], ht, et, st, extra_U=np.full(len(ht), ls.twin_extra_U()))
    L["Yplant"] = ls.plant_qoi(L["Xtrue"], L["wg"], L["el"], L["ecc"], L["meas_noise"], hp, ep, sp)
    L["plant_fields"] = (hp.astype(np.float32), ep.astype(np.float32), sp.astype(np.float32))
    L["hf_fields"] = (ht.astype(np.float32), et.astype(np.float32), st.astype(np.float32))
    pickle.dump(L, open("data/line_s%d.pkl" % seed, "wb"))
    return seed, time.time() - t0, float(hm.conform(L["Yplant"]).mean()), len(L["lots"])


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(one, (74, 75, 76)):
            print(r, flush=True)
