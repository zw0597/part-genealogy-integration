"""Protocol 9: three further base lines for the tracing study (same generator as data/line_base.pkl,
simulator seeds 71-73). Run from code/: python gen_lines9.py"""
import pickle, sys, time
import numpy as np
import hf_model as hm
import line_sim as ls


def main():
    for seed in (71, 72, 73):
        t0 = time.time()
        L = ls.simulate(seed=seed)
        ht, et, st = ls.batch_fields(L["Xrec"])
        hp, ep, sp = ls.batch_fields(L["Xtrue"], L["wg"])
        L["Yhf"] = hm.qoi(L["Xrec"], ht, et, st, extra_U=np.full(len(ht), ls.twin_extra_U()))
        L["Yplant"] = ls.plant_qoi(L["Xtrue"], L["wg"], L["el"], L["ecc"], L["meas_noise"], hp, ep, sp)
        L["plant_fields"] = (hp.astype(np.float32), ep.astype(np.float32), sp.astype(np.float32))
        L["hf_fields"] = (ht.astype(np.float32), et.astype(np.float32), st.astype(np.float32))
        pickle.dump(L, open("data/line_s%d.pkl" % seed, "wb"))
        print(seed, "%.0f s" % (time.time() - t0), "conf", hm.conform(L["Yplant"]).mean(), "lots", len(L["lots"]),
              "tools", len(L["tools"]), "lub", L["lub"].max() + 1, flush=True)


if __name__ == "__main__":
    main()
