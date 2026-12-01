"""Scenario design for protocol 4 (uses only the HF model and the RO channels, no plant or policy outcomes):
pick a new-variant recipe inside the RO design range where HF predicts >= 90% conforming parts and
the cold-start RO error is at least twice that of the production region."""
import pickle, sys, numpy as np
import hf_model as hm, line_sim as sim
CAND = {
  "prod A.01": [0.78, 620., 7.0, 0.952, 1.10, 1.00, 0.92, 0.85, 0.000, -0.005],
  "B1": [0.95, 540., 6.0, 0.945, 1.15, 1.05, 0.95, 0.85, 0.010, -0.010],
  "B2": [0.65, 720., 8.5, 0.962, 1.00, 0.95, 0.90, 0.85, -0.005, 0.000],
  "B3": [0.90, 680., 8.0, 0.940, 1.20, 1.05, 0.90, 0.80, 0.010, 0.005],
  "B4": [0.70, 520., 6.0, 0.965, 1.05, 1.00, 0.95, 0.90, 0.000, -0.015],
  "B5": [1.00, 600., 7.0, 0.950, 1.10, 1.00, 0.92, 0.85, 0.000, -0.005],
}
if __name__ == "__main__":
    L = sim.simulate(seed=901, nparts=400)
    base = L["Xrec"][:200].copy()
    ro40 = pickle.load(open("data/ro_podgp40.pkl", "rb"))[0]
    for name, R in CAND.items():
        X = base.copy(); rng = np.random.default_rng(5)
        X[:, 0] = R[0] + rng.normal(0, 0.015, len(X)); X[:, 1] = R[1] + rng.normal(0, 10, len(X))
        X[:, 2] = R[2]; X[:, 3] = R[3]; X[:, 10:16] = R[4:10]
        h, e, s = sim.batch_fields(X, nproc=6, chunk=34)
        Yhf = hm.qoi(X, h, e, s, extra_U=np.full(len(X), sim.twin_extra_U()))
        mu, sd = ro40.predict(X)
        err = np.abs(Yhf - mu) / sim.MEAS_SD
        print("%-10s HF conform %.2f  RO40 err/meas %s  mean %.2f  sd/meas %s" % (name, hm.conform(Yhf).mean(),
              np.round(err.mean(0), 2), err.mean(), np.round((sd / sim.MEAS_SD).mean(0), 2)), flush=True)
