"""Protocol 15 (SUPPLEMENT_PROTOCOL_15.md): usage-aware VM and semi-synthetic persistence test on the CMP record."""
import json, os, sys
import numpy as np
import cmp_release as C
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

USAGE = ["USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE", "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET"]


def ro_usage(D, seed=0):
    import pandas as pd
    T = pd.read_csv(os.path.join(C.HERE, "cmp_wafers.csv")); T = T[T.AVG_REMOVAL_RATE < 300].sort_values("t_start").reset_index(drop=True)
    X = np.column_stack([D["X"], T[USAGE].values, D["stage"], D["chamber"]])
    D2 = dict(D); D2["X"] = X
    return C.ro_channel(D2, seed)


def synthetic(D, n_e, eseed, s):
    rng = np.random.default_rng(1000 + eseed); N = D["N"]; inst = np.arange(N) // n_e
    eff = rng.normal(0, s, inst.max() + 1)
    D2 = dict(D); D2["y"] = D["y"] + eff[inst]; D2["synth"] = inst
    return D2


class Design2(C.Design):
    """Design of protocol 14 plus the synthetic entity."""
    def __init__(self, D):
        super().__init__(D); self.o_s = self.p; self.ns = int(D["synth"].max()) + 1; self.p += self.ns

    def z(self, i):
        z = C.Design.z(self, i); z[self.o_s + self.D["synth"][i]] = 1.0
        return z



def run_a(task):
    method, par, k, rho, seed = task
    D = C.load(); mu0, sd0 = ro_usage(D)
    R = C.replay(D, mu0, sd0, method, par, k=k, rho=rho, seed=seed)
    if seed == 0 and rho == 1.0:
        return dict(method=method, par=par, lpd=float(np.nanmean(R["lpd"][C.N0:C.TUNE_END])))
    return dict(method=method, par=par, k=k, rho=rho, seed=seed, m={k_: v for k_, v in C.metrics(R, C.TUNE_END, D["N"]).items() if k_ != "cost_i"})


def run_b(task):
    method, par, n_e, eseed, gseed = task
    D = C.load(); mu0, sd0 = C.ro_channel(D); s = float(np.sqrt(np.mean(sd0[:C.N0] ** 2)))
    D2 = synthetic(D, n_e, eseed, s)
    mu2, sd2 = C.ro_channel(D2)
    R = C.replay(D2, mu2, sd2, method, par, k=3.0, rho=0.2, seed=gseed, des_cls=Design2)
    return dict(method=method, n_e=n_e, eseed=eseed, gseed=gseed, m={k_: v for k_, v in C.metrics(R, C.TUNE_END, D2["N"]).items() if k_ != "cost_i"})
