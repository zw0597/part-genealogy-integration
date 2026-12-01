"""Queueing model of the HF channel: Pollaczek-Khinchine mean wait and an
exponential-tail deadline-miss approximation versus discrete-event simulation."""
import numpy as np, json
from scipy.stats import lognorm

TAKT, SM, CV, DL = 15.0, 60.0, 0.30, 150.0


def analytic(b, S=SM, cv=CV, deadline=DL):
    lam = b / TAKT; rho = lam * S; ES2 = S ** 2 * (1 + cv ** 2)
    if rho >= 1: return np.inf, 1.0, rho, np.inf
    W_pk = lam * ES2 / (2 * (1 - rho))
    W = 0.5 * ((1 - b) + cv ** 2) * rho / (1 - rho) * S        # Kingman G/G/1, c_a^2 = 1 - b
    s = np.sqrt(np.log(1 + cv ** 2)); dist = lognorm(s, scale=S * np.exp(-0.5 * s ** 2))
    # P(W > w) ~ rho * exp(-w * rho / W): exponential tail with the P-K mean (Kingman-type)
    x = np.linspace(0, deadline, 2001); dx = x[1] - x[0]
    pS = dist.pdf(x)
    PW_gt = lambda w: np.where(w < 0, 1.0, rho * np.exp(-np.maximum(w, 0) * rho / max(W, 1e-9)))
    miss = 1 - dist.cdf(deadline) + np.sum(pS * PW_gt(deadline - x)) * dx - 0.0
    miss = float(np.clip(miss, 0, 1))
    return W, miss, rho, W_pk


def des(b, S=SM, cv=CV, deadline=DL, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * TAKT; e = rng.random(n) < b
    s = np.sqrt(np.log(1 + cv ** 2)); Sd = S * rng.lognormal(-0.5 * s ** 2, s, n)
    free = 0.0; W = []; miss = []
    for i in np.where(e)[0]:
        st = max(t[i], free); free = st + Sd[i]; W.append(st - t[i]); miss.append(free - t[i] > deadline)
    return float(np.mean(W)), float(np.mean(miss))


if __name__ == "__main__":
    out = []
    for b in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22]:
        Wa, ma, rho, Wpk = analytic(b); Wd, md = des(b)
        out.append(dict(b=b, rho=rho, W_kingman=Wa, W_pk=Wpk, W_des=Wd, miss_an=ma, miss_des=md))
        print(out[-1])
    json.dump(out, open("results/queue_val.json", "w"), indent=1)
