"""Exp. 1: fidelity/latency of the RO channel candidates against the HF channel."""
import numpy as np, time, json, warnings
warnings.filterwarnings("ignore")
import hf_model as hm, rom

D = np.load("data/hf_data.npz")
Xt, ht, et, st = (D["test_" + k] for k in ("X", "h", "e", "sr"))
Yt = hm.qoi(Xt, ht, et, st)
res = {"hf_latency_mean": float(D["hf_lat"].mean()), "hf_latency_sd": float(D["hf_lat"].std()), "runs": []}


def rel_l2(a, b):
    return float(np.mean(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b - b.mean(1, keepdims=True) + 1e-12, axis=1)))


def rel_l2_abs(a, b):
    return float(np.mean(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)))


for n in [50, 100, 200, 400, 800]:
    X, h, e, s = (D["train_" + k][:n] for k in ("X", "h", "e", "sr"))
    for M in [rom.PODRBF(), rom.PODMLP()]:
        if n == 800 and M.name == "POD-MLP-Ens":
            pass
        t0 = time.time(); M.fit(X, h, e, s); tfit = time.time() - t0
        mu, sd = M.predict_qoi(Xt)
        r = dict(model=M.name, n=n, fit_s=tfit)
        r["mae"] = np.abs(mu - Yt).mean(0).tolist()
        r["rmse"] = np.sqrt(((mu - Yt) ** 2).mean(0)).tolist()
        r["r2"] = (1 - ((mu - Yt) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)).tolist()
        if not np.isnan(sd).all():
            z = np.abs(mu - Yt) / np.maximum(sd, 1e-12)
            r["cov95"] = (z <= 1.96).mean(0).tolist()
            r["nll"] = (0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2).mean(0).tolist()
        if hasattr(M, "predict_fields"):
            hp, ep, sp = M.predict_fields(Xt)
            r["l2_h"] = rel_l2_abs(hp, ht); r["l2_e"] = rel_l2_abs(ep, et); r["l2_s"] = rel_l2_abs(sp, st)
            r["r_pod"] = int(M.pod.r)
        # single-query latency (median of 30)
        lat = []
        for i in range(30):
            t0 = time.perf_counter(); M.predict_qoi(Xt[i:i + 1]); lat.append(time.perf_counter() - t0)
        r["lat_ms"] = 1e3 * float(np.median(lat))
        res["runs"].append(r)
        print(n, M.name, "fit %.1fs" % tfit, "mae", np.round(r["mae"], 4), "r2", np.round(r["r2"], 4),
              "lat %.2f ms" % r["lat_ms"], r.get("cov95"), r.get("l2_h"), flush=True)
    if False:
        # keep POD spectrum and example fields for figures
        P = rom.POD().fit(rom.stack(h, e, s))
        res["pod_sv"] = (P.sv ** 2 / np.sum(P.sv ** 2)).tolist()
        hp, ep, sp = M.predict_fields(Xt[:6])
        np.savez("results/exp1_fields.npz", X=Xt[:6], h=ht[:6], e=et[:6], s=st[:6], hp=hp, ep=ep, sp=sp,
                 mu=mu, sd=sd, Yt=Yt)
old = json.load(open("results/exp1.json"))
old["runs"] = [r for r in old["runs"] if r["model"] not in ("POD-RBF", "POD-MLP-Ens")] + res["runs"]
json.dump(old, open("results/exp1.json", "w"), indent=1)
