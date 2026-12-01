"""Prospective-cap transport study on independent spinning lines. Run from code/."""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

import hf_model as hf
import line_sim as sim
import twin_ops as twin

N = 4800
START = 300
QUOTAS = (.005, .015)
REGIMES = {
    "nominal": ({}, {"S_mean": 60., "deadline": 150.}),
    "short_runs": ({"takt": 10., "tool_life": 650, "lot_sizes": (110, 170),
                    "lubrication_life": 450}, {"S_mean": 60., "deadline": 120.}),
    "variable_material": ({"takt": 18., "material_sd": .022, "lubrication_life": 650,
                          "lubrication_sd": .017}, {"S_mean": 80., "S_cv": .50, "deadline": 180.}),
}
LINE_SEEDS = {name: tuple(range(101 + 4*j, 105 + 4*j))
              for j, name in enumerate(REGIMES)}
ARM = {
    "ro": {"policy": "ro_only"},
    "random": {"policy": "matched_random", "matched_probability": .10},
    "learned": {"policy": "matched_learned", "matched_probability": .10},
    "voir": {"policy": "voi"},
}


def base_model():
    with open("data/ro_podgp40.pkl", "rb") as f:
        return pickle.load(f)


def development_kernels():
    line = twin.load_line()
    model, predictions = base_model()
    correction = model.refit(line["Xrec"][:START], line["Yhf"][:START], predictions[0][:START])
    return tuple(gp.kernel_ for gp, _ in correction.corr)


def make_line(name, seed):
    process, _ = REGIMES[name]
    line = sim.simulate(seed=seed, nparts=N, recipe_starts=(0, 1600, 3200), **process)
    twin_y, plant_y = [], []
    for a in range(0, N, 400):
        sl = slice(a, a+400)
        x, x_true = line["Xrec"][sl], line["Xtrue"][sl]
        twin_y.append(hf.qoi(x, *hf.fields(x), extra_U=sim.twin_extra_U()))
        h,e,s = hf.fields(x_true, line["wg"][sl])
        plant_y.append(sim.plant_qoi(x_true, line["wg"][sl], line["el"][sl],
                                    line["ecc"][sl], line["meas_noise"][sl], h, e, s))
    line.update(Yhf=np.vstack(twin_y), Yplant=np.vstack(plant_y))
    return line


def one(args):
    name, seed, kernels = args
    reestimated = kernels is None
    quotas = (.015,) if reestimated else QUOTAS
    line = make_line(name, seed)
    model, _ = base_model()
    model.m.rng = np.random.default_rng(1729)
    predicted = model.predict(line["Xrec"])
    common = dict(REGIMES[name][1], seed=1000+seed, observable_events=True,
                  refresh=True, refresh_audit=True,
                  shadow=True, risk_voi=True, n_commission=START)
    if not reestimated:
        common["refresh_kernels"] = kernels
    rows = []
    for quota in quotas:
        k = int(quota*(N-START))
        for arm, options in ARM.items():
            output = twin.run_gate(line, model, predicted, dict(
                common, **options, budget=quota, matched_calls=k, fixed_quota_rate=quota))
            path = np.cumsum(output["esc"][START:])
            assert np.all(path <= np.floor(quota*np.arange(1, N-START+1) + 1e-12))
            m = output["metrics"]
            row = dict(regime=name, seed=seed, quota=quota, limit=k, arm=arm,
                       calls=int(path[-1]), audits=int(output["audit"][START:].sum()),
                       misses=int(output["miss"][START:].sum()),
                       **{z:m[z] for z in ("cost","FA","FR","hold","dec_yield","bad","n")})
            rows.append(row)
    key = "refit" if reestimated else "transfer"
    Path(f"results/{key}_{seed}.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(name, seed, "complete", flush=True)
    return rows


def summarize(rows):
    results = {}
    for quota in QUOTAS:
        by = {(r["seed"], r["arm"]):r for r in rows if r["quota"]==quota}
        all_seeds = sum(LINE_SEEDS.values(), ())
        cohorts = {"overall": all_seeds, **LINE_SEEDS}
        results[str(quota)] = {}
        for name, ids in cohorts.items():
            arms = {arm: {x:mean(by[i, arm][x] for i in ids) for x in
                          ("cost","calls","audits","FA","FR","hold","misses","dec_yield","bad")}
                    for arm in ARM}
            comparisons = {}
            for ctrl in ("ro", "random", "learned"):
                diff = [by[i,"voir"]["cost"]-by[i,ctrl]["cost"] for i in ids]
                center = mean(diff)
                half = t.ppf(.975, len(diff)-1)*stdev(diff)/len(diff)**.5
                comparisons[ctrl] = dict(delta=center, ci=[center-half, center+half],
                                         lower=int(sum(x<0 for x in diff)),
                                         pct=-100*center/arms[ctrl]["cost"])
            results[str(quota)][name] = dict(n_lines=len(ids),arms=arms,comparisons=comparisons)
    return results


if __name__ == "__main__":
    kernels = development_kernels()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for part in pool.map(one, [(k, s, kernels) for k, seeds in LINE_SEEDS.items()
                                                for s in seeds]) for row in part]
    Path("results/cie_transfer_rows.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    Path("results/cie_transfer_summary.json").write_text(json.dumps(summarize(rows), indent=2, allow_nan=False))
