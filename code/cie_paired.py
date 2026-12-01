"""Paired replays on the released spinning testbed. Run from code/."""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import twin_ops as twin

SEEDS = tuple(range(11, 19))


def run_seed(seed):
    started = time.monotonic()
    line = twin.load_line()

    def run(ntrain, **options):
        with open("data/ro_podgp%d.pkl" % ntrain, "rb") as handle:
            model, prediction = pickle.load(handle)
        config = dict(seed=seed, budget=0.05, refresh=True, refresh_audit=True,
                      shadow=True, risk_voi=True, policy="voi", observable_events=True)
        config.update(options)
        output = twin.run_gate(line, model, prediction, config)
        print(seed, options, round(time.monotonic()-started, 1), flush=True)
        metrics = {key: val for key, val in output["metrics"].items() if key != "mae_ro"}
        return dict(metrics, calls=int(output["esc"][300:].sum()),
                    audits=int(output["audit"][300:].sum()),
                    hf_gauged=int((output["chan"][300:] & output["meas"][300:]).sum()),
                    hf_feedback=int(sum(output["chan"][300:] & ~np.isnan(output["err"][300:]))),
                    refresh_checks=len(output["refresh_training_times"]))

    cold = run(40)
    target = cold["calls"]
    # Tune a random comparator retrospectively to the observed call count.
    # The cap is enforced online. Each trial uses the same uniforms and inputs.
    for probability in (0.025, 0.05, 0.10, 0.25, 1.00):
        matched = run(40, policy="matched_random", matched_calls=target,
                      matched_probability=probability)
        if matched["calls"] == target:
            break
    if matched["calls"] != target:
        raise RuntimeError("Could not match escalation count for seed %s" % seed)
    for learned_fraction in (0.10, 0.25, 0.50, 1.00):
        learned = run(40, policy="matched_learned", matched_calls=target,
                      matched_probability=learned_fraction)
        if learned["calls"] == target:
            break
    if learned["calls"] != target:
        raise RuntimeError("Could not match learned escalation count for seed %s" % seed)
    results = dict(seed=seed, cold_voi=cold, cold_random=matched, cold_learned=learned,
                   learned_fraction=learned_fraction,
                   random_probability=probability,
                   cold_audit_refresh=run(40, refresh_escalations=False),
                   cold_ro=run(40, policy="ro_only"),
                   mature_voi=run(200, refresh=False),
                   mature_ro=run(200, policy="ro_only", refresh=False))
    Path("results/cie_event_seed_%02d.json" % seed).write_text(json.dumps(results, indent=2, allow_nan=False))
    print("Completed seed", seed, flush=True)
    return results


if __name__ == "__main__":
    seeds = tuple(map(int, sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run_seed, seeds))
    Path("results/cie_event_paired.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
