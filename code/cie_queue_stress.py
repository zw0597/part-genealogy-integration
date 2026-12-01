"""Queue sensitivity for the mature decision gate; run from code/."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle

import twin_ops as twin


def run_seed(seed):
    line = twin.load_line()
    with open("data/ro_podgp200.pkl", "rb") as handle:
        model, predicted = pickle.load(handle)
    rows = []
    for label, audit, deadline in (
        ("base", .005, 150), ("shared_load", .15, 150), ("shared_load_tight", .15, 110)
    ):
        common = dict(seed=seed, observable_events=True, budget=.05, refresh=False,
                      shadow=True, risk_voi=True, audit=audit, deadline=deadline)
        for policy in ("voi", "ro_only"):
            o = twin.run_gate(line, model, predicted, dict(common, policy=policy))
            metrics = o["metrics"]
            rows.append(dict(seed=seed, setting=label, policy=policy, cost=metrics["cost"],
                             hold=metrics["hold"], escalation_calls=int(o["esc"][300:].sum()),
                             audit_calls=int(o["audit"][300:].sum()),
                             deadline_misses=int(o["miss"][300:].sum()), FA=metrics["FA"]))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for group in pool.map(run_seed, range(11, 19)) for row in group]
    Path("results/cie_event_stress.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
