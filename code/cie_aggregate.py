"""Summarise completed event replays. Run from code/ after both drivers."""
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

RESULTS = Path("results")
rows = json.loads((RESULTS / "cie_event_paired.json").read_text())
assert [r["seed"] for r in rows] == list(range(11, 19))
for row in rows:
    assert row["cold_voi"]["calls"] == row["cold_random"]["calls"] == row["cold_learned"]["calls"]
    assert row["cold_voi"]["refresh_checks"] > 0
    assert row["cold_voi"]["hf_feedback"] <= row["cold_voi"]["hf_gauged"]
    assert row["cold_voi"]["hf_gauged"] <= row["cold_voi"]["calls"]

cold = ("cold_ro", "cold_random", "cold_learned", "cold_audit_refresh", "cold_voi")
mature = ("mature_ro", "mature_voi")
out = {"arms": {}, "paired": {}, "call_range": [
    min(r["cold_voi"]["calls"] for r in rows), max(r["cold_voi"]["calls"] for r in rows)]}

for key in cold + mature:
    values = [r[key] for r in rows]
    out["arms"][key] = {metric: mean(v[metric] for v in values) for metric in
                        ("cost", "calls", "audits", "hold", "FA", "FR", "esc", "miscov",
                         "dec_yield", "hf_gauged", "hf_feedback")}
    out["arms"][key]["total_hf_percent"] = mean(100*(v["calls"] + v["audits"])/v["n"] for v in values)

for test, bases in (("cold_voi", cold[:-1]), ("mature_voi", mature[:-1])):
    for base in bases:
        d = [r[test]["cost"] - r[base]["cost"] for r in rows]
        center = mean(d)
        half = t.ppf(.975, len(d)-1)*stdev(d)/math.sqrt(len(d))
        out["paired"][base] = dict(delta=center, ci=[center-half, center+half],
                                   lower=sum(x < 0 for x in d), n=len(d),
                                   percent=-100*center/out["arms"][base]["cost"])

stress_path = RESULTS / "cie_event_stress.json"
if stress_path.is_file():
    stress = json.loads(stress_path.read_text())
    out["queue_stress"] = {}
    for s in ("base", "shared_load", "shared_load_tight"):
        arms = {}
        for policy in ("voi", "ro_only"):
            group = [r for r in stress if r["setting"] == s and r["policy"] == policy]
            assert len(group) == len(rows)
            arms[policy] = {m: mean(r[m] for r in group)
                            for m in ("cost", "hold", "escalation_calls", "audit_calls", "deadline_misses")}
        out["queue_stress"][s] = arms

print(json.dumps(out, indent=2, allow_nan=False))
(RESULTS / "cie_event_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
