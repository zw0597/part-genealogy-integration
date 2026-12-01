"""Diagnostic (not part of the pre-specified protocols): is the RO refresh harmful because the
filter's HF-RO bias state is not reset after a refresh (double correction)? Seeds 51-54."""
import json, sys
import cie_supplement as S
seed, ntrain, arm = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
opts = {"voi_refresh": {}, "voi_reset": dict(reset_eps=True), "voi_norefresh": dict(refresh=False),
        "ro_refresh": dict(policy="ro_only"), "ro_reset": dict(policy="ro_only", reset_eps=True),
        "ro_norefresh": dict(policy="ro_only", refresh=False)}[arm]
m, _ = S.run(seed, ntrain, **opts)
json.dump(dict(seed=seed, ntrain=ntrain, arm=arm, m=m), open("results/diag/%s_n%d_s%d.json" % (arm, ntrain, seed), "w"))
print(seed, ntrain, arm, round(m["cost"], 4), round(m["hold"], 1), m["calls"], [round(x, 4) for x in m["mae_ro"]], flush=True)
