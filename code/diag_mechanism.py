"""Diagnostic: why does the RO refresh raise holds? Seed 51, cold start, RO-only gate."""
import sys, numpy as np
import cie_supplement as S, twin_ops as T
arm = sys.argv[1]
opts = dict(policy="ro_only") if arm == "refresh" else dict(policy="ro_only", refresh=False)
mdl, pred = S.model(40); cfg = dict(S.BASE, seed=51); cfg.update(opts)
O = T.run_gate(S.line(), mdl, (pred[0].copy(), pred[1].copy()), cfg)
Y = S.line()["Yplant"]
for a, b in ((300, 1000), (1001, 2000), (2001, 4000), (4001, 8000), (8001, 12000)):
    sl = slice(a, b); ro = O["chan"][sl] == 0
    e = np.abs(Y[sl] - O["mu_ro"][sl]).mean(0); sd = O["sd_ro"][sl].mean(0)
    print(arm, (a, b), "err", np.round(e, 4), "sd", np.round(sd, 4), "err/sd", np.round(e / sd, 2),
          "q %.2f width %s hold %.2f" % (O["q"][sl][ro].mean(), np.round((O["q"][sl][ro][:, None] * O["sd_ro"][sl][ro]).mean(0), 4),
                                        np.mean(O["dec"][sl] == "H")), flush=True)
print(arm, "refresh at", O["refresh_at"])
