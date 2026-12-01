"""Protocol 23 reruns with psi_r = 12: ambiguous-record linkage (N21 cells) and RX tracing (A), same seeds as protocol 21."""
import json, os
os.environ["PSI_R"] = "12"
from pathlib import Path
import paperB_supplement21 as P21
P21.OUT = Path("results/supp23/amb12")
if __name__ == "__main__":
    P21.OUT.mkdir(parents=True, exist_ok=True); T = []
    for src in ("base", "s71", "s72", "s73"):
        for cond in ("R2", "R5", "X2", "X5", "RX"):
            T += [("N_%s_%s_%d" % (src, cond, s), P21.tL, (src, cond, s)) for s in (2121, 2122, 2123)]
    for src in ("tabW", "tabG"):
        for cond in ("R2", "R5", "X2", "X5"):
            T += [("N_%s_%s_%d" % (src, cond, s), P21.tL, (src, cond, s)) for s in range(2121, 2126)]
    T += [("A_%s" % m, P21.tA, (m,)) for m in ("true", "fs", "ret")]
    T.sort(key=lambda x: x[0][0] != "A"); P21.run(T); print("all done", flush=True)
