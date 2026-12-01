"""Paper B tables for protocol 24: sequence-aware linkage baselines (tab_seqlink) and the common candidate pool (tab_pool)."""
import glob, json, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
J = lambda p: json.load(open(p))
S = J(HERE / "results/supp24_summary.json"); h = S["selected"]["vote"]["h"]
M = ["fs", "ffill", "vote%d" % h, "mono", "ret12"]


def row(name, vals, fmt):
    t = [fmt % v for v in vals]; b = max(float(x) for x in t)
    return name + " & " + " & ".join((r"\textbf{" + x + "}") if float(x) == b else x for x in t) + r" \\"


TAB = [("W_orig_0.1", "usage windows, original, 10\\%"), ("W_orig_0.3", "usage windows, original, 30\\%"), ("W_unseen_0.3", "usage windows, unseen, 30\\%"),
       ("G_orig_0.1", "goods issue, original, 10\\%"), ("G_orig_0.3", "goods issue, original, 30\\%"), ("G_unseen_0.3", "goods issue, unseen, 30\\%")]
SPN = [("orig_p0.3", "original corruption, 30\\%"), ("unseen_p0.3", "unseen corruption, 30\\%"), ("interleave_q0.02", "2\\% of parts interleaved"),
       ("interleave_q0.05", "5\\% of parts interleaved"), ("interleave_q0.1", "10\\% of parts interleaved"), ("realistic_p0.3", "goods-issue records, 30\\%")]
AMB = [("spin|R2", "spinning, rework 2\\%"), ("spin|R5", "spinning, rework 5\\%"), ("spin|X2", "spinning, conflicting records 2\\%"),
       ("spin|X5", "spinning, conflicting records 5\\%"), ("spin|RX", "spinning, rework, conflicts and interleaving"),
       ("tab|R2", "tablets, rework 2\\%"), ("tab|R5", "tablets, rework 5\\%"), ("tab|X2", "tablets, conflicting records 2\\%"), ("tab|X5", "tablets, conflicting records 5\\%")]
a = [row(n, [S["cells"]["tab|" + k][m] for m in M], "%.1f") for k, n in TAB]
b = [row(n, [S["cells"]["spin|" + k][m] for m in M], "%.2f") for k, n in SPN]
c = [row(n, [S["amb"][k][m]["part"] for m in M], "%.2f") for k, n in AMB]
P = S["pooled"]; pt, ps = P["tab"]["ret_minus_ffill"], P["spin"]["ret_minus_ffill"]
fv = "ffvote%d" % S["selected"]["ffvote"]["h"]
cap = (r"Sequence-aware baselines for identity resolution. Fellegi--Sunter (F--S) links smoothed along each consumption stream by forward filling "
       r"of unlinked records (+ fill) or by a vote over the F--S lots of the $\pm h$ neighbouring records (+ vote, $h=%d$ selected on development seeds from $\{2,5,10\}$), "
       r"against the monotone decoder and the decoder with returns ($\psi_r=\psi$). (a, b) F1 of lot links (\%%) on the new seeds of the return-penalty study "
       r"(tablets five seeds, spinning lines mean of four lines $\times$ three seeds). (c) Part-level accuracy (\%%) under the ambiguous records of \cref{tab:amb} "
       r"(tablets: both record types). Best value per row in bold. Pooled difference of the decoder with returns minus forward filling, the strongest baseline: "
       r"tablets %+.2f [%+.2f, %+.2f] (%d/%d cells $\times$ seeds won), spinning lines %+.2f [%+.2f, %+.2f] (%d/%d, %d tie; 95\%% $t$-interval). "
       r"Forward filling followed by the vote reached %.1f\%% (tablets) and %.1f\%% (spinning lines) pooled F1, below forward filling alone.") % (
       h, pt["mean"], pt["lo"], pt["hi"], pt["wins"], pt["n"], ps["mean"], ps["lo"], ps["hi"], ps["wins"], ps["n"], ps["ties"], P["tab"]["mean"][fv], P["spin"]["mean"][fv])
(OUT / "tab_seqlink.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{%s}\label{tab:seqlink}
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Sequence-aware F--S} & \multicolumn{2}{c}{Decoder} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Records, corruption, rate & F--S & + fill & + vote & Monotone & With returns \\
\midrule
\multicolumn{6}{@{}l}{\emph{(a) Tablet record, F1}} \\
%s
\multicolumn{6}{@{}l}{\emph{(b) Spinning lines, F1}} \\
%s
\multicolumn{6}{@{}l}{\emph{(c) Ambiguous records on top of 20\%% key corruption, part-level accuracy}} \\
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (cap, "\n".join(a), "\n".join(b), "\n".join(c)))

# ---------------------------------------------------------------- common candidate pool
MS = [("Ours", "Signature factor, matched contrast (proposed)"), ("Twin-residual BF (isotropic, contrast)", "Twin-residual BF, isotropic, contrast"),
      ("Twin-residual BF (isotropic)", "Twin-residual BF, isotropic"), ("Black-box residual BF (GBM)", "Black-box residual BF (GBM)"), ("Raw-quality BF", "Raw-quality BF")]
Q = [r for p in glob.glob(str(HERE / "results/supp21/C_*.json")) + glob.glob(str(HERE / "results/supp22/C_*.json")) for r in J(p)["rows"]]
own = {}
for m, _ in MS:
    rk = []
    for r in Q:
        s = np.array([-np.inf if x is None else x for x in r["scores"][m]]); sm = np.isin(np.arange(len(s)), r["same"])
        rk.append(int(np.sum((s > s[r["true"]]) & ~sm)) + 1)
    rk = np.array(rk); own[m] = (100 * np.mean(rk == 1), 100 * np.mean(rk <= 3))
U = S["U24"]["common"]; OP = S["orig_pools"]
rows = [r"%s & %.1f & %.1f & %.1f & %.1f & %.1f \\" % (n, OP[m], own[m][0], own[m][1], U[m]["top1"], U[m]["top3"]) for m, n in MS]
mr, mb = U["mcnemar_Raw-quality BF"], U["mcnemar_Black-box residual BF (GBM)"]
cap2 = (r"Complaint-triggered tracing on each method's own candidate pool and on a common pool (all %d complaint-triggered faults of the released line and six new lines). "
        r"Own pool: entities with evidence for the method (mean size, Cand.); common pool: entities scored by all five methods, plus members of the true entity's "
        r"confounded group (mean %.1f, median %.0f). Top-1 and top-3 accuracy in \%%. On the common pool, %d faults were ranked first only by the proposed factor and %d only "
        r"by the raw-quality factor (McNemar $p<10^{-60}$), and %d and %d against black-box residuals ($p<10^{-38}$).") % (U["n"], U["pool_mean"], U["pool_median"], mr[0], mr[1], mb[0], mb[1])
(OUT / "tab_pool.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{%s}\label{tab:pool}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Own pool} & \multicolumn{2}{c}{Common pool} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Method & Cand. & Top-1 & Top-3 & Top-1 & Top-3 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (cap2, "\n".join(rows)))
print(open(OUT / "tab_seqlink.tex").read()); print(open(OUT / "tab_pool.tex").read())
