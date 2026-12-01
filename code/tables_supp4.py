"""LaTeX tables for SUPPLEMENT_PROTOCOL_4.md. Run from code/ after cie_supplement4_summary.py."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
_LATEX = HERE.parents[2] / "latex"
OUT = Path(os.environ.get("TAB_OUT", _LATEX if _LATEX.is_dir() else HERE / "tables"))
S = json.loads((HERE / "results/cie_supplement4_summary.json").read_text())


def ci(p, nd=3, pct=False):
    s = ("%+.{0}f [%+.{0}f, %+.{0}f]".format(nd)) % (p["delta"], p["ci"][0], p["ci"][1])
    return s.replace("+", "$+$").replace("-", "$-$")


def pc(x):
    return ("%+.0f\\%%" % x).replace("+", "$+$").replace("-", "$-$")


# ------------------------------------------------------------------ misspecified plants + tracing
names = {"M0": "None (released testbed)", "M1": "Lot $\\times$ tool interaction", "M2": "Unmodelled drift",
         "M3": "Nonlinear tool wear", "Mall": "All three", "Mall2": "All three, doubled"}
rows = []
for k in ("M0", "M1", "M2", "M3", "Mall", "Mall2"):
    r = S["N"][k]; a = r["arms"]; p = r["paired"]["final - static_aci"]; q = r["paired"]["final - global_kf"]
    rows.append(r"%s & %.3f & %.3f & %.3f & %.3f & %s (%d/%d) & %s & %.2f / %.2f \\" % (
        names[k], a["static_aci"]["cost"], a["global_kf"]["cost"], a["contextual_kf"]["cost"], a["final"]["cost"],
        pc(-p["pct"]), p["lower"], p["n"], pc(-q["pct"]), a["final"]["miscov"], a["final"]["miscov_amb"]))
T = S["T"]
trow = []
for m, lab in (("Raw-quality BF", "Raw-quality BF"), ("Black-box residual BF (GBM)", "Black-box residual BF (GBM)"),
               ("Twin-residual BF (isotropic)", "Twin-residual BF (isotropic)"), ("Ours", r"\textbf{Ours}"),
               ("Ours, misspecified signatures", "Ours, misspecified signatures")):
    v = T[m]
    trow.append(r"%s & %s & %.0f / %.0f & %.3f \\" % (lab, " & ".join("%.0f / %.0f" % (v[t]["top1"], v[t]["top3"]) for t in ("lot", "tool", "lathe", "lub")),
                                                     v["all"]["top1"], v["all"]["top3"], v["all"]["mrr"]))
(OUT / "tab_misspec.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Structurally misspecified plants (fourth protocol; seeds 61--68, 200 HF training runs, $b=5\%%$). The plant adds structure that the filter cannot represent: a lot $\times$ tool interaction and an unmodelled AR(1) drift (each with 0.5 times the standard deviation of the tool-level discrepancy), and nonlinear tool-specific wear ($g_t w^3$, up to that standard deviation). (a) Cost per part of adaptive calibration without a filter, the global and contextual filters, and the final framework (decomposed contextual filter, VoI-R+); cost change of the final framework against the first two (lines on which it is cheaper); realised RO miscoverage overall and within the stratum of RO-ambiguous gauged parts (target 2.5\%%). (b) Tracing of the 100 injected faults of \cref{tab:exp5} on the plant with all three misspecifications: top-1 / top-3 accuracy (\%%) and MRR.}\label{tab:misspec}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrlll@{}}
\multicolumn{8}{@{}l}{(a) Release cost} \\
\toprule
Misspecification & ACI only & Global KF & Context.\ KF & Final & vs ACI only & vs global & Miscov.\ all / ambig. \\
\midrule
%s
\bottomrule
\end{tabular}}

\vspace{6pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lcccccc@{}}
\multicolumn{7}{@{}l}{(b) Tracing under all three misspecifications} \\
\toprule
Method & Material lot & Roller tool & Lathe runout & Lubricant batch & All & MRR \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % ("\n".join(rows), "\n".join(trow)))

# ------------------------------------------------------------------ measured replays
order = [("TubeBEND", s) for s in ("0.045/0.75", "0.050/1.00", "0.055/1.25")] + \
        [("RDDAC %s" % g, "%d MAD" % w) for g in ("concave", "convex") for w in (4, 6, 8, 12, 16)]
O = {(o["dataset"], o["spec"]): o for o in S["O"]}
rows = []
for key in order:
    o = O[key]; f, v, ad = o["arms"]["filtered_ro"], o["arms"]["voir"], o["arms"]["adaptive_ro"]; d = o["voir_minus_filtered"]
    sig = d["ci"][1] < 0 or d["ci"][0] > 0
    lab = key[0].replace("RDDAC ", "Press ")
    rows.append(r"%s & %s%s & %.1f & %.1f / %.1f & %.1f / %.1f & %.3f & %.3f & %.3f & %d / %d & %s%s \\" % (
        lab, key[1], r"$^\dagger$" if o["degenerate"] else "", o["bad"], f["acc"], f["hold"], v["acc"], v["hold"],
        ad["cost"], f["cost"], v["cost"], f["FA"], v["FA"],
        ("%+.3f [%+.3f, %+.3f]" % (d["delta"], d["ci"][0], d["ci"][1])).replace("+", "$+$").replace("-", "$-$"),
        r"$^{*}$" if sig else ""))
(OUT / "tab_transport_measured.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Measured-data replays with pilot-defined limits and a 10\%% discretionary cap (fourth protocol). TubeBEND limits: ovality and angle half-width in degrees; press limits: multiples of the scaled MAD of the pilot order. Accept / hold in \%% for filtered RO and VoI-R; costs per evaluated part, including the adaptive RO gate without filter; FA: false releases (filtered RO / VoI-R); last column: VoI-R minus filtered RO with a 95\%% block-bootstrap interval (2000 resamples; blocks: production orders for the press, 20-tube blocks for TubeBEND; $^{*}$: interval excludes zero). $^\dagger$Degenerate setting (more than 50\%% nonconforming parts), reported but excluded from the headline count.}\label{tab:transport_measured}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrccccccl@{}}
\toprule
Replay & Limits & Nonconf.\ (\%%) & Filtered RO & VoI-R & $J$ adaptive & $J$ filtered & $J$ VoI-R & FA & VoI-R $-$ filtered \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows))

# ------------------------------------------------------------------ new variant
if "M" in S:
    M = S["M"]; rows = []
    for nt, lab in ((40, "Immature (40 runs)"), (200, "Mature (200 runs)")):
        b = M["n%d" % nt]
        for arm, al in (("norefresh", "No refresh"), ("unguarded", "Unguarded refresh"), ("safeguarded", "Safeguarded refresh")):
            a = b["arms"][arm]
            if arm == "norefresh":
                d1 = d2 = "--"
            else:
                d1 = ci(b["paired"]["%s - norefresh" % arm]); d2 = ci(b["paired"]["%s - norefresh (variant segment)" % arm])
            rows.append(r"%s & %s & %.3f & %.1f & %.3f & %.1f & %.1f & %d & %s & %s \\" % (
                lab if arm == "norefresh" else "", al, a["cost"], a["hold"], a["seg_cost"], a["seg_hold"], a["seg_acc"],
                a["seg_FA"], ("%d/%d" % (a["accepted"], a["candidates"])) if a["candidates"] and arm == "safeguarded" else "--", d2))
        rows.append(r"\addlinespace")
    (OUT / "tab_variant.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{New product variant (fourth protocol; eight new lines, 4800 parts, recipe A.01 up to part 1600 and variant B2 afterwards, 30 first-article HF runs of B2; VoI-R with value-weighted admission, $b=5\%%$). Costs per part over all evaluated parts and over the variant segment; holds and acceptance in \%%; FA summed over the eight lines in the variant segment; refreshes adopted by the safeguard; last column: variant-segment cost minus that without refresh, with 95\%% paired $t$ interval over lines.}\label{tab:variant}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrrrrrcl@{}}
\toprule
Surrogate & Refresh & $J$ all & Hold & $J$ variant & Hold & Accept & FA & Adopted & $\Delta J$ variant vs no refresh \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows[:-1]))
print("written")
