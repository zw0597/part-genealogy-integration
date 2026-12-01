"""LaTeX tables for protocols 2 and 3 (results/supp2). Run from code/.
Writes tab_paired.tex (seeds 31-50), tab_transport.tex (12 lines) to $TAB_OUT or ../../../latex."""
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
_LATEX = HERE.parents[2] / "latex"
OUT = Path(os.environ.get("TAB_OUT", _LATEX if _LATEX.is_dir() else HERE / "tables"))
S2 = HERE / "results/supp2"


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = mean(d); h = tdist.ppf(0.975, len(d) - 1) * stdev(d) / math.sqrt(len(d))
    return m, m - h, m + h, sum(x < 0 for x in d), len(d)


def fmt(p, nd=3):
    m, lo, hi, w, n = p
    s = ("%+.{0}f [%+.{0}f, %+.{0}f]".format(nd)) % (m, lo, hi)
    return s.replace("+", "$+$").replace("-", "$-$"), "%d/%d" % (w, n)


F = {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in S2.glob("F_s*.json")}
I = {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in S2.glob("I_s*.json")}
seeds = sorted(set(F) & set(I))
R = {s: dict(F[s], **{k: v for k, v in I[s].items() if isinstance(v, dict)}) for s in seeds}


def block(title, rows, ref, nd=3):
    out = [r"\multicolumn{9}{@{}l}{\emph{%s}} \\" % title]
    for lab, k in rows:
        a = [R[s][k] for s in seeds]
        c, h, dy, fa = mean(x["cost"] for x in a), mean(x["hold"] for x in a), mean(x["dec_yield"] for x in a), sum(x["FA"] for x in a)
        calls = mean(x["calls"] for x in a); miss = mean(x["miss"] * x["n"] / 100 for x in a)
        if k == ref:
            diff, wins = "--", "--"
        else:
            diff, wins = fmt(paired([R[s][ref]["cost"] for s in seeds], [R[s][k]["cost"] for s in seeds]), nd)
        out.append(r"%s & %.1f & %.1f & %s & %d & %.2f & %s & %s & %s \\" % (
            lab, calls, h, ("%.0f" % dy) if calls > 0 else "--", fa, miss, ("%%.%df" % nd) % c, wins, diff))
    return out


body = []
body += block("Cold start, 40 HF training runs", [
    ("RO only, unguarded refresh", "cold_ro"), ("VoI-R, unguarded refresh", "cold_voi"),
    ("RO only, safeguarded refresh", "cold_ro_gate"), ("Random, safeguarded, matched calls", "cold_random_gate"),
    ("VoI-R+ (safeguarded, value admission)", "cold_plus")], "cold_plus")
body.append(r"\addlinespace")
body += block("Mature RO, 200 HF training runs", [
    ("RO only, no refresh", "mature_ro_norefresh"), ("VoI-R, unguarded refresh", "mature_voi_refresh"),
    ("VoI-R, no refresh", "mature_voi_norefresh"), ("VoI-R+", "mature_plus")], "mature_plus", 4)
body.append(r"\addlinespace")
body += block(r"Mature RO, 90-s release buffer", [
    ("VoI-R, hard admission test", "tight_voi"), ("VoI-R+, value-weighted admission", "tight_plus")], "tight_plus", 4)
(OUT / "tab_paired.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Event-based spinning replays on 20 new seeds (31--50) under the second and third pre-specified protocols. Calls: discretionary HF calls per run; DY: decisive yield of the escalations (\%%); FA: false accepts summed over the 20 runs; Miss: deadline misses per run; cost per evaluated part. Wins: seeds on which VoI-R+ is cheaper than the comparator; last column: VoI-R+ minus comparator with 95\%% paired $t$ interval. In the safeguarded configurations the hold-out test rejected every candidate refresh.}\label{tab:paired}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrcl@{}}
\toprule
Policy & Calls & Hold (\%%) & DY & FA & Miss & Cost & Wins & VoI-R+ $-$ policy \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(body))

# ------------------------------------------------------------------ transport
rows = [r for p in list(S2.glob("G_*.json")) + list(S2.glob("J_*.json")) for r in json.loads(p.read_text())["rows"]]
arms = [("RO only, unguarded refresh", "ro"), ("VoI-R, unguarded refresh", "voir"),
        ("RO only, safeguarded", "ro_gate"), ("Random, safeguarded", "random_gate"),
        ("Learned cascade, safeguarded", "learned_gate"), ("VoI-R+", "voir_plus")]
body = []
for q in (0.005, 0.015):
    by = {(r["seed"], r["arm"]): r for r in rows if r["quota"] == q}
    ls = sorted({r["seed"] for r in rows if r["quota"] == q})
    body.append(r"\multicolumn{8}{@{}l}{\emph{Cap %.1f\%% of evaluated parts (%d calls)}} \\" % (100 * q, int(q * 4500)))
    for lab, a in arms:
        v = [by[s, a] for s in ls]
        if a == "voir_plus":
            diff, wins = "--", "--"
        else:
            diff, wins = fmt(paired([by[s, "voir_plus"]["cost"] for s in ls], [by[s, a]["cost"] for s in ls]))
        body.append(r"%s & %.3f & %.1f & %.1f & %.1f & %.2f & %s & %s \\" % (
            lab, mean(x["cost"] for x in v), mean(x["hold"] for x in v), mean(x["acc"] for x in v),
            mean(x["calls"] for x in v), mean(x["misses"] for x in v), wins, diff))
    body.append(r"\addlinespace")
(OUT / "tab_transport.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Fixed-cap transport on 12 independently generated spinning lines (three regimes, four lines each; correction kernels locked). Costs per evaluated part; hold and acceptance in \%%; calls and deadline misses per line. Wins: lines on which VoI-R+ is cheaper; last column: VoI-R+ minus the policy with 95\%% paired $t$ interval over lines.}\label{tab:transport}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrcl@{}}
\toprule
Policy & Cost & Hold & Accept & Calls & Misses & Wins & VoI-R+ $-$ policy \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(body[:-1]))
print("written", OUT)

# ------------------------------------------------------------------ ablation of the final configuration (Part L + Part D)
from collections import defaultdict
S1 = HERE / "results/supp"
Lr, Dr = defaultdict(dict), defaultdict(dict)
for p in S2.glob("L_*.json"):
    r = json.loads(p.read_text()); Lr[r["variant"]][r["seed"]] = r["m"]
for p in S1.glob("D_v*.json"):
    r = json.loads(p.read_text()); Dr[r["variant"]][r["seed"]] = r["m"]
full = Lr["Full backfeeding (ours)"]; ls = sorted(full)
spec = [("Full framework (safeguarded refresh)", Lr, "Full backfeeding (ours)"),
        ("Full framework, unguarded refresh", Dr, "Full backfeeding (ours)"),
        ("w/o VoI score (RO-variance)", Lr, "w/o VoI score (RO-variance)"),
        ("w/o deadline-aware admission", Lr, "w/o deadline-aware admission"),
        ("Full, tight deadline (90 s)", Lr, "Full, tight deadline (90 s)"),
        ("w/o admission, tight deadline (90 s)", Lr, "w/o admission, tight deadline (90 s)"),
        (r"w/o $\bar\epsilon$/$\delta$ decomposition", Lr, "w/o eps/delta decomposition"),
        ("w/o genealogy context", Lr, "w/o genealogy context"),
        ("w/o adaptive conformal", Lr, "w/o adaptive conformal"),
        ("w/o irreducible-variance term", Lr, "w/o irreducible-variance term"),
        ("RO only (safeguarded refresh)", Lr, "RO-only")]
body = []
for lab, src, v in spec:
    d = src[v]; vals = [d[s] for s in ls]
    acc = sum(a for s in ls for _, a in d[s].get("refresh_decisions", [])); tot = sum(len(d[s].get("refresh_decisions", [])) for s in ls)
    diff = "--" if (src is Lr and v == "Full backfeeding (ours)") else fmt(paired([full[s]["cost"] for s in ls], [d[s]["cost"] for s in ls]))[0]
    body.append(r"%s & %.2f & %.2f & %.2f & %.2f & %.2f & %s & %.3f & %s \\" % (
        lab, mean(x["miscov"] for x in vals), mean(x["FA"] for x in vals), mean(x["hold"] for x in vals),
        mean(x["calls"] for x in vals), mean(x["miss"] * x["n"] / 100 for x in vals), ("%d/%d" % (acc, tot)) if tot else "--",
        mean(x["cost"] for x in vals), diff))
(OUT / "tab_exp6.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Ablation of the full framework (200 HF training runs, VoI-R, $b=5\%%$). Upper block: event-based simulator, means over eight seeds (11--18); FA, calls (discretionary HF calls) and deadline misses per run; refresh: candidate refreshes adopted by the safeguard; last column: cost of the full framework minus that of the variant with 95\%% paired $t$ interval (negative: the full framework is cheaper). Admission uses the hard test in this table.}\label{tab:exp6}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lcccccccl@{}}
\toprule
Configuration & Miscov.\ (\%%) & FA & Hold (\%%) & Calls & Miss & Refresh & $J$ & Full $-$ variant \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(body))
print("tab_exp6 written")
