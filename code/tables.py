"""Generate LaTeX tables directly from result files (numbers never typed by hand)."""
import json, numpy as np, collections, sys
OUT = "/home/claude/paper/"


def t_exp1():
    E = json.load(open("results/exp1.json"))
    rows = []
    for n in [100, 200, 800]:
        for m in ["POD-RBF", "POD-MLP-Ens", "Direct QoI-GP", "POD-GP"]:
            r = [x for x in E["runs"] if x["model"] == m and x["n"] == n][0]
            fld = (r"%.2f / %.1f / %.1f" % (100 * r["l2_h"], 100 * r["l2_e"], 100 * r["l2_s"])) if "l2_h" in r else "--"
            cov = (r"%.2f / %.2f / %.2f" % tuple(r["cov95"])) if "cov95" in r else "--"
            nll = (r"%.2f" % r["nll"][2]) if "nll" in r else "--"
            rows.append(r"%s & %s & %s & %.4f & %.5f & %.3f & %.4f / %.4f / %.3f & %s & %s & %.2f \\" % (
                n if m == "POD-RBF" else "", m + (r" ($r$=%d)" % r["r_pod"] if "r_pod" in r else ""), fld,
                r["mae"][0], r["mae"][1], r["mae"][2], r["r2"][0], r["r2"][1], r["r2"][2], cov, nll, r["lat_ms"]))
        if n != 800: rows.append(r"\addlinespace")
    body = "\n".join(rows)
    tex = r"""\begin{table}[t]
\centering
\caption{Accuracy, calibration and latency of RO-channel candidates on 500 HF test runs. Field errors are relative $L_2$ errors (\%%) of $h$ / $\bar\varepsilon$ / $\sigma_r$; MAE and $R^2$ are given for $h_{\min}$, $\varphi$, $U$; coverage is that of nominal 95\%% Gaussian intervals; NLL is the mean negative log-likelihood of $U$. HF single-query latency: %.0f$\pm$%.0f\,ms.}\label{tab:exp1}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}rlccccccccc@{}}
\toprule
$n_{tr}$ & Model & Field $L_2$ (\%%) & \multicolumn{3}{c}{MAE} & $R^2$ & 95\%% coverage & NLL$_U$ & Latency \\
\cmidrule(lr){4-6}
 & & $h$ / $\bar\varepsilon$ / $\sigma_r$ & $h_{\min}$ (mm) & $\varphi$ & $U$ (g\,mm) & $h_{\min}$ / $\varphi$ / $U$ & $h_{\min}$ / $\varphi$ / $U$ & & (ms) \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (1e3 * E["hf_latency_mean"], 1e3 * E["hf_latency_sd"], body)
    open(OUT + "tab_exp1.tex", "w").write(tex)


def agg(path):
    R = json.load(open(path)); g = collections.defaultdict(list)
    for r in R: g[(r["name"], r.get("cfg", {}).get("budget"))].append(r["m"])
    return g


def ms(v, key, f="%.3f", scale=1.0):
    a = np.array([x[key] for x in v]) * scale
    return (f % a.mean()) + ((r"$\pm$" + f % a.std()) if len(a) > 1 else "")


def t_exp2():
    g = agg("results/exp2.json")
    rows = []
    def row(lbl, v):
        acc = np.mean([x["acc"] for x in v]); n = v[0]["n"]
        esc_ppm = np.mean([x["FA"] / max(x["acc"] / 100 * x["n"], 1) * 1e6 for x in v])
        return r"%s & %s & %s & %s & %s & %.0f & %s & %s & %s & %s \\" % (
            lbl, ms(v, "hold", "%.2f"), ms(v, "esc", "%.2f"), ms(v, "dec_yield", "%.1f"), ms(v, "FA", "%.1f"), esc_ppm,
            ms(v, "FR", "%.1f"), ms(v, "miss", "%.2f"), ms(v, "cost_q", "%.4f"), ms(v, "cost", "%.4f"))
    rows.append(row("RO-only gate", [r["m"] for r in json.load(open("results/exp2b.json")) if r["name"] == "RO-only" and r["cfg"]["seed"] in (11, 12, 13)]))
    rows.append(row("HF for every ambiguous part ($M=1$)", g[("HF-for-all (M=1)", None)]))
    rows.append(row("HF, unlimited capacity ($M=100$)", g[("HF unlimited (M=100)", None)]))
    rows.append(r"\midrule")
    for b in [0.03, 0.05, 0.08]:
        rows.append(r"\multicolumn{10}{@{}l}{\emph{Budget $b=%d\%%$}}\\" % round(100 * b))
        for p, lbl in [("Random", "Random"), ("Ambiguity", "Ambiguity"), ("RO-variance", "RO variance"),
                       ("VoI, c_HF=0", r"VoI, hold-only value, $c_{HF}$ test off"), ("VoI (ours)", r"VoI, hold-only value")]:
            if (p, b) in g: rows.append(row(r"\quad " + lbl, g[(p, b)]))
        vr = [r["m"] for r in json.load(open("results/exp2b.json")) if r["name"] == "VoI-R (ours)" and r["cfg"]["budget"] == b and r["cfg"]["seed"] in (11, 12, 13)]
        rows.append(row(r"\quad \textbf{VoI-R, risk-adjusted (ours)}", vr))
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{@{}l}{\emph{Cold start: RO channel trained on 40 HF runs, RO refresh active, $b=5\%$}}\\")
    C0 = json.load(open("results/exp2_cold.json"))
    for nm, lbl in [("RO-only", "RO-only gate (refresh from audits)"), ("VoI", "VoI, hold-only value"), ("VoI+", r"\textbf{VoI-R, risk-adjusted (ours)}")]:
        v = [r["m"] for r in C0 if r["name"] == nm]
        rows.append(r"\quad %s & %s & %s & %s & %s & -- & %s & -- & -- & %s \\" % (lbl, ms(v, "hold", "%.2f"), ms(v, "esc", "%.2f"), ms(v, "dec_yield", "%.1f"), ms(v, "FA", "%.1f"), ms(v, "FR", "%.1f"), ms(v, "cost", "%.4f")))
    tex = r"""\begin{table}[t]
\centering
\caption{Release-gate performance under different arbitration policies (parts 301--12\,000; mean$\pm$s.d.\ over three seeds for budgeted policies). Hold, HF calls and misses in \%% of parts; decisive yield in \%% of escalations; escape rate in false accepts per million accepted parts; $J_q$ excludes and $J$ includes the HF call cost.}\label{tab:exp2}
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lccccccccc@{}}
\toprule
Policy & Hold & HF calls & Yield & FA & Escape (ppm) & FR & Miss & $J_q$ & $J$ \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows)
    open(OUT + "tab_exp2.tex", "w").write(tex)


def t_exp3():
    R = json.load(open("results/exp3.json"))
    rows = []
    for r in R:
        m = r["m"]
        esc_ppm = m["FA"] / max(m["acc"] / 100 * m["n"], 1) * 1e6
        rows.append(r"%s & %.4f / %.5f / %.3f & %.4f / %.5f / %.3f & %.2f & %.2f & %d & %.0f & %.2f & %.2f & %.4f \\" % (
            r["name"], *m["mae_ro"], *m["ro_hf_mae"], m["miscov"], m["width_ro"], m["FA"], esc_ppm, m["hold"], m["esc"], m["cost"]))
    tex = r"""\begin{table}[t]
\centering
\caption{Residual-backfeeding variants under tool-wear, lot and lubricant drift (VoI gate, $b=5\%%$). Twin MAE is the RO-channel predictive error against the gauge; RO--HF MAE is the error of the (refreshed) RO model against HF; $\bar q_{\mathrm{RO}}$ is the mean RO conformal quantile.}\label{tab:exp3}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lccccccccc@{}}
\toprule
Variant & Twin MAE & RO--HF MAE & Miscov. & $\bar q_{\mathrm{RO}}$ & FA & Escape & Hold & HF & $J$ \\
 & $h_{\min}$ / $\varphi$ / $U$ & $h_{\min}$ / $\varphi$ / $U$ & (\%%) & & & (ppm) & (\%%) & (\%%) & \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows)
    open(OUT + "tab_exp3.tex", "w").write(tex)


def t_exp4():
    E = json.load(open("results/exp4_linkage.json"))
    meths = ["Exact key join", "Rule canonicalisation", "Canonical + edit distance", "Fellegi-Sunter (EM)", "Ours (FS + genealogy constraints)"]
    rows = []
    for m in meths:
        cells = []
        for p in ["0.05", "0.1", "0.2", "0.3"]:
            v = E[p][m]; cells.append("%.2f / %.2f / %.2f" % (v[0], v[1], v[2]))
        rows.append(m.replace("Ours (FS + genealogy constraints)", r"\textbf{Ours} (FS + genealogy constraints)") + " & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    for m, lbl in [("rev_exact", "Revision: exact"), ("rev_canon", "Revision: canonicalised"), ("rev_ours", r"Revision: \textbf{ours} (+ effectivity)")]:
        cells = ["%.2f / %.2f / %.2f" % tuple(E[p][m][:3]) for p in ["0.05", "0.1", "0.2", "0.3"]]
        rows.append(lbl + " & " + " & ".join(cells) + r" \\")
    tex = r"""\begin{table}[t]
\centering
\caption{Identity resolution of MES part records to SAP lots and PLM revisions (precision / recall / F1 in \%%, mean of three corruption seeds) at key-corruption rates of 5--30\%%.}\label{tab:exp4}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lcccc@{}}
\toprule
Method & 5\%% & 10\%% & 20\%% & 30\%% \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows)
    open(OUT + "tab_exp4.tex", "w").write(tex)


def t_exp5():
    E = json.load(open("results/exp5_tracing.json"))
    types = ["lot", "tool", "lathe", "lub"]; tl = {"lot": "Material lot", "tool": "Roller tool", "lathe": "Lathe runout", "lub": "Lubricant batch"}
    rows = []
    for m, rk in E["ranks"].items():
        cells = []; allr = []
        for t in types:
            r = np.array(rk[t]); allr += list(r)
            cells.append("%.0f / %.0f" % (100 * np.mean(r == 1), 100 * np.mean(r <= 3)))
        allr = np.array(allr)
        rows.append(m.replace("Ours", r"\textbf{Ours}") + " & " + " & ".join(cells) + " & %.0f / %.0f & %.3f" % (100 * np.mean(allr == 1), 100 * np.mean(allr <= 3), np.mean(1 / allr)) + r" \\")
    d = E["delays"]
    rows.append(r"\midrule")
    for m in d:
        cells = []
        for t in types:
            v = np.array(d[m][t], float); ok = ~np.isnan(v)
            cells.append(("%.0f (%d/%d)" % (np.median(v[ok]), ok.sum(), len(v))) if ok.any() else "-- (0/%d)" % len(v))
        rows.append("Detection delay, %s & " % m.replace("Ours", r"\textbf{ours}") + " & ".join(cells) + r" & & \\")
    tex = r"""\begin{table}[t]
\centering
\caption{Inverse tracing of injected latent faults (25 scenarios per type, %d candidate entities, evidence from the gauged parts in the 600 parts after onset). Top-1 / top-3 accuracy in \%%; MRR over all 100 scenarios. Detection delay: median number of parts after onset until the true entity is ranked first with posterior $>0.9$ and stays there (scenarios detected within 1500 parts in brackets).}\label{tab:exp5}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lcccccc@{}}
\toprule
Method & %s & All & MRR \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (E["n_entities"], " & ".join(tl[t] for t in types), "\n".join(rows))
    open(OUT + "tab_exp5.tex", "w").write(tex)


def t_exp6():
    R = json.load(open("results/exp6.json"))
    rows = []
    for r in R:
        m = r["m"]
        if r["name"] == "rho_m=0.05":
            rows.append(r"\midrule")
        esc_ppm = m["FA"] / max(m["acc"] / 100 * m["n"], 1) * 1e6
        name = r["name"].replace("rho_m", r"$\rho_m$").replace("alpha", r"$\alpha$").replace("delay", "$D$").replace("audit", r"$\rho_a$").replace("eps/delta", r"$\bar\epsilon$/$\delta$")
        rows.append(r"%s & %.2f & %d & %.0f & %.2f & %.2f & %.2f & %.4f \\" % (name, m["miscov"], m["FA"], esc_ppm, m["hold"], m["esc"], m["miss"], m["cost"]))
    tex = r"""\begin{table}[t]
\centering
\caption{Ablation (upper block) and sensitivity (lower block) of the full framework (VoI gate, $b=5\%%$, RO refresh on).}\label{tab:exp6}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lccccccc@{}}
\toprule
Configuration & Miscov.\ (\%%) & FA & Escape (ppm) & Hold (\%%) & HF (\%%) & Miss (\%%) & $J$ \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % "\n".join(rows)
    open(OUT + "tab_exp6.tex", "w").write(tex)


if __name__ == "__main__":
    for f in sys.argv[1:]: globals()[f]()
