"""All result figures (vector PDF).

usage (from this folder):  python figures.py fig3 fig4 fig6 fig7 fig8
Output goes to $FIG_OUT if set, else to ../../../latex/figs (if present), else to ./figs.
"""
import numpy as np, json, pickle, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import ticker

# common style of the data figures (Arial/Helvetica to match the TikZ schematics, Okabe-Ito colours)
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
         "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
         "mathtext.sf": "sans", "mathtext.fallback": "stixsans",
         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
         "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
         "lines.linewidth": 1.4, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
         "legend.frameon": False, "legend.borderaxespad": 0.3, "legend.handletextpad": 0.5, "legend.columnspacing": 1.2,
         "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42}
plt.rcParams.update(STYLE)
# style of the original submission, kept only to reproduce fig5 unchanged
STYLE_V1 = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
            "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
            "lines.linewidth": 1.4, "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "savefig.dpi": 300,
            "pdf.fonttype": 42}
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#555555"]
MK = ["o", "s", "^", "D", "v", "P", "X"]
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
_LATEX = os.path.normpath(os.path.join(HERE, "..", "..", "..", "latex", "figs"))
OUT = os.environ.get("FIG_OUT", _LATEX if os.path.isdir(_LATEX) else os.path.join(HERE, "figs"))
os.makedirs(OUT, exist_ok=True)


def panel(ax, s):
    """panel label of the original submission (fig5 only)"""
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def label_panels(fig, axes, labels=None, pad=5.0):
    """Bold panel labels, left-aligned with the y-axis label of each panel and placed just above the axes
    (or level with the axes title); computed after layout so they never run into neighbouring panels."""
    labels = labels or ["(%s)" % chr(97 + k) for k in range(len(axes))]
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); top = 0.0
    for ax, s in zip(axes, labels):
        bb = ax.yaxis.get_tightbbox(r)
        ext = ax.get_window_extent(r)
        x0 = min(bb.x0, ext.x0) if bb is not None else ext.x0 - 4 * fig.dpi / 72
        y0 = ext.y1 + pad * fig.dpi / 72
        if ax.get_title():
            y0 = ax.title.get_window_extent(r).y0
        t = fig.text(*inv.transform((x0, y0)), s, fontsize=9, fontweight="bold", ha="left", va="bottom")
        top = max(top, inv.transform((0, t.get_window_extent(r).y1))[1])
    return top


def below(fig, axes, gap=4.0):
    """figure y just below the x-axis labels of the given axes"""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    y = min(a.get_tightbbox(r).y0 for a in axes) - gap * fig.dpi / 72
    return fig.transFigure.inverted().transform((0, y))[1]


def log_ticks(axis, subs=(1.0, 2.0, 5.0)):
    """readable labelled ticks on a log axis (1-2-5 sequence, plain decimals) with unlabelled minor ticks"""
    axis.set_major_locator(ticker.LogLocator(base=10, subs=subs))
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, p: ("%.6f" % v).rstrip("0").rstrip(".")))
    axis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(1, 10)))
    axis.set_minor_formatter(ticker.NullFormatter())


def fig3():
    import hf_model as hm, rom
    D = np.load("data/hf_data.npz")
    F = np.load("results/exp1_fields.npz")
    E = json.load(open("results/exp1.json"))
    x = F["X"][1:2]
    h, e, hist = hm.hf_solve(x, return_history=True)
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.05), gridspec_kw=dict(wspace=0.62))
    for p, (hh, ee) in enumerate(hist):
        ax[0].plot(hm.S, hh[0], color=C[p], label="pass %d" % (p + 1))
        ax[1].plot(hm.S, ee[0], color=C[p])
    ax[0].axhspan(-1, hm.LSL_H, color="#bbbbbb", alpha=0.25, lw=0)
    ax[0].set_ylim(1.95, 2.62); ax[0].set_xlabel("generatrix $s$ (mm)"); ax[0].set_ylabel("wall thickness $h$ (mm)")
    ax[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), ncol=1, handlelength=1.2, fontsize=6.3, labelspacing=0.3)
    ax[0].text(59, 1.965, "below LSL", fontsize=6.3, color="#555555", ha="right")
    ax[1].set_xlabel("generatrix $s$ (mm)"); ax[1].set_ylabel(r"strain $\bar\varepsilon$ (-)")
    for a in ax[:2]:
        a.axvspan(hm.GROOVE[0], hm.GROOVE[1], color="#f3e7d3", alpha=0.6, lw=0, zorder=0)
    ax[0].text(42, 2.585, "groove\nzone", fontsize=6.3, color="#8a6d3b", ha="center", va="top")
    j = 1
    ax[2].plot(hm.S, F["s"][j], color="#333333", label="HF")
    ax[2].plot(hm.S, F["sp"][j], color=C[1], ls="--", label="RO")
    ax[2].set_xlabel("generatrix $s$ (mm)"); ax[2].set_ylabel(r"residual stress $\sigma_r$ (MPa)")
    ax[2].legend(loc="lower left", handlelength=1.6)
    sv = np.array(E["pod_sv"])
    ax[3].semilogy(np.arange(1, 41), 1 - np.cumsum(sv)[:40], color=C[0], marker="o", ms=2.5)
    ax[3].axhline(1e-5, color="#888888", lw=0.8, ls=":")
    ax[3].text(41.5, 1.5e-5, "truncation\n$10^{-5}$", fontsize=6.3, color="#555555", ha="right", va="bottom", linespacing=1.05)
    ax[3].set_xlabel("POD rank $r$"); ax[3].set_ylabel("unexplained energy")
    label_panels(fig, ax)
    fig.savefig(os.path.join(OUT, "fig3_testbed.pdf"), bbox_inches="tight"); plt.close(fig)


def fig4():
    E = json.load(open("results/exp1.json"))
    models = ["POD-RBF", "POD-MLP-Ens", "Direct QoI-GP", "POD-GP"]
    names = [r"$h_{\min}$ MAE (mm)", r"$\varphi$ MAE (--)", r"$U$ MAE (g mm)"]
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.05), gridspec_kw=dict(wspace=0.62, width_ratios=[1, 1, 1, 1.12]))
    for mi, m in enumerate(models):
        R = [r for r in E["runs"] if r["model"] == m]
        n = [r["n"] for r in R]
        for k in range(3):
            ax[k].loglog(n, [r["mae"][k] for r in R], color=C[mi], marker=MK[mi], ms=3.5, label=m)
    for k, lim in enumerate([(1.7e-3, 4.2e-2), (2.8e-4, 4.4e-3), (0.1, 1.0)]):
        ax[k].set_xlabel("HF training runs $n_{tr}$"); ax[k].set_ylabel(names[k])
        ax[k].set_xlim(42, 950)
        ax[k].set_xticks([50, 100, 200, 400, 800]); ax[k].set_xticklabels(["50", "100", "200", "400", "800"])
        ax[k].xaxis.set_minor_locator(ticker.NullLocator())
        ax[k].set_ylim(*lim); log_ticks(ax[k].yaxis)
        ax[k].tick_params(axis="y", labelsize=6.5)
    h, l = ax[0].get_legend_handles_labels()
    pa, pc = ax[0].get_position(), ax[2].get_position()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, handlelength=1.8,
               bbox_to_anchor=((pa.x0 + pc.x1) / 2, 1.0))
    lat = [np.median([r["lat_ms"] for r in E["runs"] if r["model"] == m and r["n"] == 200]) for m in models]
    lat.append(1e3 * E["hf_latency_mean"])
    ax[3].barh(range(5), lat, color=C[:4] + ["#333333"], height=0.6)
    ax[3].set_xscale("log"); ax[3].set_yticks([])
    ax[3].set_xticks([1e-1, 1e1, 1e3]); ax[3].set_xticks([1e-2 * 10 ** k for k in range(7)], minor=True)
    ax[3].xaxis.set_minor_formatter(ticker.NullFormatter())
    ax[3].set_xlabel("single-query latency (ms)"); ax[3].grid(axis="y", visible=False)
    for i, v in enumerate(lat):
        nm = ["POD-RBF", "POD-MLP-Ens", "QoI-GP", "POD-GP", "HF solve"][i]
        if i < 4: ax[3].text(v * 1.3, i, nm + ("  %.2f" % v), va="center", fontsize=6.3)
        else: ax[3].text(v / 1.3, i, nm + "  %.0f" % v, va="center", ha="right", fontsize=6.3, color="white")
    ax[3].set_xlim(0.05, 6e3); ax[3].set_ylim(-0.6, 4.6)
    label_panels(fig, ax)
    fig.savefig(os.path.join(OUT, "fig4_channels.pdf"), bbox_inches="tight"); plt.close(fig)



def agg2():
    import collections
    R = json.load(open("results/exp2.json"))
    g = collections.defaultdict(list)
    for r in R: g[(r["name"], r["cfg"].get("budget"))].append(r["m"])
    return g


def fig5():
    # unchanged figure of the submission: reproduced with the original style
    with plt.rc_context():
        plt.rcdefaults(); plt.rcParams.update(STYLE_V1); _fig5()


def _fig5():
    g = agg2(); Q = json.load(open("results/queue_val.json"))
    pols = ["Random", "RO-variance", "Ambiguity", "VoI (ours)"]
    B = [0.01, 0.02, 0.03, 0.05, 0.08]
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.05), gridspec_kw=dict(wspace=0.5))
    X2 = json.load(open("results/exp2b.json"))
    ro = dict(cost=np.mean([r["m"]["cost"] for r in X2 if r["name"] == "RO-only" and r["cfg"]["seed"] in (11, 12, 13)]))
    lab = {"Random": "random", "RO-variance": "RO variance", "Ambiguity": "ambiguity", "VoI (ours)": "VoI, hold-only"}
    for pi, p in enumerate(pols):
        for k, key in enumerate(["cost", "dec_yield"]):
            m = np.array([np.mean([x[key] for x in g[(p, b)]]) for b in B])
            s = np.array([np.std([x[key] for x in g[(p, b)]]) for b in B])
            xb = np.array(B) * 100 + (pi - 2) * 0.12
            ax[k].errorbar(xb, m, yerr=s, color=C[pi], marker=MK[pi], ms=3.5, capsize=1.5, lw=1.2, elinewidth=0.7, label=lab[p])
    BR = [0.01, 0.03, 0.05, 0.08]
    for k, key in enumerate(["cost", "dec_yield"]):
        v = [[r["m"][key] for r in X2 if r["name"] == "VoI-R (ours)" and r["cfg"]["budget"] == b and r["cfg"]["seed"] in (11, 12, 13)] for b in BR]
        ax[k].errorbar(np.array(BR) * 100 + 2 * 0.12, [np.mean(a) for a in v], yerr=[np.std(a) for a in v], color="#000000", marker="*", ms=5.5,
                       capsize=1.5, lw=1.5, elinewidth=0.7, label="VoI-R (ours)")
    hro = ax[0].axhline(ro["cost"], color="#333333", ls=":", lw=1, label="RO-only gate")
    ax[0].legend(handles=[hro], frameon=False, loc="lower right", fontsize=6.2)
    ax[0].set_xlabel("HF budget $b$ (% of parts)"); ax[0].set_ylabel("expected cost $J$ per part")
    ax[1].set_xlabel("HF budget $b$ (% of parts)"); ax[1].set_ylabel("decisive yield (%)")
    ax[1].legend(frameon=False, loc="upper right", fontsize=6.2, handlelength=1.4, bbox_to_anchor=(1.02, 1.0))
    ax[1].set_ylim(0, 80)
    b = np.array([q["b"] for q in Q])
    ax[2].plot(b * 100, [q["W_des"] for q in Q], color="#333333", marker="o", ms=3, label="simulation")
    ax[2].plot(b * 100, [q["W_kingman"] for q in Q], color=C[0], ls="--", label="Kingman")
    ax[2].plot(b * 100, [q["W_pk"] for q in Q], color=C[1], ls=":", label="M/G/1 (P-K)")
    ax[2].set_xlabel("escalation rate $b$ (%)"); ax[2].set_ylabel(r"mean HF wait $\bar W$ (s)"); ax[2].set_yscale("log")
    ax[2].legend(frameon=False, loc="upper left", fontsize=6.2, handlelength=1.6)
    ax[3].plot(b * 100, 100 * np.array([q["miss_des"] for q in Q]), color="#333333", marker="o", ms=3, label="simulation")
    ax[3].plot(b * 100, 100 * np.array([q["miss_an"] for q in Q]), color=C[0], ls="--", label="approximation")
    ax[3].axhline(5, color="#888888", lw=0.8, ls=":"); ax[3].text(22, 1.0, r"$\epsilon_{\mathrm{miss}}=5\%$", ha="right", fontsize=6.3, color="#555555")
    ax[3].set_xlabel("escalation rate $b$ (%)"); ax[3].set_ylabel("deadline-miss prob. (%)")
    ax[3].legend(frameon=False, loc="upper left", fontsize=6.2, bbox_to_anchor=(0.0, 0.9))
    for k, a in enumerate(ax): panel(a, "(%s)" % "abcd"[k])
    fig.savefig(os.path.join(OUT, "fig5_arbitration.pdf"), bbox_inches="tight"); plt.close(fig)




def roll(x, w):
    x = np.asarray(x, float); ok = ~np.isnan(x)
    c = np.convolve(np.where(ok, x, 0), np.ones(w), "same"); n = np.convolve(ok.astype(float), np.ones(w), "same")
    return c / np.maximum(n, 1)


def fig6():
    # event-based simulator, seed 11 (cie_supplement.py, Part D); results/exp3_keep.pkl holds the reference-simulator run
    import glob
    K = {}
    for f in glob.glob("results/supp/D_keep_*.pkl"):
        o = pickle.load(open(f, "rb")); K[o["name"]] = o["keep"]
    L = pickle.load(open("data/line_base.pkl", "rb")); Y = L["Yplant"]
    _, P = pickle.load(open("data/ro_podgp200.pkl", "rb"))
    V = ["Static twin", "Global KF", "Contextual KF", "Full backfeeding (ours)"]
    lab = ["static twin", "global offset KF", "contextual KF", "with unguarded RO refresh"]
    n0 = 300; idx = np.arange(len(Y))
    fig, axs = plt.subplots(2, 3, figsize=(7.3, 4.0), gridspec_kw=dict(wspace=0.52, hspace=0.62))
    ax = axs.ravel()
    for vi, v in enumerate(V):
        k = K[v]
        e = np.abs(Y - k["mu_ro"]); e[:n0] = np.nan
        ax[0].plot(idx[n0:], 1e3 * roll(e[:, 0], 600)[n0:], color=C[vi], lw=1.1, label=lab[vi])
        ax[1].plot(idx[n0:], roll(e[:, 2], 600)[n0:], color=C[vi], lw=1.1)
        err = k["err"].copy(); err[~k["meas"]] = np.nan; err[:n0] = np.nan
        ax[2].plot(idx[n0:], 100 * roll(err, 1500)[n0:], color=C[vi], lw=1.1)
        hold = (k["dec"] == "H").astype(float); hold[:n0] = np.nan
        ax[3].plot(idx[n0:], 100 * roll(hold, 600)[n0:], color=C[vi], lw=1.1)
    true_b = L["Yhf"] - P[0]
    for j, (qi, sc, unit) in enumerate([(0, 1e3, r"$\mu$m"), (2, 1.0, "g mm")]):
        a_ = ax[4 + j]
        a_.plot(idx, sc * roll(true_b[:, qi], 600), color="#333333", lw=1.0, label=r"true $f_H-f_R$ (rolling)")
        a_.plot(idx[n0:], sc * K["Decomposed contextual KF"]["eps_hat"][n0:, qi], color=C[4], lw=1.1, label=r"$\hat{\bar\epsilon}$, decomposed KF")
        a_.plot(idx[n0:], sc * roll(K["Full backfeeding (ours)"]["ro_mu"][:, qi] - P[0][:, qi] + K["Full backfeeding (ours)"]["eps_hat"][:, qi], 600)[n0:],
                color=C[3], lw=1.0, ls="--", label=r"unguarded refresh $\Delta\hat f+\hat{\bar\epsilon}$")
        a_.set_ylabel(r"HF$-$RO bias, %s (%s)" % ([r"$h_{\min}$", "", r"$U$"][qi], unit))
    for a_ in ax:
        for tc in range(2400, 12000, 2400): a_.axvline(tc, color="#9a9a9a", lw=0.6, ls=":", zorder=0)
        a_.set_xlabel("part index"); a_.set_xticks([0, 4000, 8000, 12000]); a_.set_xticklabels(["0", "4k", "8k", "12k"])
    ax[0].set_ylabel(r"$|h_{\min}-\mu_R|$ ($\mu$m)"); ax[1].set_ylabel(r"$|U-\mu_R|$ (g mm)")
    ax[2].axhline(2.5, color="#333333", lw=0.8, ls="--"); ax[2].set_ylabel("miscoverage (%)")
    ax[3].set_ylabel("hold rate (%)")
    top = label_panels(fig, ax)
    h1, l1 = ax[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, top + 0.01))
    h2, l2 = ax[4].get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, below(fig, ax[3:])))
    fig.savefig(os.path.join(OUT, "fig6_backfeeding.pdf"), bbox_inches="tight"); plt.close(fig)


def fig7():
    E = json.load(open("results/exp4_linkage.json"))
    meths = ["Exact key join", "Rule canonicalisation", "Canonical + edit distance", "Fellegi-Sunter (EM)", "Ours (FS + genealogy constraints)"]
    labs = ["exact key join", "rule canonicalisation", "canonical + edit distance", "Fellegi-Sunter (EM)", "ours (FS + genealogy)"]
    ps = [5, 10, 20, 30]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1), gridspec_kw=dict(wspace=0.42))
    for mi, m in enumerate(meths):
        for k, (j, nm) in enumerate([(0, "precision (%)"), (1, "recall (%)"), (2, "F1 (%)")]):
            mu = [E[str(p / 100)][m][j] for p in ps]; sd = [E[str(p / 100) + "_sd"][m][j] for p in ps]
            ax[k].errorbar(ps, mu, yerr=sd, color=C[mi], marker=MK[mi], ms=3.5, capsize=1.5, lw=1.2, elinewidth=0.7, label=labs[mi])
            ax[k].set_xlabel("key-corruption rate (%)"); ax[k].set_ylabel(nm); ax[k].set_xticks(ps)
    ax[1].set_ylim(65, 101); ax[2].set_ylim(65, 101)
    top = label_panels(fig, ax)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.4, bbox_to_anchor=(0.5, top + 0.01), columnspacing=1.0)
    fig.savefig(os.path.join(OUT, "fig7_linkage.pdf"), bbox_inches="tight"); plt.close(fig)


def fig8():
    E = json.load(open("results/exp5_tracing.json")); S = json.load(open("results/exp5_scal.json"))
    ex = E["example"]
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.15), gridspec_kw=dict(wspace=0.45, width_ratios=[1.05, 1.45, 0.95]))
    h = np.array(ex["h"])
    keys = sorted(ex["post"], key=lambda k: -max(ex["post"][k]))
    for i, k in enumerate(keys[:5]):
        lw = 1.8 if k == ex["true"] else 1.0
        ax[0].plot(h, ex["post"][k], color=C[i], lw=lw, label=k.replace("-", " ").replace("lub", "lubricant") + (" (true group)" if k == ex["true"] else ""))
    ax[0].plot(h, ex["raw_true"], color="#333333", ls=":", lw=1.1, label="true, raw-quality BF")
    ax[0].set_xlabel("parts after fault onset"); ax[0].set_ylabel("posterior probability")
    ax[0].legend(fontsize=5.8, loc="center right", handlelength=1.3)
    types = ["lot", "tool", "lathe", "lub"]; tl = ["lot", "tool", "lathe", "lubricant"]
    meths = list(E["ranks"].keys()); w = 0.135
    for mi, m in enumerate(meths):
        acc = [100 * np.mean(np.array(E["ranks"][m][t]) == 1) for t in types]
        ax[1].bar(np.arange(4) + (mi - (len(meths) - 1) / 2) * w, acc, width=w * 0.92, color=C[mi], label=m)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(tl); ax[1].set_ylabel("top-1 accuracy (%)"); ax[1].set_ylim(0, 152)
    ax[1].set_yticks([0, 25, 50, 75, 100]); ax[1].grid(axis="x", visible=False)
    ax[1].legend(fontsize=5.7, loc="upper center", ncol=2, handlelength=0.9, handletextpad=0.4, columnspacing=0.7, borderaxespad=0.1)
    N = [s["nodes"] for s in S]
    ax[2].loglog(N, [s["query_ms"] for s in S], color=C[0], marker="o", ms=3.5, label="prefix-sum query (ours)")
    ax[2].loglog(N, [s["naive_ms"] for s in S], color=C[1], marker="s", ms=3.5, label="recompute by join")
    ax[2].set_xlabel("graph size (nodes)"); ax[2].set_ylabel("query latency (ms)")
    ax[2].legend(fontsize=6.3, loc="center left", bbox_to_anchor=(0.0, 0.47))
    label_panels(fig, ax)
    fig.savefig(os.path.join(OUT, "fig8_tracing.pdf"), bbox_inches="tight"); plt.close(fig)


def fig12():
    """Hindsight bound on the value of escalation (SUPPLEMENT_PROTOCOL_3, Part K) and realised VoI-R+."""
    Sm = json.load(open("results/cie_supplement2_summary.json"))
    K = Sm["K"]; I = Sm["I"]; F = Sm["F"]
    fa, hf = [15, 50, 150], [0.1, 0.3, 0.9]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.35), gridspec_kw=dict(wspace=0.45, width_ratios=[0.95, 0.95, 1.5]))
    vmax = max(c["pct_cap"] for c in K)
    for j, state in enumerate(("cold", "mature")):
        M = np.array([[next(c["pct_cap"] for c in K if c["state"] == state and c["c_fa"] == a and c["c_hf"] == h)
                       for h in hf] for a in fa])
        im = ax[j].imshow(M, cmap="Blues", vmin=0, vmax=vmax * 1.15, origin="lower", aspect="auto")
        for r in range(3):
            for q in range(3):
                ax[j].text(q, r, "%.1f%%" % M[r, q], ha="center", va="center", fontsize=6.8,
                           color="white" if M[r, q] > 0.6 * vmax else "#222222")
        ax[j].set_xticks(range(3)); ax[j].set_xticklabels([str(h) for h in hf])
        ax[j].set_yticks(range(3)); ax[j].set_yticklabels([str(a) for a in fa])
        ax[j].set_xlabel(r"HF call cost $c_{HF}$"); ax[j].set_ylabel(r"false-accept cost $c_{FA}$")
        ax[j].set_title("immature surrogate" if state == "cold" else "mature surrogate", fontsize=7.5)
        ax[j].grid(False)
        for sp in ax[j].spines.values():
            sp.set_visible(False)
        ax[j].add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ec="#D55E00", lw=1.2))
    fig.canvas.draw()
    p1 = ax[1].get_position(); p2 = ax[2].get_position()
    ax[2].set_position([p2.x0 + 0.045, p2.y0, p2.width - 0.045, p2.height])
    cax = fig.add_axes([p1.x1 + 0.012, p1.y0, 0.010, p1.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("oracle saving, 5% cap (%)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    # (c) default costs: oracle vs realised
    d = {c["state"]: c for c in K if c["c_fa"] == 50 and c["c_hf"] == 0.3}
    real = {"cold": 100 * -I["paired"]["cold_plus - cold_ro_gate"]["delta"] / I["arms"]["cold_ro_gate"]["cost"],
            "mature": 100 * -F["paired"]["mature_plus - mature_ro_norefresh"]["delta"] / F["arms"]["mature_ro_norefresh"]["cost"]}
    ci = {"cold": I["paired"]["cold_plus - cold_ro_gate"]["ci"], "mature": F["paired"]["mature_plus - mature_ro_norefresh"]["ci"]}
    base = {"cold": I["arms"]["cold_ro_gate"]["cost"], "mature": F["arms"]["mature_ro_norefresh"]["cost"]}
    labs = ["oracle\nunlim.", "oracle\n5% cap", "oracle\nmatched", "VoI-R+\nrealised"]
    x = np.arange(4); w = 0.36
    for j, state in enumerate(("cold", "mature")):
        vals = [d[state]["pct_unlim"], d[state]["pct_cap"], d[state]["pct_matched"], real[state]]
        b = ax[2].bar(x + (j - 0.5) * w, vals, w * 0.92, color=[C[0], C[6]][j],
                      label="immature" if state == "cold" else "mature", zorder=2)
        lo, hi = [-100 * v / base[state] for v in ci[state]][::-1]
        ax[2].errorbar(x[3] + (j - 0.5) * w, real[state], yerr=[[real[state] - lo], [hi - real[state]]],
                       fmt="none", ecolor="black", elinewidth=0.7, capsize=1.5, zorder=3)
    ax[2].set_xticks(x); ax[2].set_xticklabels(labs, fontsize=5.9)
    ax[2].set_ylabel("saving vs RO-only (%)"); ax[2].axhline(0, color="#888888", lw=0.6)
    ax[2].grid(axis="x", visible=False)
    ax[2].legend(frameon=False, fontsize=6.5, loc="upper right")
    label_panels(fig, list(ax))
    fig.savefig(os.path.join(OUT, "fig12_oracle.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        globals()[f]()
