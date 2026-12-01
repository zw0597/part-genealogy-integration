"""Additional data figures of the genealogy/tracing paper (paper B). Run from code/:
    FIG_OUT=../../../paperB/figs python figures_paperB.py
fig9_linkstress: identity resolution under stress (protocols 7, 9)
fig10_alarm:     tracing triggered by an alarm (protocol 9)
fig11_robust:    tracing robustness with a known onset (protocols 2, 4, 7)
fig12_contrib:   what the HF model, the genealogy and the onset contribute (protocols 9, 10)"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures import STYLE, C, label_panels
from tables_supp9 import wilson

plt.rcParams.update(STYLE)
OUT = os.environ.get("FIG_OUT", "../../../paperB/figs")
TY = ("lot", "tool", "lathe", "lub"); TYL = ("lot", "tool", "runout", "lubricant")
GREY = "#9a9a9a"


def jl(p):
    return json.load(open(p))


# ----------------------------------------------------------------------------- fig 9
def fig9():
    L7 = jl("results/supp7/L7_linkage.json"); K9 = jl("results/supp9/K9_linkage.json"); K9b = jl("results/supp9/K9b_linkage.json")
    M = [("Exact key join", "exact join", GREY), ("Rule canonicalisation", "canonicalisation", C[5]),
         ("Canonical + edit distance", "+ edit distance", C[4]), ("Fellegi-Sunter (EM)", "Fellegi–Sunter", C[1]),
         ("Ours (FS + genealogy constraints)", "decoder (ours)", C[0])]
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.3), gridspec_kw=dict(wspace=0.42, width_ratios=[1.0, 1.0, 1.25]))
    # (a) unseen corruptions
    w = 0.16
    for j, (m, lab, col) in enumerate(M):
        v = [L7[c][m][2] for c in ("unseen_p0.1", "unseen_p0.3")]
        e = [L7[c + "_sd"][m][2] for c in ("unseen_p0.1", "unseen_p0.3")]
        ax[0].bar(np.arange(2) + (j - 2) * w, v, w * 0.9, color=col, yerr=e, error_kw=dict(lw=0.6, capsize=1.2), label=lab)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels([r"$p_{\mathrm{c}}$ = 10%", r"$p_{\mathrm{c}}$ = 30%"]); ax[0].set_ylim(75, 101)
    ax[0].set_ylabel("F1 (%)"); ax[0].set_title("unseen corruption types"); ax[0].grid(axis="x", visible=False)
    # (b) interleaving
    qs = ("interleave_q0.02", "interleave_q0.05", "interleave_q0.1")
    x = [100 * L7[q]["_interleaved_share"] for q in qs]
    for m, lab, col in M[1:]:
        ax[1].errorbar(x, [L7[q][m][2] for q in qs], yerr=[L7[q + "_sd"][m][2] for q in qs], color=col, marker="o", ms=3,
                       lw=1.2, capsize=1.5, elinewidth=0.6, label=lab)
    ax[1].set_xlabel("interleaved parts (%)"); ax[1].set_ylabel("F1 (%)"); ax[1].set_title("coils interleaved at lot changes")
    ax[1].set_ylim(90, 100.5)
    # (c) realistic goods-issue records
    conds = (("realistic_orig_p0.1", "10%"), ("realistic_orig_p0.3", "30%"), ("realistic_unseen_p0.3", "30%,\nunseen"))
    R = [("Fellegi-Sunter (EM)", K9, "Fellegi–Sunter", C[1]), ("Ours (FS + genealogy constraints)", K9, "decoder, issue-time order", "#9ecae1"),
         ("Ours, order estimated from records", K9b, "decoder, estimated order$^{*}$", C[0]),
         ("Decoder, order and window only (ablation)", K9, "order + window only", GREY)]
    w = 0.2
    for j, (m, src, lab, col) in enumerate(R):
        ax[2].bar(np.arange(3) + (j - 1.5) * w, [src[c][m][2] for c, _ in conds], w * 0.9, color=col, label=lab)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([l for _, l in conds]); ax[2].set_ylim(0, 132); ax[2].set_yticks(range(0, 101, 25))
    ax[2].set_ylabel("F1 (%)"); ax[2].set_title("realistic goods-issue records"); ax[2].grid(axis="x", visible=False)
    ax[2].legend(fontsize=5.6, loc="upper center", ncol=2, handlelength=0.9, columnspacing=0.6, borderaxespad=0.1)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.36, -0.04), fontsize=6.3, handlelength=1.0)
    label_panels(fig, ax)
    fig.savefig(os.path.join(OUT, "fig9_linkstress.pdf"), bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- fig 10
def scen(lines):
    S = []
    for p in sorted(glob.glob("results/supp9/T9_*.json")):
        r = jl(p)
        if r["line"] in lines:
            S += r["scen"]
    return S


def fig10():
    G = (("released line", ("base",), C[0]), ("three new lines", ("s71", "s72", "s73"), C[1]))
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.25), gridspec_kw=dict(wspace=0.5, width_ratios=[1.0, 0.95, 1.35, 0.95]))
    for g, (lab, lines, col) in enumerate(G):
        S = scen(lines)
        det = [100 * np.mean([s["detected"] for s in S if s["type"] == t]) for t in TY]
        ax[0].bar(np.arange(4) + (g - 0.5) * 0.36, det, 0.33, color=col, label=lab)
        d = np.sort([s["delay"] for s in S if s["detected"]]); n = len(S)
        ax[1].step(np.r_[0, d], 100 * np.arange(len(d) + 1) / n, where="post", color=col, lw=1.3, label=lab)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(TYL, rotation=25); ax[0].set_ylabel("faults detected (%)"); ax[0].set_ylim(0, 75)
    ax[0].grid(axis="x", visible=False); ax[0].legend(fontsize=6, loc="upper right")
    ax[1].set_xlabel("delay after onset (parts)"); ax[1].set_ylabel("detected by then (%)"); ax[1].set_xlim(0, 6000); ax[1].set_ylim(0, 40)
    # (c) top-1 among detected faults with Wilson intervals
    M = [("Raw-quality BF", "raw", GREY), ("Black-box residual BF (GBM)", "black-box", C[4]),
         ("Twin-residual BF (isotropic)", "isotropic", C[5]), ("Twin-residual BF (isotropic, contrast)", "iso. + contrast", C[3]),
         ("Ours", "signature", C[0])]
    for g, (lab, lines, col) in enumerate(G):
        D = [s for s in scen(lines) if s["detected"]]
        for j, (m, _, _) in enumerate(M):
            k = sum(s["Hq300"]["ranks"][m] == 1 for s in D); lo, hi = wilson(k, len(D)); v = 100 * k / len(D)
            ax[2].bar(j + (g - 0.5) * 0.36, v, 0.33, color=col, yerr=[[v - lo], [hi - v]], error_kw=dict(lw=0.6, capsize=1.3),
                      label=lab if j == 0 else None)
    ax[2].set_xticks(range(len(M))); ax[2].set_xticklabels([l for _, l, _ in M], fontsize=6.2, rotation=30, ha="right"); ax[2].set_ylim(0, 100)
    ax[2].set_ylabel("top-1 among detected (%)"); ax[2].grid(axis="x", visible=False)
    # (d) reliability of the signature-factor posterior
    bins = [0.0, 0.5, 0.9, 0.99, 1.0001]; xb = [0.25, 0.7, 0.945, 0.995]
    for g, (lab, lines, col) in enumerate(G):
        D = [s for s in scen(lines) if s["detected"]]
        p = np.array([s["Hq300"]["p_top"]["Ours"] for s in D]); ok = np.array([s["Hq300"]["top_true"]["Ours"] for s in D])
        fx, fy, nn = [], [], []
        for a, b, xc in zip(bins[:-1], bins[1:], xb):
            sel = (p >= a) & (p < b)
            if sel.sum() >= 3:
                fx.append(xc); fy.append(ok[sel].mean()); nn.append(sel.sum())
        ax[3].plot(fx, fy, color=col, marker="o", ms=3.2, lw=1.1)
        for x_, y_, n_ in zip(fx, fy, nn):
            ax[3].annotate("n=%d" % n_, (x_, y_), xytext=((-4, 7) if x_ != 0.7 else (-5, -11)) if g == 0 else ((4, -10) if x_ != 0.7 else (5, -3)), textcoords="offset points", fontsize=5.3, color=col)
    ax[3].plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls="--")
    ax[3].set_xlabel("posterior of top candidate"); ax[3].set_ylabel("fraction correct"); ax[3].set_xlim(0, 1.02); ax[3].set_ylim(0, 1.02)
    label_panels(fig, ax)
    fig.savefig(os.path.join(OUT, "fig10_alarm.pdf"), bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- fig 11
def ranks_of(pattern, m):
    return {t: np.asarray(jl(pattern % t)["ranks"][m]) for t in TY}


def fig11():
    conds = (("original", "results/supp7/T7_strongpert_seed5_%s.json"), ("misspec.\nplant", "results/supp4/T_%s.json"),
             ("new\nscenarios", "results/supp7/T7_hf_seed7_%s.json"), ("random\ndirection", "results/supp7/T7_randomdir_seed7_%s.json"))
    M = [("Raw-quality BF", "raw quality", GREY, "v"), ("Black-box residual BF (GBM)", "black-box residuals", C[4], "s"),
         ("Twin-residual BF (isotropic)", "twin, isotropic", C[5], "D"), ("Ours", "signature factor", C[0], "o")]
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.3), gridspec_kw=dict(wspace=0.42, width_ratios=[1.5, 0.95, 1.05]))
    for j, (m, lab, col, mk) in enumerate(M):
        for i, (cl, pat) in enumerate(conds):
            r = np.concatenate(list(ranks_of(pat, m).values())); k = int(np.sum(r == 1)); lo, hi = wilson(k, len(r)); v = 100 * k / len(r)
            ax[0].errorbar(i + (j - 1.5) * 0.17, v, yerr=[[v - lo], [hi - v]], color=col, marker=mk, ms=3.6, lw=0, elinewidth=0.8,
                           capsize=1.4, label=lab if i == 0 else None)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([c for c, _ in conds], fontsize=6.3); ax[0].set_ylim(0, 100)
    ax[0].set_ylabel("top-1 accuracy (%)"); ax[0].grid(axis="x", visible=False)
    ax[0].legend(fontsize=5.9, loc="upper right", ncol=2, handlelength=0.8, columnspacing=0.6)
    # (b) misspecified signatures
    h = "results/supp2/H_%s.json"; s7 = "results/supp7/T7_strongpert_seed5_%s.json"
    vals = [("exact", ranks_of(s7, "Ours")), ("$\\leq$30°", ranks_of(h, "Ours, misspecified signatures")),
            ("$\\leq$60°", ranks_of(s7, "Ours, misspecified signatures"))]
    iso = 100 * np.mean(np.concatenate(list(ranks_of(s7, "Twin-residual BF (isotropic)").values())) == 1)
    for i, (lab, R) in enumerate(vals):
        r = np.concatenate(list(R.values())); v1 = 100 * np.mean(r == 1); v3 = 100 * np.mean(r <= 3)
        ax[1].bar(i, v3, 0.6, color=C[0], alpha=0.3, lw=0); ax[1].bar(i, v1, 0.6, color=C[0])
    ax[1].axhline(iso, color=C[5], lw=1.0, ls="--"); ax[1].text(2.35, iso + 2, "isotropic", color=C[5], fontsize=5.8, ha="right")
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels([l for l, _ in vals]); ax[1].set_xlabel("signature rotation")
    ax[1].set_ylabel("top-1 / top-3 (%)"); ax[1].set_ylim(0, 100); ax[1].grid(axis="x", visible=False)
    # (c) HF-generated vs random-direction faults by fault type
    for g, (pat, ls, nm) in enumerate((("results/supp7/T7_hf_seed7_%s.json", "-", "HF-generated"), ("results/supp7/T7_randomdir_seed7_%s.json", ":", "random direction"))):
        for m, col in (("Twin-residual BF (isotropic)", C[5]), ("Ours", C[0])):
            R = ranks_of(pat, m)
            ax[2].plot(range(4), [100 * np.mean(R[t] == 1) for t in TY], color=col, ls=ls, marker="o", ms=3, lw=1.1)
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels(TYL, rotation=25); ax[2].set_ylabel("top-1 accuracy (%)"); ax[2].set_ylim(0, 132); ax[2].set_yticks(range(0, 101, 20))
    from matplotlib.lines import Line2D
    ax[2].legend([Line2D([], [], color=C[0]), Line2D([], [], color=C[5]), Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls=":")],
                 ["signature", "isotropic", "HF faults", "random dir."], fontsize=5.6, loc="upper center", ncol=2, handlelength=1.4, columnspacing=0.6, borderaxespad=0.1)
    label_panels(fig, ax)
    fig.savefig(os.path.join(OUT, "fig11_robust.pdf"), bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- fig 12
def fig12():
    T7 = {t: jl("results/supp7/T7_hf_seed7_%s.json" % t)["ranks"] for t in TY}
    DD = {t: jl("results/supp10/DD_%s.json" % t)["ranks"] for t in TY}
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.3), gridspec_kw=dict(wspace=0.42, width_ratios=[1.35, 1.0, 1.0]))
    S = [("black-box residuals", lambda t: np.asarray(T7[t]["Black-box residual BF (GBM)"]), C[4]),
         ("data-driven twin, signature", lambda t: np.array([x["Signature factor"] for x in DD[t]]), "#9ecae1"),
         ("HF twin, isotropic", lambda t: np.asarray(T7[t]["Twin-residual BF (isotropic)"]), C[5]),
         ("HF twin, signature", lambda t: np.asarray(T7[t]["Ours"]), C[0])]
    w = 0.2
    for j, (lab, f, col) in enumerate(S):
        ax[0].bar(np.arange(5) + (j - 1.5) * w, [100 * np.mean(f(t) == 1) for t in TY] + [100 * np.mean(np.concatenate([f(t) for t in TY]) == 1)],
                  w * 0.9, color=col, label=lab)
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels(list(TYL) + ["all"], rotation=25); ax[0].set_ylim(0, 128); ax[0].set_yticks(range(0, 101, 25))
    ax[0].set_ylabel("top-1 accuracy (%)"); ax[0].grid(axis="x", visible=False)
    ax[0].legend(fontsize=5.7, loc="upper center", ncol=2, handlelength=0.9, columnspacing=0.6, borderaxespad=0.1)
    # (b) end-to-end: lot-fault top-1 vs link accuracy
    pts = [("true links = decoder", 1.0, T7["lot"]["Twin-residual BF (isotropic)"], T7["lot"]["Ours"])]
    for f, lab in (("LINK_dec_orig", None), ("LINK_dec_unseen", None), ("LINK_fs_orig", "F–S, original"), ("LINK_fs_unseen", "F–S, unseen")):
        d = jl("results/supp10/%s.json" % f)
        pts.append((lab, d["link_accuracy"], [s["ranks"]["Twin-residual BF (isotropic)"] for s in d["scen"]], [s["ranks"]["Signature factor"] for s in d["scen"]]))
    for lab, acc, ri, rs in pts:
        ax[1].scatter(100 * acc, 100 * np.mean(np.asarray(ri) == 1), color=C[5], marker="D", s=14, zorder=3)
        ax[1].scatter(100 * acc, 100 * np.mean(np.asarray(rs) == 1), color=C[0], marker="o", s=14, zorder=3)
        if lab:
            yi, ys = 100 * np.mean(np.asarray(ri) == 1), 100 * np.mean(np.asarray(rs) == 1)
            pos = {"true links = decoder": ((100 * acc, max(yi, ys)), (-2, 7), "right"), "F\u2013S, original": ((100 * acc, max(yi, ys)), (-6, 3), "right"),
                   "F\u2013S, unseen": ((100 * acc, ys), (5, 4), "left")}[lab]
            ax[1].annotate(lab, pos[0], xytext=pos[1], textcoords="offset points", fontsize=5.6, ha=pos[2])
    ax[1].set_xlabel("lot links correct (%)"); ax[1].set_ylabel("lot faults ranked first (%)"); ax[1].set_xlim(83, 101.5); ax[1].set_ylim(0, 100)
    from matplotlib.lines import Line2D
    ax[1].legend([Line2D([], [], color=C[0], marker="o", lw=0), Line2D([], [], color=C[5], marker="D", lw=0)], ["signature", "isotropic"],
                 fontsize=5.8, loc="lower right", markerscale=0.8)
    # (c) deep drawing: onset known (fixed entity) vs onset-free (random entity)
    E8 = jl("ddacs/exp8_summary.json")["trace"]; D9 = jl("results/supp9/D9_ddacs.json")["summary"]
    ms = (("raw", "raw quality", GREY), ("iso", "twin, isotropic", C[5]), ("ours", "signature", C[0]))
    for j, (m, lab, col) in enumerate(ms):
        known = 50 * (E8[m]["lub"][0] + E8[m]["coil"][0]); free = 100 * D9[m]["all"]["top1"]
        ax[2].bar(np.array([0, 1]) + (j - 1) * 0.26, [known, free], 0.24, color=col, label=lab)
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["onset known,\nfixed entity", "onset-free,\nrandom entity"], fontsize=6.3)
    ax[2].set_ylabel("top-1, deep drawing (%)"); ax[2].set_ylim(0, 100); ax[2].grid(axis="x", visible=False)
    ax[2].legend(fontsize=5.8, loc="upper right")
    label_panels(fig, ax)
    fig.savefig(os.path.join(OUT, "fig12_contrib.pdf"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig9, fig10, fig11, fig12):
        f(); print(f.__name__, "ok")
