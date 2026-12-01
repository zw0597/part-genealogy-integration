"""Paper B tables for protocol 23: integration layer (tab_store), investigation triggers (tab_trig), leave-one-line-out (tab_loo)."""
import json, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get("TAB_OUT", HERE.parents[2] / "paperB"))
C = json.loads((HERE / "results/supp23/C23_store_psi12.json").read_text()); S = json.loads((HERE / "results/supp23_summary.json").read_text())
lat = lambda v, q: r"%.3f (%.3f)" % (v["latency"][q]["median_ms"], v["latency"][q]["p95_ms"]) if v["latency"][q]["median_ms"] < 1 else r"%.1f (%.1f)" % (v["latency"][q]["median_ms"], v["latency"][q]["p95_ms"])
KS = ("spinning", "tablets", "cmp", "spinning_x10")
def row(label, f): return label + " & " + " & ".join(f(C[k], k) for k in KS) + r" \\"
rows = [row("Records", lambda v, k: {"spinning": "12\\,000 parts", "tablets": "1005 batches", "cmp": "2433 wafers", "spinning_x10": "120\\,000 parts"}[k]),
        row("Mapped source fields", lambda v, k: str(v.get("mapped_fields")) if v.get("mapped_fields") is not None else "--"),
        row("Entities / edges", lambda v, k: "%d / %d" % (v["entities"], v["edges"])),
        row("Ingest time (s)", lambda v, k: "%.2f" % v["ingest_s"]),
        row("Q1 context (ms)", lambda v, k: lat(v, "Q1_context")), row("Q2 containment (ms)", lambda v, k: lat(v, "Q2_containment")),
        row("Q3 backward trace (ms)", lambda v, k: lat(v, "Q3_backward")), row("Q4 evidence set (ms)", lambda v, k: lat(v, "Q4_evidence")),
        row("AAS submodels / schema errors", lambda v, k: ("%d / %d" % (v["aas"]["n_submodels"], v["aas"]["n_errors"])) if v.get("aas") else "--")]
e = C["e2e"]; er = []
for cond, nm in (("orig_p0.3", r"30\% key corruption"), ("RX", r"rework, conflicts, interleaving")):
    ks = [k for k in e if k.startswith(cond)]
    for m, mn in (("fs", "Fellegi--Sunter links"), ("ret", r"decoder links ($\psi_r=\psi$)")):
        er.append(r"%s & %s & %.2f & %.2f & %.0f & %.0f & %.1f \\" % (nm if m == "fs" else "", mn, np.mean([e[k][m]["precision"] for k in ks]), np.mean([e[k][m]["recall"] for k in ks]),
                  np.mean([e[k][m]["missed_parts"] for k in ks]), np.mean([e[k][m]["wrong_parts"] for k in ks]), np.mean([e[k][m]["min_recall"] for k in ks])))
link_s = np.mean([e[k]["link_s"] for k in e])
(OUT / "tab_store.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Implemented integration layer (temporal property graph in SQLite). (a) Ingest through declarative mappings from three native record schemas: mapped source fields, entities and time-stamped edges, ingest time, query latency in ms, median (95th percentile) over 1000 random queries (300 for Q4): Q1 context of a record, Q2 forward containment of an entity within a time window, Q3 backward trace of a record, Q4 evidence set of a tracing query; lots and consumable instances exported as AAS submodels and validated against the official AAS JSON schema (submodels / schema errors). (b) End-to-end containment on the released spinning line (three seeds): part-level precision and recall of the forward-containment sets of all lots, mean number of affected parts missed and of unaffected parts included per run, and the lowest per-lot recall; identity resolution of the full history took %.1f\,s per run.}\label{tab:store}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lllll@{}}
\toprule
\multicolumn{5}{@{}l}{\emph{(a) Ingest, queries and AAS export}} \\
 & Spinning line & Tablet record & CMP record & Spinning line, $10\times$ \\
 & (MES, SAP, PLM) & (LIMS, ERP) & (MES, counters) & \\
\midrule
%s
\bottomrule
\end{tabular}}

\medskip
\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrrrr@{}}
\toprule
\multicolumn{7}{@{}l}{\emph{(b) End-to-end containment}} \\
Records & Genealogy & Precision & Recall & Missed & Wrong & Min.\ recall \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (link_s, "\n".join(rows), "\n".join(er)))
T = S["T23"]; tr = []
for m, nm in (("Ours", "Signature factor"), ("Twin-residual BF (isotropic)", "Twin BF, isotropic"), ("Raw-quality BF", "Raw-quality BF")):
    o = T[m]; cells = []
    for mag in ("m1", "m1.5"):
        d = o[mag]; n_trig = round(d["triggered"] * d["n"] / 100); n_att = round(d["attributed"] * n_trig / 100)
        cells.append(r"%.0f & %.1f & %s" % (d["attributed"], d["top1"], ("%.0f (%d)" % (d["top1_attr"], n_att)) if d["top1_attr"] is not None else "--"))
    tr.append(r"%s & %.1f [%.1f, %.1f] & %s & %s \\" % (nm, o["false_attribution"], *o["false_attr_wilson"], cells[0], cells[1]))
d1, d15 = T["Ours"]["m1"], T["Ours"]["m1.5"]
(OUT / "tab_trig.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Investigations opened by runs of nonconforming gauged parts, with an abstain option (released line; an investigation opens when at least %d of the parts gauged within 200 parts are nonconforming; abstain threshold: 90th percentile of the largest score over %d null investigations of 30 fault-free calibration streams). False attribution: share of %d null investigations (40 fault-free test streams and investigations before the onset in fault streams) in which a cause was attributed, with Wilson interval. Faults of the reference size ($\times$1) and of 1.5 times that size, 100 each, opened an investigation after the onset in %.0f\%% and %.0f\%% of the streams (median delay %.0f and %.0f parts). For these investigations: share attributed, top-1 accuracy over all of them, and top-1 accuracy among the attributed ones (number attributed). 90\%% candidate sets of the signature factor contained the injected entity in %.0f\%% and %.0f\%% of them.}\label{tab:trig}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrlrrl@{}}
\toprule
 & & \multicolumn{3}{c}{Faults $\times$1} & \multicolumn{3}{c}{Faults $\times$1.5} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Method & False attribution (\%%) & Attributed & Top-1 & Top-1 if attributed & Attributed & Top-1 & Top-1 if attributed \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table}
""" % (S["cstar"], T["n_null_cal"], T["n_null_test"] + T["n_null_pre_onset"], d1["triggered"], d15["triggered"], d1["median_delay"], d15["median_delay"],
       d1["set0.1"]["coverage"], d15["set0.1"]["coverage"], "\n".join(tr)))
L = S["L23"]; lr = []
for k, nm in (("base", "released line"), ("s71", "new line 1"), ("s72", "new line 2"), ("s73", "new line 3"), ("s74", "new line 4"), ("s75", "new line 5"), ("s76", "new line 6")):
    v = L[k]; lr.append(r"%s & %d & %.1f & %.1f & %.1f & %.1f \\" % (nm, v["n_test"], v["a0.1"]["coverage"], v["a0.1"]["mean_size"], v["a0.05"]["coverage"], v["a0.05"]["mean_size"]))
P = S["L23_pooled"]; bt = S["L23_by_type_a0.1"]
lr.append(r"\midrule" + "\n" + r"pooled & %d & %.1f [%.1f, %.1f] & & %.1f [%.1f, %.1f] & \\" % (P["a0.1"]["n"], P["a0.1"]["coverage"], *P["a0.1"]["wilson"], P["a0.05"]["coverage"], *P["a0.05"]["wilson"]))
(OUT / "tab_loo.tex").write_text(r"""\begin{table}[!htbp]
\centering
\caption{Leave-one-line-out calibration of the candidate sets of the signature factor: temperature and threshold fitted on the complaint-triggered faults of the other six lines, coverage (\%%) and mean size on the held-out line. Pooled coverage of the 90\%% set by fault type: lot %.0f\%%, tool %.0f\%%, runout %.0f\%%, lubricant %.0f\%%.}\label{tab:loo}
\footnotesize
\begin{tabular}{@{}lrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{90\%% set} & \multicolumn{2}{c}{95\%% set} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Held-out line & Faults & Coverage & Size & Coverage & Size \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (bt["lot"], bt["tool"], bt["lathe"], bt["lub"], "\n".join(lr)))
print("ok")
