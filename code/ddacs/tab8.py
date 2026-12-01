import json,numpy as np
S=json.load(open('exp8_summary.json'))
rows=[("Static RO gate (split conformal)","Static RO gate"),("RO gate + ACI","RO + ACI"),("RO gate + ACI + residual filter (global)","RO + ACI + residual filter"),
("\\quad + context, indicator regressors","RO + ACI + contextual filter (no physics)"),("\\quad + context, physics-informed regressors","RO + ACI + physics-informed filter"),
("Random escalation","Random escalation"),("VoI, hold-only value","Hold-only VoI"),("\\textbf{Full framework (VoI-R)}","Full framework (VoI-R)"),
("VoI, hold-only value, $b=0.5$","Hold-only VoI b=0.5"),("VoI-R, $b=0.5$","VoI-R b=0.5"),("Escalate all ambiguous (no budget)","Escalate all ambiguous")]
L=[]
for lab,k in rows:
    m=S['means'][k]; c=S['cost_esc'][k]['cost']
    yld='--' if m[2]==0 else '%d'%m[3]
    L.append(f"{lab} & {m[0]:.1f} & {m[1]:.1f} & {m[4]} & {m[5]} & {m[2]:.1f} & {yld} & {m[6]:.2f} / {m[7]:.2f} & {np.mean(c):.3f} $\\pm$ {np.std(c):.3f} \\\\")
    if k in ("RO + ACI + physics-informed filter","Full framework (VoI-R)"): L.append("\\midrule")
T=r"""\begin{table}[!htbp]
\centering
\caption{Deep drawing with a third-party finite-element twin (DDACS runs on the parameter grid of the companion press experiments). Means over ten production streams of 1500 parts (150 commissioning, 1350 released online). FA, FR: totals over the ten streams (13\,500 released parts); HF calls: share of parts evaluated with the FE model; miscoverage: mean / maximum of the realised per-channel miscoverage (target 5\%); $J$: expected cost per part (mean $\pm$ s.d.\ over streams). Budget $b=0.2$ unless stated. The arbitration rows use the physics-informed filter.}\label{tab:exp8}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{@{}lcccccccc@{}}
\toprule
Policy & Accept (\%) & Hold (\%) & FA & FR & HF calls (\%) & Decisive yield (\%) & Miscov.\ (\%) & $J$ \\
\midrule
"""+"\n".join(L)+r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open('/home/claude/paper/tab_exp8.tex','w').write(T); print(T)
