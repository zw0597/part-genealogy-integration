"""Protocol 24 (paper B): sequence-aware smoothing baselines of Fellegi-Sunter links (per stream, time order)."""
from collections import Counter
import numpy as np


def _streams(mes):
    mach = np.array([r["machine"] for r in mes]); t = np.array([r["t"] for r in mes]); out = []
    for m in np.unique(mach):
        idx = np.where(mach == m)[0]; out.append(idx[np.argsort(t[idx], kind="stable")])
    return out


def ffill(mes, fsk):
    out = fsk.copy()
    for idx in _streams(mes):
        lab = fsk[idx].copy(); last = -1
        for j in range(len(lab)):
            if lab[j] >= 0: last = lab[j]
            elif last >= 0: lab[j] = last
        nxt = -1
        for j in range(len(lab) - 1, -1, -1):
            if lab[j] >= 0: nxt = lab[j]
            elif nxt >= 0: lab[j] = nxt
        out[idx] = lab
    return out


def vote(mes, lab_in, h):
    out = lab_in.copy()
    for idx in _streams(mes):
        lab = lab_in[idx]; res = lab.copy(); n = len(lab)
        for j in range(n):
            w = [x for x in lab[max(0, j - h): j + h + 1] if x >= 0]
            if not w:
                continue
            c = Counter(w).most_common(); top = [k for k, v in c if v == c[0][1]]
            if len(top) == 1: res[j] = top[0]
            elif lab[j] in top: res[j] = lab[j]
            else:
                for d in range(1, h + 1):
                    cand = [lab[k] for k in (j - d, j + d) if 0 <= k < n and lab[k] in top]
                    if cand: res[j] = cand[0]; break
        out[idx] = res
    return out


def baselines(mes, fsk, hs=(2, 5, 10)):
    ff = ffill(mes, fsk); r = {"ffill": ff}
    for h in hs:
        r["vote%d" % h] = vote(mes, fsk, h); r["ffvote%d" % h] = vote(mes, ff, h)
    return r
