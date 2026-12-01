"""Protocol 20 (paper B): genealogy decoder that allows lot returns (re-use of an earlier lot, interleaving)."""
import numpy as np


def link_genealogy_ret(lots, mes, llr, switch_pen=12.0, return_pen=24.0):
    """Viterbi decoding per stream over its lots in issue order: stay (0), advance to the next lot (-switch_pen),
    or jump to any other lot of the stream (-return_pen). O(T x S) per stream."""
    out = np.full(len(mes), -1)
    mach = np.array([r["machine"] for r in mes])
    for mm in np.unique(mach):
        idx = np.where(mach == mm)[0]
        idx = idx[np.argsort([mes[i]["t"] for i in idx], kind="stable")]
        cand = sorted([k for k, l in enumerate(lots) if l["machine"] == mm], key=lambda k: lots[k]["gi_start"])
        E = llr[np.ix_(idx, cand)]; T, S = E.shape
        dp = E[0] - switch_pen * np.arange(S); dp = np.maximum(dp, E[0] - return_pen)
        bp = np.zeros((T, S), int); ar = np.arange(S)
        for t in range(1, T):
            prev = dp
            move = np.concatenate([[-np.inf], prev[:-1] - switch_pen])
            j = int(np.argmax(prev)); jump = prev[j] - return_pen
            best = prev.copy(); arg = ar.copy()
            m = move > best; best = np.where(m, move, best); arg = np.where(m, ar - 1, arg)
            m = jump > best; best = np.where(m, jump, best); arg = np.where(m, j, arg)
            dp = best + E[t]; bp[t] = arg
        s = int(np.argmax(dp)); path = [s]
        for t in range(T - 1, 0, -1):
            s = bp[t, s]; path.append(s)
        out[idx] = [cand[s] for s in path[::-1]]
    return out
