"""Structurally misspecified plants for SUPPLEMENT_PROTOCOL_4.md (Part N).

The released testbed generates the plant from the HF model at hidden states plus the entity
effects that the filter represents.  Each scenario below adds structure that the filter cannot
represent exactly.  Magnitudes are tied to the standard deviation of the tool-level discrepancy
of the released line, s_tool = [0.0045 mm, 0.00046, 0.111 g mm]:
  M1 interaction : lot x tool interaction, N(0, (0.5 s_tool)^2) per (lot, tool) pair and characteristic
  M2 drift       : unmodelled common drift (AR(1), phi = 0.999), marginal s.d. 0.5 s_tool
  M3 wear        : nonlinear, tool-specific wear g_t w^3 s_tool, g_t ~ U(0.5, 1.5); thinner wall,
                   larger imbalance, no effect on groove filling
  Mall           : M1 + M2 + M3;   Mall2 : 2 x (M1 + M2 + M3)
"""
import numpy as np

S_TOOL = np.array([0.0045, 0.00046, 0.111])
KINDS = ("M0", "M1", "M2", "M3", "Mall", "Mall2", "M4")   # M0: unperturbed; M4: non-additive (protocol 6)


def perturbation(L, kind, seed):
    rng = np.random.default_rng([seed, 4242])
    N = len(L["i"]); P = np.zeros((N, 3))
    lot, tool, w = L["lot"], L["tool"], L["Xrec"][:, 9]
    parts = {"M1", "Mall", "Mall2"}, {"M2", "Mall", "Mall2"}, {"M3", "Mall", "Mall2"}
    if kind in parts[0]:
        pairs = {}
        for j in range(N):
            k = (int(lot[j]), int(tool[j]))
            if k not in pairs:
                pairs[k] = rng.normal(0.0, 0.5 * S_TOOL)
            P[j] += pairs[k]
    if kind in parts[1]:
        phi = 0.999; e = rng.normal(0.0, 1.0, (N, 3)); z = np.zeros((N, 3))
        for j in range(1, N):
            z[j] = phi * z[j - 1] + e[j]
        z = (z - z.mean(0)) / z.std(0)
        P += 0.5 * S_TOOL * z
    if kind in parts[2]:
        g = rng.uniform(0.5, 1.5, int(tool.max()) + 1)
        P += (g[tool] * w ** 3)[:, None] * (S_TOOL * np.array([-1.0, 0.0, 1.0]))
    if kind == "Mall2":
        P *= 2.0
    if kind == "M4":
        # non-additive discrepancy: product of standardised wear, true lubricant friction and feed, plus an
        # ambient-temperature threshold; no additive entity structure (protocol 6)
        zw = np.tanh(3.0 * (w - 0.5))
        zm = (L["Xtrue"][:, 7] - 0.10) / 0.008
        f = L["Xrec"][:, 0]; zf = (f - f.mean()) / f.std()
        prod = zw * zm * zf
        P += (prod / prod.std())[:, None] * S_TOOL * np.array([-1.0, 1.0, 1.0])
        P[:, 0] -= 0.5 * S_TOOL[0] * (L["Xrec"][:, 8] > 26.0)
    return P


def misspecified_line(L, kind, seed):
    Lm = dict(L)
    Lm["Yplant"] = L["Yplant"] + perturbation(L, kind, seed)
    return Lm
