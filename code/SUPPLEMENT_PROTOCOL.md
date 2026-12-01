# Supplementary event-based experiments: pre-specified protocol

Fixed on 2026-11-22 before any of the runs below were started. All cells are
reported, whatever their outcome. Driver: `cie_supplement.py`; outputs in
`results/supp/`; summary: `cie_supplement_summary.py` -> `results/cie_supplement_summary.json`.

## Platform note (reason for re-running the original seeds)
Re-running `cie_paired.py` seed 11 on the current platform (macOS arm64, Python 3.12,
NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1) reproduces the mature (no refresh)
arms exactly but not the cold-start arms: audit counts, nonconformance and
miscoverage are identical, holds differ (cold RO-only 0.4866 vs archived 0.5403).
The difference arises in the L-BFGS hyper-parameter optimisation of the GP
refresh, which is platform-sensitive; results on one platform are deterministic
and independent of the BLAS thread count. Therefore every comparison below is
re-run entirely on one platform, including the original seeds 11-18. Archived
outputs of the earlier platform are retained unchanged.

## Common settings
Event-based simulator as in `cie_paired.py`: `observable_events=True, refresh_audit=True,
shadow=True, risk_voi=True`, budget 0.05, all other settings at their defaults.
Costs default c_FA=50, c_FR=5, c_H=1.5, c_HF=0.3. Paired 95% t intervals over seeds,
the seed (gauge, audit and service draws) being the observation.

## Part A: replication with more seeds (cold start and mature)
Seeds 11-30 (20 seeds). Arms and matching rule exactly as in `cie_paired.py`
(VoI-R full refresh; random and learned matched to VoI-R's call count; VoI-R audit
refresh; RO-only; mature VoI-R and RO-only with 200 training runs).
Primary comparisons: cold VoI-R vs RO-only, vs matched random, vs matched learned.
The previous 8-seed analysis is reported alongside for transparency.

## Part B: cost-ratio map
Cold start (40 runs) and mature (200 runs). Grid c_FA in {15, 50, 150} x c_HF in
{0.1, 0.3, 0.9} (c_FR=5, c_H=1.5 fixed); seeds 11-18. Arms: VoI-R, RO-only and (cold
start only) random matched to VoI-R's calls. Costs are evaluated with the same cost
vector that the policy uses. The default cell (50, 0.3) is taken from Part A.

## Part C: prior weight of the risk estimate
Cold start; prior weight w in {10, 20, 40, 80} in rho_hat = (e+1)/(n+w) (default
w = 2/alpha = 40); seeds 11-18. Arms: VoI-R and random matched to its calls.
Also recorded: calls, decisive yield, false accepts.

## Part D: Exp. 3 and Exp. 6 in the event-based simulator
200 training runs, budget 0.05, seeds 11-18. Variants exactly as in `exp23.py`
(Exp. 3: static twin, static + ACI, global KF, contextual KF, decomposed contextual
KF, full backfeeding; Exp. 6: full; RO-variance score; without admission; full and
without admission at a 90 s deadline; without decomposition; without context;
without adaptive conformal; without RO refresh; without irreducible-variance term)
plus RO-only. Outputs for seed 11 are kept for Fig. 5 (backfeeding traces).
