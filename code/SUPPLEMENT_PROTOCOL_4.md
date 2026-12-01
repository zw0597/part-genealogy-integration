# Fourth pre-specified protocol: refresh where it should help, misspecified plants,
# measured-data uncertainty and conditional coverage

Fixed on 2026-11-24 before any run below. Motivation: an independent review of the
protocol-3 version noted that (i) the refresh safeguard never accepted a refresh, so it was
not shown to accept a useful one; (ii) the simulation evidence may hold by construction
because the plant shares the filter's structure; (iii) the measured-data comparisons lacked
hold/acceptance rates and uncertainty, and some pilot-limit settings are degenerate;
(iv) the split-calibration bound is vacuous when the nonconforming share is below alpha.
All results below are reported, whatever their outcome. Driver `cie_supplement4.py`,
outputs `results/supp4/`, summary `cie_supplement4_summary.py`.

## M. New product variant (refresh should help)
Scenario design (done before this protocol, using only the HF model and the RO channels;
`explore_variant.py`, log in results/diag/): candidate recipes inside the RO design range
were screened for (a) >= 90% HF-conforming parts at nominal scatter and (b) cold-start RO
error at least twice that in the production region. Recipe B2 = [f 0.65, n 720, r 8.5,
c 0.962, k 1.00/0.95/0.90/0.85, dc3 -0.005, dc4 0.000] met both (HF conforming 99%; RO-40
error 2.5x production). Lines: 8 new line seeds 201-208, 4800 parts, recipe A.01 for parts
0-1599 and B2 from part 1600; 300 commissioning parts; the first 30 B2 parts are evaluated
offline by HF as first-article runs (enter the refresh buffer and the HF-RO discrepancy).
Default regime settings, VoI-R with value-weighted admission, budget 5%, default costs,
GP kernels re-estimated at refresh as in the development line.
Arms, for the cold-start (40 runs) and mature (200 runs) surrogate: no refresh; unguarded
refresh; safeguarded refresh (VoI-R+). Primary: safeguarded vs no refresh, and safeguarded vs
unguarded (paired over lines), on all evaluated parts and on the variant segment (part >= 1600).
Also reported: share of candidate refreshes adopted.

## N. Structurally misspecified plants (misspec.py)
Development line with perturbed plant outputs; kinds M1 (lot x tool interaction), M2
(unmodelled AR(1) drift), M3 (nonlinear tool-specific wear), Mall (all three), Mall2 (twice
Mall); magnitudes tied to the tool-level discrepancy s.d. (see misspec.py). Seeds 61-68
(gate seed = perturbation seed), 200 training runs, budget 5%. Variants: adaptive calibration
without filter (Static + ACI), global KF, contextual KF (all without refresh, as in Exp. 3),
and the final framework (decomposed contextual filter, VoI-R+). Primary: final framework vs
Static + ACI and vs global KF in each kind (paired over seeds).
Tracing under Mall: the 100 Exp.-5 scenarios (same random streams) with the Mall perturbation
(seed = scenario index) added to the plant after fault injection; methods raw-quality BF,
black-box residual BF (GBM), isotropic twin-residual BF and the signature factor.

## O. Measured replays with uncertainty
`cie_measured_transfer.py` settings (TubeBEND three limit pairs; RDDAC concave and convex)
with press limits at 4, 6, 8, 12 and 16 scaled MADs (12 and 16 added to obtain realistic
nonconforming shares). Arms adaptive RO, filtered RO, VoI-R, 10% cap. Reported for every
setting: acceptance, hold, nonconforming share, cost, and the VoI-R minus filtered-RO cost
difference with a 95% block-bootstrap interval (2000 resamples; blocks = production orders
for RDDAC, consecutive 20-tube blocks for TubeBEND). Settings with more than 50%
nonconforming parts are classified as degenerate: reported, but excluded from the headline
count.

## P. Conditional coverage (empirical check of the revised theorem)
In the Part-N runs of the final framework on the unperturbed line (seeds 61-68, recorded in
Part N as kind "M0") and in Part M, the realised miscoverage of the RO calibrator is reported
overall and within the stratum of RO-ambiguous gauged parts.
