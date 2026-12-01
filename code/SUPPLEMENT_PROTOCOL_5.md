# Fifth pre-specified protocol: corrected refresh variance, tuned filter baselines,
# stratified calibration

Fixed on 2026-11-25 before any evaluation run below (smoke tests used development seed 11
only). Motivation (second independent review): (i) the refreshed RO channel reported the
standard deviation min{s_R, s_Delta}, which is narrower than the posterior s.d. of
f_H = f_R + Delta and therefore over-confident by construction; the refresh results may
reflect this defect rather than a general property; (ii) the global-KF comparator may be
mistuned (it cost more than no filter); (iii) the theorem covers a stratified split
calibrator, whereas the evaluated rolling calibrator is unstratified. All results are
reported. Driver `cie_supplement5.py`, outputs `results/supp5/`, summary
`cie_supplement5_summary.py`.

Common settings: event-based simulator, VoI-R with value-weighted admission (adm="value"),
budget 5%, default costs, audit refresh as in Part A.

## Q. Corrected refresh variance (new seeds 71-90, development line)
Variance modes of the refreshed channel: "min" (original), "post" (GP posterior s.d. of the
correction, i.e. the predictive s.d. of f_R + Delta) and "add" (sqrt(s_R^2 + s_Delta^2),
conservative). Arms for the cold-start (40 runs) and mature (200 runs) surrogate:
no refresh; unguarded min; unguarded post; unguarded add; safeguarded post; safeguarded add.
Primary: each refresh arm minus no refresh (paired over 20 seeds).
## Q2. New product variant (new lines 211-218)
As Part M of protocol 4 (B2 from part 1600, 30 first-article HF runs), same six arms.
Primary: variant-segment cost of each refresh arm minus no refresh.
## Q3. Transport lines (the 12 lines of cie_transfer.py, locked kernels, caps 0.5%/1.5%)
Arms: VoI-R with no refresh, unguarded post, unguarded add, safeguarded post, safeguarded add.
Primary: refresh arms minus no refresh (line = unit).

## R. Tuned filter baselines
Process-noise scale q in {0.3, 1, 3, 10, 30, 100} (multiplies all process-noise variances)
is selected separately for the global KF, the contextual KF and the decomposed contextual
filter by the mean log predictive density of the RO channel on gauged RO-decided parts,
on tuning seeds 11-14 (mature surrogate, no refresh). Evaluation on new seeds 91-98:
adaptive calibration without filter, tuned global KF, tuned contextual KF, tuned decomposed
filter (final framework, no refresh, value admission). Primary: tuned decomposed filter vs
adaptive calibration alone and vs tuned global KF.

## S. Stratified (Mondrian) rolling calibration
Seeds 91-98, final framework (mature surrogate, no refresh, value admission), with the RO
calibrator unstratified (as before) and stratified by the standardised distance of the RO
prediction to the nearest limit (strata < 2, 2-4, >= 4 predictive s.d.). Reported: cost,
holds, realised miscoverage overall and per stratum, and within the RO-ambiguous stratum.
