# Twenty-first pre-specified protocol (paper B): calibrated candidate sets, detection power, ambiguous records

Fixed on 2026-12-01 before any run below. Motivation: editor comments (Computers in Industry, desk decision):
(1) linkage was not tested on naturally ambiguous records, undocumented rework or conflicting consumption
histories; (2) the onset-free scan detected 24-32% of the injected faults and the attributions were overconfident,
so conditional ranking gains do not establish dependable end-to-end identification. All results are reported.
Code `tracing_cal.py`, `linkage_amb.py`; driver `paperB_supplement21.py`; outputs `results/supp21/`.

## Part C21: complaint-triggered tracing, posterior calibration and conformal candidate sets
Setting: an investigation is triggered by an external event (complaint, customer return) at t_q = onset + U{300,...,900}
parts (complaint latency); the onset is not used by any method. Checkpoint: the last one at least 1000 parts before
t_q (rule of protocol 9); evidence: gauged parts up to t_q; reference segments as in protocol 9 (`trace_at`, Hq = 0).
Scenarios (fault generator of protocols 2-9, one fault per stream):
- calibration set: released line, stream seed 2101, 25 faults per type (100);
- test set: released line, stream seed 2102, 25 per type (100); new lines s71-s73, stream seed 2103, 15 per type and line (180).
Stored per scenario: the score vectors of all five methods of protocol 9, the true entity and the group of entities
whose post-onset evidence coincides with it (counted as correct, as before).
Calibration (fixed): candidate probabilities p_v = softmax(score_v / T) over candidates with finite score; the
probability of the true group is the sum over its members. T is fitted on the calibration set by minimising the
negative log-likelihood of the true group (grid T in 10^[-1,2.5], 200 points). Conformal candidate set (split
conformal, least-ambiguous-set-valued rule): nonconformity 1 - p_true; threshold = the ceil((n+1)(1-a))/n
empirical quantile over the calibration set; set = all candidates with 1 - p_v <= threshold; a in {0.10, 0.05}.
Reported on the test set, for the proposed factor and the isotropic twin factor (and raw-quality BF for reference):
top-1 and top-3 accuracy; expected calibration error (10 equal-width bins) of the top-candidate probability before
(protocol-9 posterior with H0 prior 1/2) and after temperature scaling; reliability table; empirical coverage of the
conformal set with Wilson interval and mean/median set size, overall and per fault type and per line.
Primary: coverage of the 90% set of the proposed factor on the test set, and its mean set size.

## Part D21: detection power of the onset-free scan
Released line, alarm rule and threshold of protocol 9 (h from results/supp9/C9_base.json). Fault magnitude multiplier
m in {1, 1.5, 2} applied to the injected change (lot: strength reduction and n_h shift x m; tool: ripple amplitude x m;
lathe: runout increase over its nominal value x m; lubricant: friction increase x m). 25 faults per type and m (stream
seeds 2111-2113). Reported: detection rate within 500, 1000, 2000 parts after onset and by the end of the stream, with
Wilson intervals; median detection delay; per type. The m = 1 cell repeats protocol 9 on new seeds.

## Part N21: naturally ambiguous records (linkage), and their effect on tracing
Record perturbations added on top of key corruption (original mix, p = 0.2), applied to the released spinning line and
new lines s71-s73 (seeds 2121-2123) and to the tablet record (W and G regimes, seeds 2121-2125):
- R: undocumented rework, a share r in {2%, 5%} of the parts receives a second MES record with the same serial and
  lot reference (corrupted independently with the same mix), written 50-500 parts (tablets: 2-20 batches) later;
- X: conflicting consumption history, a share c in {2%, 5%} of the parts receives a second record at the same time
  with the valid code of the next lot of the same stream;
- RX: r = c = 5%, together with interleaving of 5% of the parts at lot changes (spinning lines only).
Methods: Fellegi-Sunter (EM), monotone decoder and decoder with returns (psi_r = 18), both with the consumption order
estimated from the records. Metrics: record-level F1 of lot links; part-level accuracy (a part's lot is the most frequent
assignment over its records, ties broken by the first record); for X, the share of conflicting parts whose resolved lot
is the true one.
Effect on tracing (known onset, set-up of protocol 10): lot faults (25, stream seed 7 scenarios of protocol 10) traced on
genealogies whose part-level lot labels come from FS or the decoder with returns under RX on the released line
(seed 2121), against the true genealogy. Metric: top-1 accuracy of the signature and isotropic factors.

## Amendment after the first analysis (evaluation bug, 2026-12-01)
In the N21 tracing runs the lot fault was injected on the original lot labels, while the ambiguous records (and hence the
genealogy to be resolved) were generated from the interleaved lot labels; for 5% of the parts the injected fault and the
genealogy therefore referred to different physical lots. The runs were repeated with the fault injected on the interleaved
(physical) lots and the true genealogy defined by them. The superseded outputs are kept in results/supp21/_superseded.
