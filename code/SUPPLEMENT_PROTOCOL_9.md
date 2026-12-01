# Ninth pre-specified protocol (paper B): tracing without knowledge of the fault onset

Fixed on 2026-11-25 before any run below (a single-scenario smoke test on stream seed 99, not
used in any result, only checked that the code runs). Motivation (independent review of
paper B): in protocols 2, 4 and 7 the checkpoint, the in-control reference segment and the
reference data of the raw-quality and black-box baselines were chosen with the true fault onset,
which is unknown in practice; all scenarios used one base line; no uncertainty was reported;
there was no no-fault (false-attribution) evaluation; the contribution of the contrast and of
the signature was not separated. All results are reported. Driver `cie_supplement9.py`,
code `tracing_alarm.py`, outputs `results/supp9/`.

## Monitoring and query (identical for all methods)
- Twin checkpoints on a fixed schedule: part 300 (end of commissioning) and every 1000 parts.
- Each checkpoint is validated by the out-of-sample mean and s.d. of the residuals of the
  previous checkpoint over the period ending at it (part 300: its first 400 gauged parts).
- Alarm: Crosier multivariate CUSUM (k = 0.5) on the gauged residuals of the most recent
  checkpoint, standardised with these validation statistics, from part 1000; reset after each
  alarm. Threshold h: 90th percentile of the maximal statistic over 20 no-fault streams of the
  same line (gate seeds 601-620). Change-point estimate tau_hat: the last reset before the alarm.
- Query at t_q = alarm + Hq, Hq in {0, 300} parts. Tracing uses the last checkpoint at least
  100 parts before tau_hat; residuals are re-standardised on the gauged parts between the
  checkpoint and tau_hat if there are at least 30 of them, else the validation statistics are
  kept. Reference data of the raw-quality and black-box baselines and the in-control
  heterogeneity: gauged parts 300 to tau_hat (fallback: the first 1000 gauged parts).
- The true onset is used only for scoring: the first alarm at or after the onset is the
  detection (earlier alarms are counted as false alarms of that stream), and entities whose
  post-onset evidence coincides with the true entity's are merged with it, as before.

## Methods
Raw-quality BF; black-box residual BF (GBM); isotropic twin-residual BF; isotropic twin-residual
BF with matched contrast (new ablation); signature factor with matched contrast (proposed).

## T9. Released line, 100 scenarios per fault type
Stream seeds 91-94 (25 scenarios per type each); same fault generator as before.

## N9. No-fault streams of the released line
Gate seeds 621-660: false alarms per stream, and the posterior of the top-ranked entity (with
the null hypothesis at prior 1/2) for every false alarm.

## G9. Three new base lines (simulator seeds 71-73; gen_lines9.py)
Same RO model and fault signatures as for the released line (not re-derived for the new
lines); threshold calibrated per line on gate seeds 601-620; 25 scenarios per fault type and
line (stream seed 95); 20 no-fault streams per line (gate seeds 621-640).

## Reported
Detection rate and delay; top-1 and top-3 accuracy (unconditional, an undetected fault counts
as a miss, and conditional on detection) with Wilson 95% intervals; paired McNemar tests of
the proposed factor against the isotropic factor with and without contrast; share of
confident attributions (posterior > 0.9) and their accuracy; false alarms and confident false
attributions in no-fault streams; share of queries whose checkpoint lies after the onset.

## D9. Deep drawing (DDACS), onset-free evidence window
The faulty lubricant lot and coil are drawn at random per scenario (lots 4 to n-4, coils 4 to
n-4); evidence: all parts from part 100 to the end of the 900-part stream (the query is made at
the end of the stream, independent of the onset); candidates: all lots and coils with parts in
the window; 25 scenarios per fault type (seeds 0-24). Methods as in the original study.

## Amendment before any evaluation run (alarm rule)
The smoke test on calibration streams 601-602 showed that the multivariate CUSUM on checkpoint
residuals accumulates the common-mode drift that a frozen checkpoint cannot follow (maximal
statistic 270-470 in no-fault streams), so it could not detect the faults. Before any evaluation
run it was replaced by a scan, and the tracing set-up was simplified accordingly:
- Every 100 parts from part 1100, the largest isotropic matched-contrast log Bayes factor over
  all candidate entities is computed on the gauged residuals of the last checkpoint that is at
  least 1000 parts old, from that checkpoint to the current part, with the in-control
  heterogeneity of each entity type estimated from the out-of-sample residuals of the previous
  checkpoint over the period ending at this checkpoint. The common-mode drift cancels in the
  contrast. Alarm: the statistic exceeds h, the 90th percentile of its maximum over 20 no-fault
  streams of the same line (gate seeds 601-620). After an alarm the scan restarts 1000 parts later.
- Tracing uses the checkpoint of the alarm, standardised with its validation statistics; the
  reference data of the raw-quality and black-box baselines and the in-control heterogeneity of
  the tracing factors are the gauged parts from 300 to the checkpoint. No change-point estimate
  is used. Query times Hq in {0, 300} as before.
- The alarm statistic is the isotropic contrast factor, i.e. one of the compared methods; the
  detected subset may therefore favour twin-residual methods over the raw-quality and black-box
  baselines, and unconditional accuracies are reported alongside conditional ones.

## K9. Identity resolution with realistic goods-issue records (added before its runs)
Motivation (review): the SAP goods-issue window of a lot was its true consumption interval
+/- 5-30 min and its quantity the true count + 0-5. Realistic records: a coil is issued 0.5-8 h
before its first use (uniform), the consumption end is unknown, so a lot's window runs from its
issue time to 8 h after the issue time of the next lot of the same machine (open for the last
lot), and the quantity is the nominal certificate quantity of 250 blanks. Corruptions: the
original mix at p in {0.10, 0.30} and the unseen mix of protocol 7 at p = 0.30; seeds 300-302.
Methods: the five methods of linkage.py and an ablation of the decoder whose emissions use only
the time window and the machine (no key evidence). Driver `linkage9.py`.

### K9 result and follow-up (added after K9 had run)
With realistic issue times the decoder fell to F1 76.5-76.8% at every corruption rate, far
below Fellegi-Sunter, because the issue order of the lots no longer equals their consumption
order and the monotone constraint then forces wrong assignments. Follow-up variant (a method
change made after seeing this result, therefore evaluated only on new corruption seeds 310-312):
the decoder orders the lots of a machine by the median time of the MES records whose
canonicalised key matches the lot exactly (issue time for lots without such records), i.e. the
consumption order is estimated from the records themselves. Same three conditions.
