# Twenty-second pre-specified protocol (paper B): multi-line calibration of the candidate sets

Fixed on 2026-12-01 before any run below, after the results of protocol 21. Motivation: in protocol 21 the 90% conformal
candidate set, calibrated on 100 faults of the released line only, covered 83.9% of 280 test faults (runout faults and one
new line below the nominal level). The likely cause is that the calibration set did not represent the lines and fault mix of
the test set. Code `tracing_cal.py` (unchanged scoring), `gen_lines22.py`, driver `paperB_supplement22.py`, analysis
`summ22.py`, outputs `results/supp22/`.

## Calibration set (data already used)
All 380 complaint-triggered faults of protocol 21 (released line 200, lines s71-s73 180), pooled. The temperature and the
conformal thresholds (a in {0.10, 0.05}) are refitted on this pooled set with the rules of protocol 21.

## Test set (new)
- three newly generated lines s74-s76 (same generator, simulator seeds 74-76; RO model and signatures not re-derived),
  stream seed 2202, 15 faults per type and line (180);
- released line, stream seed 2201, 25 faults per type (100).
Query rule, methods and stored quantities as in protocol 21 (complaint latency U{300..900}, onset-free checkpoint).

## Set rules
(i) least-ambiguous set (LAC) of protocol 21 with the pooled calibration (primary); (ii) adaptive prediction sets (APS:
candidates added in decreasing calibrated probability until the cumulative probability reaches the calibrated threshold,
non-randomised); (iii) the protocol-21 calibration (released line only) applied to the new test faults, for comparison.
Primary: empirical coverage of the 90% LAC set of the proposed factor on the 280 new test faults (Wilson interval) and its
mean size. Also reported: 95% sets, coverage per fault type and per line, ECE and the accuracy of attributions with a
calibrated probability above 0.9.
