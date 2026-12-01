# Nineteenth pre-specified protocol (paper B): identity resolution and tracing on measured genealogy records

Fixed on 2026-11-26 before any linkage or tracing method was run on these data. Already known: the structure
of both records (protocols 14 and 18 of paper A: lot counts, lot lengths, VM channels and their tuning-free
definitions), and the number of lot switches per material in the tablet record (API 364 switches / 238 lots,
SMCC 26 / 18, lactose 29 / 22, starch 34 / 17, i.e. lots are re-used after other lots). Motivation: paper B
had been evaluated only on simulated lines and a third-party FE model. All results are reported.
Code `linkage_real.py`, `tracing_real.py`; driver `paperB_supplement19.py`; outputs `results/supp19/`.

## Part L19: identity resolution on the real consumption sequences of the tablet record
Data: Zagar & Mihelic (2022), 1005 batches, lots of four materials (API, SMCC, lactose, starch). Each material is
one consumption stream (the role of a spinning cell); batch time t_i = i (batch index).
- ERP lot master: one code per lot (format of the testbed), material, quantity = number of batches using the lot
  + U{0,..,2}. Two record regimes: (W) usage windows: issue = first use - U(0.5, 3), end = last use + U(0.5, 3);
  (G) goods-issue records: issue = first use - U(1, 8), end = issue time of the next lot of the material + 8
  (last lot: open).
- Batch records: for every batch and material, the lot reference is corrupted with probability p by the original
  corruption model (p = 0.1, 0.3) or by the unseen model (p = 0.3; the "neighbour" is the next lot of the same
  material in issue order).
- Methods (code of protocols 4, 7, 9 unchanged): exact join, rule canonicalisation, canonical + edit distance,
  Fellegi-Sunter (EM), the genealogy decoder with the master issue order, and the decoder with the order estimated
  from the records.
- Metrics: precision, recall, F1 of lot links, pooled and separately for API and excipient lots; 5 replicates
  (seeds 1901-1905) per regime x corruption cell.

## Part T19: tracing of injected faults on measured residuals
Records: (a) tablets: residuals of the strong VM channel of protocol 18 (trained on batches 0-299; out-of-fold on
the pilot) for total impurities and minimum dissolution, studentised per strength by the pilot out-of-fold s.d.;
(b) CMP: residuals of the process-signal VM channel of protocol 14 (pilot 400 wafers), studentised per regime.
Raw evidence: the characteristic standardised by the pilot mean and s.d. per strength / regime.
Entities: (a) API lot, SMCC lot, lactose lot, starch lot, product code, API code; (b) dresser instance, head-kit
instance, polishing-table cycle, chamber.
Injection: entity type drawn uniformly from (a) the four lot types, (b) dresser, head kit, polishing-table cycle;
entity drawn uniformly among those whose first member lies in (a) batches 300-900, (b) wafers 900-2000; onset =
first member; every member from the onset is shifted by delta x pilot residual s.d. per characteristic with an
independent random sign; delta in {1, 2}. Evidence: all records in [onset - W, onset + H], W = H = (a) 100 batches,
(b) 200 wafers, all measured. Candidates: all entities with at least one member in the evidence window.
Methods: (1) twin-residual Bayes factor with in-control heterogeneity of each entity type estimated by moments
on the records before the window (after the pilot); (2) twin-residual contrast against contemporaneous
non-members; (3) raw-quality Bayes factor (same estimator, raw evidence); (4) defect-rate join (out of the
pilot-defined limits at 3 scaled MAD); (5) Lasso on the recorded inputs plus entity indicators (raw evidence).
Metrics: top-1 and top-3 accuracy of the injected entity, overall and per entity type; 200 injections per record and
delta (seeds 1-200). Detection: 200 null windows without injection (random window centre in the same range,
seeds 1001-1200) give the 95th percentile of the maximum score of each method; detection rate = share of
injections whose maximum score exceeds it. Primary: top-1 accuracy of (2) vs (3) and of (1) vs (3) at delta = 1, per
record (paired over injections, McNemar test).

Implementation details fixed with the protocol (before any run): heterogeneity by moments over entities with at
least 3 reference records; contrast with at least 10 contemporaneous non-members, otherwise the preceding window
of the same length (as in protocol 5 code), and if still too few, the non-members within four spans before the entity; ranks count ties against the injected entity (top-1 requires a strictly
largest score); Lasso alpha = 0.01 on standardised inputs and the sum of absolute entity coefficients over the
characteristics; CMP Lasso inputs are the VM inputs, tablet Lasso inputs those of the strong VM channel.
