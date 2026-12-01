# Tenth pre-specified protocol (paper B): data-driven twin and end-to-end linkage + tracing

Fixed on 2026-11-25 before any run below. Motivation (second review of paper B): whether the
tracing gain comes from the HF model or from the residual bookkeeping (entity effects,
checkpoint, contrast); whether linkage errors propagate into tracing. Known-onset set-up and
seed-7 scenarios of protocol 7 (25 per fault type), so that results pair with Table T7.
Code `tracing_p10.py`, driver `cie_supplement10.py`, outputs `results/supp10/`.

(a) Data-driven twin: gradient-boosted regressors of the three characteristics on all recorded
inputs (300 trees, depth 3), trained on the gauged parts before the checkpoint, replace the
RO channel (s.d. from a 20% hold-out); filter, checkpoint, standardisation and factors as in
protocol 7. Reported: isotropic factor, isotropic contrast, signature factor (signatures still
from the HF model, as a hybrid). All four fault types.
(b) End-to-end: the lot links of the genealogy (filter context and candidate entities) come
from identity resolution of corrupted records (seed 400): original corruption mix at p = 0.30
and unseen corruptions at p = 0.30, each with Fellegi-Sunter matching (unlinked records form
one 'unknown lot') and with the decoder. Lot faults only (the other entities do not depend on
lot links). The fault is injected on the true lot; the true entity is the linked lot with the
same code.
Reported: top-1/top-3/MRR with Wilson intervals; paired McNemar tests against the protocol-7
results with the true genealogy and the HF twin.
