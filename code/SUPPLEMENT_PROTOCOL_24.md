# Twenty-fourth pre-specified protocol (paper B): sequence-aware linkage baselines and a common candidate pool

Fixed on 2026-12-02 before any run below. Motivation: independent review asked (i) whether simple sequence-aware smoothing of
Fellegi-Sunter (FS) links reaches the decoder, and (ii) whether the tracing comparisons depend on the different candidate pools
of the methods. All results are reported. Code `linkage_seq.py`, driver `paperB_supplement24.py`, analysis `summ24.py`,
outputs `results/supp24/`.

## S24: sequence-aware linkage baselines
Per stream (cell or material), records in time order; FS weights and EM as in all studies.
- FS + forward fill: records whose best FS weight is not positive (no link) take the lot of the previous linked record of the
  stream (the first records take the next linked one).
- FS + window vote: each record takes the most frequent FS lot (unlinked records excluded) among the records within +-h positions
  of the stream (ties: its own FS lot if linked, else the nearest linked record); h in {2, 5, 10}.
- FS + forward fill + window vote (vote applied to the forward-filled labels).
h is chosen on the development data of the return-penalty study (tablet seeds 1901-1905, spinning base line interleaving
0.05/0.10 seeds 200-202, original corruption 0.3 seeds 100-102) by mean F1. Evaluation: the fresh seeds and cells of the
return-penalty study (tablet 6 cells x seeds 2411-2415; four spinning lines x 6 cells x seeds 2401-2403) and the ambiguous-record
cells (seeds and cells of the complaint-triggered study, part-level accuracy), against FS, the monotone decoder and the decoder
with psi_r = psi. Primary: pooled F1 difference decoder minus best sequence-aware baseline (t-interval, wins) on the tablet and
spinning fresh seeds.

## U24: common candidate pool (analysis of stored score vectors)
All 660 complaint-triggered faults (released line and six new lines). Common pool per query: candidates with a finite score for
all five methods (signature factor, isotropic contrast, isotropic, black-box residual, raw-quality). Ranks recomputed within the
common pool with the same tie and confounded-group rules. Reported: pool size, top-1/top-3 per method, McNemar signature vs raw
and vs black-box; also within the signature factor's pool.
