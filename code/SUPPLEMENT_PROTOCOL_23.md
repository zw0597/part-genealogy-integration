# Twenty-third pre-specified protocol (paper B): integration layer, realistic investigation triggers, leave-one-line-out
# calibration and the return-penalty grid

Fixed on 2026-12-02 before any run below, after an internal editor-style review of the JIII version. All results are reported.
Code `genealogy_store.py`, `tracing_trig.py`; driver `paperB_supplement23.py`; analysis `summ23.py`; outputs `results/supp23/`.

## C23: implemented integration layer
The genealogy of the paper is implemented as a temporal property graph in SQLite (tables for ISA-95 objects: material lots,
material definitions, equipment, personnel classes, operations records/parts; one edge table with relation type and validity
interval [t_from, t_to)). Source records are ingested through declarative mappings from three native schemas: (i) the
spinning line (SAP lot master, MES part records with corrupted lot references resolved by Fellegi-Sunter or by the decoder
with returns, PLM revisions), (ii) the tablet record (Laboratory.csv), (iii) the CMP record (per-wafer table with usage
counters; consumable instances from counter resets). Each lot/consumable instance is exported as an Asset Administration
Shell (AAS V3 metamodel) submodel in JSON and validated against the official AAS JSON schema if obtainable.
Reported: number of source attributes mapped per source, ingest time, rows; latency (median and 95th percentile over 1000
random queries) of (Q1) context of a part, (Q2) forward containment (all parts that consumed a lot or used an entity within
a time window), (Q3) backward trace (all upstream entities of a part), (Q4) evidence set of a tracing query (gauged
descendants of all candidate entities in a window); the same on a 10x replicated spinning line (120 000 parts).
End-to-end containment: spinning line, original corruption p = 0.3 and the combined ambiguous condition of protocol 21 (RX),
seeds 2121-2123; for every lot, the forward-containment set from the store built with FS links or with the decoder's links
is compared with the true set (part-level precision and recall, number of missed affected parts).

## T23: complaint runs as investigation triggers, with an abstain option
Trigger (identical for all streams): rolling count of gauged parts found nonconforming (plant specification; about 40 gauged
parts per window at the 20% gauging rate) over the last 200 parts from part 300 (the plant output of a fault-free line is fixed,
so only the sampled gauging makes runs of nonconforming parts vary between streams, as in a plant); an investigation is opened when the count reaches c*, and the trigger restarts 1000 parts later.
c* is the smallest count for which fault-free calibration streams (released line, gate seeds 2311-2340) open at most 0.5
investigations per stream on average. Streams: faults of magnitude x1 and x1.5 (generator of protocol 21), 25 per type each,
released line (stream seeds 2301, 2302, each split into three sub-streams 23010-23012 and 23020-23022 with 9, 8, 8 faults); fault-free test streams (seeds 2341-2380). An investigation in a fault stream opened at
or after the onset is an assignable-cause investigation with the injected entity as truth; investigations before the onset and
in fault-free streams are null investigations (no assignable cause among the candidates).
Query: at the trigger time, onset-free checkpoint rule, scoring as protocol 21. Temperature and conformal threshold: pooled
fit on all 660 faults of protocols 21-22. Abstain rule: "no assignable cause" if the largest profiled score of the signature
factor is below a threshold set to the 90th percentile of that score over the null investigations of the calibration streams.
Reported: share of faults that opened an investigation (by type and magnitude) and delay; among assignable-cause
investigations: share attributed (not abstained), top-1/top-3, coverage and size of the 90%/95% sets; among null
investigations of the test streams: false-attribution rate (attributed although no assignable cause); raw-quality and
isotropic factors for comparison (same rule).

## L23: leave-one-line-out calibration (analysis of existing outputs)
All 660 complaint-triggered faults of protocols 21-22 on seven lines (released line, s71-s76). For each line: temperature and
LAC threshold fitted on the other six lines, coverage and size evaluated on the held-out line (a = 0.10, 0.05); pooled over
held-out lines with Wilson intervals; also per fault type.

## P23: return-penalty grid
Development data and selection rule of protocol 20, grid psi_r in {12, 15, 18, 24, 36} (12 = switch penalty, the definitional
lower bound). If a value other than 18 is selected, it is evaluated with 18 on fresh seeds (tablet 2411-2415, spinning lines
2401-2403, all cells of protocol 20); the paper's default stays 18 unless the new value is better on the fresh seeds in pooled F1.

## Outcome of P23 and resulting reruns (2026-12-02)
The extended grid selected psi_r = 12 (= psi) on the development data; on the fresh seeds it was better than 18 in pooled F1
(98.86% against 98.49%), so by the rule above the default becomes 12. The ambiguous-record linkage and tracing of protocol 21
(same seeds) and the end-to-end containment of C23 are rerun with psi_r = 12 (environment variable PSI_R=12; outputs
results/supp23/amb12/ and C23_store_psi12.json); the psi_r = 18 outputs are kept.
