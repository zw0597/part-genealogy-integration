# Third pre-specified protocol: is escalation useful once the refresh is gated?

Fixed on 2026-11-24, after the results of SUPPLEMENT_PROTOCOL_2.md and the diagnostics in
results/diag/ (diag_refresh.py, diag_mechanism.py; seeds 51-54) were known and before any
run below. Finding that motivates it: on new data the refresh gate of VoI-R+ rejected every
candidate refresh, and the unrefreshed configurations cost about half as much; the refresh
leaves mean accuracy unchanged but adds occasional large corrections that inflate the
simultaneous (max-score) calibration quantile. All protocol-2 comparisons with refresh-based
arms therefore confound escalation with the refresh. This protocol adds the missing
comparators with the same refresh gate. All results are reported.

## I. Development line, seeds 31-50 (cold start, 40 runs, budget 5%, default costs)
Arms: RO-only with the refresh gate; random routing with the refresh gate, matched to the
calls of VoI-R+ (existing run `cold_plus`); RO-only without refresh.
Primary comparison: VoI-R+ vs gated RO-only and vs gated matched random (paired t over seeds).

## J. Transport lines (12 lines, caps 0.5% and 1.5%, locked kernels)
Arms with the refresh gate: RO-only, random (p = 0.10 under the cap), learned cascade, as in
cie_transfer.py. Primary comparison: VoI-R+ vs each gated arm (line = unit).

## K. Oracle bound without refresh (added before any K run)
The cold-start oracle logs of protocol 2 (Part E) were recorded on RO-only trajectories with
the audit refresh, whose inflated calibration makes about 40% of parts ambiguous. Part K
repeats the oracle logging on RO-only trajectories without refresh, cold start and mature,
seeds 31-50, and evaluates the same oracle quantities on the nine-cell cost grid.

## L. Ablation of the final configuration (added before any L run)
Exp. 3/6 variants of Part D (seeds 11-18, 200 runs, b = 5%) whose configuration uses the
refresh are re-run with the refresh gate (F1); variants without refresh are identical and
are taken from Part D. This defines the "full framework" rows of the final ablation table;
it evaluates no new claim.
