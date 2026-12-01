# Second pre-specified protocol: oracle bound, revised escalation rule, tracing baselines

Fixed on 2026-11-23, after the results of SUPPLEMENT_PROTOCOL.md were known and
before any run below. The two method changes (F1, F2) were motivated by those
results; they are therefore evaluated only on data not used so far (new seeds
31-50 of the development line and the 12 transport lines, which were not used
for any design decision), and every comparison below is reported whatever its
outcome. Driver: `cie_supplement2.py`; outputs `results/supp2/`; summary
`cie_supplement2_summary.py` -> `results/cie_supplement2_summary.json`.

## E. Hindsight oracle bound (no method change)
RO-only replays (event-based, as in Part A) on seeds 11-30, cold start (40 runs, audit
refresh) and mature (200 runs, no refresh), logging for every RO-ambiguous part the
decision the HF gate would have made and the true conformity. The immediate value of
escalating part i is  b_i = c_H - c_FA*[HF accepts a bad part] - c_FR*[HF rejects a good
part] - c_HF  (b_i = -c_HF if the HF gate is also ambiguous). The oracle escalates the
k parts with the largest positive b_i. It ignores queueing, deadlines and learning
effects, so it bounds the immediate decision value of escalation, not the total value.
Reported: oracle saving per part for k = VoI-R's realised calls (Part A), k = budget cap
(5%), and unlimited k; for all nine cost cells of Part B (the RO-only trajectory does
not depend on the costs) and for both surrogate states. Used for the decision map.

## F. Revised escalation rule VoI-R+ (two pre-specified changes)
F1 Refresh gate: at each scheduled refresh the candidate correction is accepted only
if, on the 400 most recent gauged parts whose measurements have arrived, the empirical
(1-alpha/2) quantile of the normalised max-score times the median predictive standard
deviation (relative to [0.006, 0.0008, 0.2]) is smaller than for the current channel;
otherwise the current channel is kept and the filter is not reset.
F2 Value-weighted admission: the hard test W + S(1+2c_s) <= Delta is replaced by
escalating iff  p_i * v_i > lambda + c_HF, with p_i = P(W + S <= Delta) under the
lognormal service model and the observed-queue wait estimate W.
Evaluation on seeds 31-50 (20 seeds), default costs, budget 5%:
cold start: VoI-R, VoI-R+, RO-only, random matched to VoI-R+ calls;
mature (200 runs): VoI-R with refresh, VoI-R+ (refresh gated), VoI-R without refresh,
RO-only without refresh; tight deadline (90 s, mature, no refresh): VoI-R and VoI-R+.
Primary comparisons: VoI-R+ vs VoI-R and vs RO-only in each block (paired t, seeds).

## G. Transport lines with VoI-R+
The 12 lines of `cie_transfer.py` (locked kernels) at caps 0.5% and 1.5%, all arms
(RO-only, random, learned, VoI-R) re-run on this platform plus VoI-R+ under the same
fixed cap. Line = unit of replication.

## H. Tracing baselines and signature misspecification
Same 100 injected-fault scenarios as Exp. 5 (same random streams). Added methods:
(i) black-box residual Bayes factor: a gradient-boosted regressor per characteristic
(200 trees, depth 3) fitted on all recorded inputs of the gauged pre-onset reference
parts, residuals standardised on the reference and scored like the raw-quality BF
(onset profiling, in-control heterogeneity); (ii) the proposed signature factor with
misspecified signatures: each signature vector multiplied element-wise by
exp(N(0, 0.3^2)) and rotated by a random angle of up to 30 degrees in the
characteristic space, drawn once per scenario. Top-1 and top-3 accuracy reported
for all methods; the existing methods are re-scored to confirm reproduction.
