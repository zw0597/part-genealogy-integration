# Twentieth pre-specified protocol (paper B): genealogy decoder with lot returns

Fixed on 2026-11-26 after the results of protocol 19 and before any run of the new decoder.
Motivation: in protocol 19 the monotone decoder fell below Fellegi-Sunter matching on the real tablet consumption
sequences (F1 87-90% against 88-99%), because real lots are taken up again after other lots (API: 126 returns over
363 switches; excipients: 7-17), the same failure as with interleaved coils in protocol 7.

## Method change
Decoder with returns (`linkage_ret.link_genealogy_ret`): Viterbi decoding over the lots of a stream ordered by
(estimated) issue order, with transitions stay (0), advance to the next lot in order (-switch_pen, as before) and
jump to any other lot of the stream (-return_pen). Emissions, order estimation from the records (protocol 9) and
switch_pen = 12 are unchanged. Complexity stays O(T x S) per stream.

## Development (data already used)
return_pen chosen from {18, 24, 36} by the mean F1 over: tablet record, both regimes, three corruption cells,
seeds 1901-1905 (protocol 19); spinning base line, interleaving q = 0.05 and q = 0.10, seeds 200-202 (protocol 7);
spinning base line, original corruption p = 0.3, seeds 100-102 (protocol 4). Decoder with order estimated from
the records in all cases.

## Confirmatory evaluation (new seeds and lines)
Methods: Fellegi-Sunter (EM), monotone decoder (estimated order), decoder with returns (estimated order, selected
return_pen).
(a) Tablet record: regimes W and G x {orig p = 0.1, orig p = 0.3, unseen p = 0.3}, seeds 1911-1915.
(b) Spinning lines base, s71, s72, s73: original corruption p = 0.3 (records of protocol 4) and unseen p = 0.3
(protocol 7), interleaving q in {0.02, 0.05, 0.10} with original corruption p = 0.2 (protocol 7), realistic
goods-issue records with original p = 0.3 (protocol 9); seeds 2001-2003.
Metrics: F1 of lot links; primary: decoder with returns minus Fellegi-Sunter and minus monotone decoder, pooled
over cells of (a) and over cells of (b), paired over cell x seed (t-interval, wins). All results are reported.
