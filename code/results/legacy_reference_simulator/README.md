# Legacy outputs of the reference simulator (not used for any claim in the paper)

`cie_paired_legacy.py` produced these files with the original simulator, in which a
gated part could see its own HF result at submission time (see the manuscript, subsection
"Compared methods and metrics"). That information leak inflates the benefit of
escalation (e.g. about -45% cost against RO-only here, versus a few percent in the
event-based simulator). They are kept only so that the change can be audited.
All reported event-based results are in `results/cie_event_*.json` (original
platform) and `results/supp/` with `results/cie_supplement_summary.json` (rerun).
