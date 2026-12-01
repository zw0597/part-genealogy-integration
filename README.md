# Part-level genealogy integration and calibrated root-cause tracing

Code, pre-specified study protocols and per-run outputs for the manuscript

> *From corrupted ERP–MES records to calibrated root causes: A digital twin integration layer for part-level traceability*
> (submitted to the *Journal of Industrial Information Integration*).

The repository contains

| Part of the paper | Code | Outputs |
|---|---|---|
| Temporal genealogy graph, native-schema ingestion, AAS export, containment queries | `code/genealogy_store.py` | `code/results/supp23/C23_*` |
| Identity resolution (Fellegi–Sunter + stream decoding with lot returns) | `code/linkage.py`, `linkage_ret.py`, `linkage9.py`, `linkage_stress.py`, `linkage_real.py`, `linkage_amb.py` | `code/results/exp4_linkage.json`, `supp7`, `supp9`, `supp19`–`supp23` |
| Sequence-aware linkage baselines (forward fill, window vote) and common candidate pool for tracing | `code/linkage_seq.py`, `paperB_supplement24.py`, `summ24.py` | `code/results/supp24/`, `supp24_summary.json` |
| Twin residuals and Bayes-factor tracing | `code/tracing.py`, `tracing_alarm.py`, `tracing_bb.py`, `tracing_p10.py`, `tracing_real.py`, `tracing_cal.py`, `tracing_trig.py`, `tracing_amb.py`, `twin_ops.py` | `code/results/supp2`, `supp4`, `supp7`, `supp9`, `supp10`, `supp19`–`supp23` |
| Calibration, conformal candidate sets, abstention | `code/summ21.py`, `summ22.py`, `summ23.py` | `code/results/supp21_summary.json`, `supp22_summary.json`, `supp23_summary.json` |
| Simulation testbed (spinning line, HF model, reduced-order channel) | `code/line_sim.py`, `hf_model.py`, `rom.py`, `gen_lines9.py`, `gen_lines22.py` | `code/data/` |
| Third-party FE model (DDACS deep drawing) | `code/ddacs/` | `code/results/supp9/D9_ddacs.json` |
| Measured records (tablet batches, CMP wafers) | `code/pharma/pharma_release.py`, `code/cmp/cmp_release.py` | see above |
| Tables and figures of the paper | `code/tables_paperB19.py`, `tables_paperB21.py`, `tables_paperB22.py`, `tables_paperB23.py`, `tables_paperB24.py`, `figures_paperB.py`, `figures_paperB19.py` | |
| Architecture figure (TikZ) | `figures/fig1_arch.tex` | |

Every evaluation study was fixed in a dated protocol file before its runs (`code/SUPPLEMENT_PROTOCOL_*.md`); the table
"Evaluation studies" of the paper maps the studies to these files. All results, including unfavourable ones, are reported.

## Environment

Python 3.12 with numpy 2.5, scipy 1.18, scikit-learn 1.9, pandas 3.1, matplotlib 3.11 and jsonschema 4.26
(`pip install -r requirements.txt`). Scripts are run from `code/`. Multiprocessing drivers use up to 12 workers;
set `OMP_NUM_THREADS=1`.

## Data

* **Simulation testbed.** `code/data/line_base.pkl` (released line), reduced-order models and fault signatures are included.
  The further lines are regenerated with `python gen_lines9.py` (seeds 71–73) and `python gen_lines22.py` (seeds 74–76).
* **Tablet record** (`code/pharma/data/`): Žagar, J. & Mihelič, J. (2022), *Sci. Data* 9:99,
  https://doi.org/10.6084/m9.figshare.c.5645578, CC BY 4.0; files included unchanged.
* **CMP record**: PHM Society 2016 Data Challenge. The raw data are not redistributed. Download the challenge data
  (e.g. the public mirror https://github.com/akangel0307/PHM-Data-Challenge), set `PHM16_DIR` to the folder
  `data/2016 PHM Data Challenge` and run `python cmp/build_table.py` to create `cmp/cmp_wafers.csv`.
* **DDACS** finite-element runs: https://doi.org/10.18419/DARUS-4801 (see `code/ddacs/README.md`).
* **AAS JSON schema** for the export validation: `schemas/json/aas.json` of https://github.com/admin-shell-io/aas-specs;
  set `AAS_SCHEMA` to its path.

## Reproducing the main results

```bash
cd code
python paperB_supplement19.py      # measured records: linkage and tracing
python paperB_supplement20.py      # decoder with lot returns
python paperB_supplement21.py      # complaint-triggered calibration, detection power, ambiguous records
python gen_lines22.py && python paperB_supplement22.py   # multi-line calibration
python paperB_supplement23.py      # investigation triggers, return-penalty grid
PSI_R=12 python paperB_supplement23b.py   # ambiguous records with the selected return penalty
PSI_R=12 python genealogy_store.py        # integration layer, AAS export, end-to-end containment
python paperB_supplement24.py      # sequence-aware linkage baselines
python summ21.py; python summ22.py; python summ23.py; python summ23b.py; python summ24.py
python tables_paperB19.py; python tables_paperB21.py; python tables_paperB22.py; python tables_paperB23.py; python tables_paperB24.py
```

The code base is shared with a companion study on calibrated quality release; files specific to that study are not
included here.

## License

Code: MIT License (see `LICENSE`). Third-party data keep their own licenses.
