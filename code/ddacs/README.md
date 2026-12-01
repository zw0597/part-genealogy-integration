Exp. 8 - deep drawing with the third-party DDACS FE model
1. extract_ddacs.py <folder with the 396 DDACS .h5 files of the rddac sub-study>  -> _E4_ddacs_extract.npz
   (per run: process parameters, thinning, plastic strain, draw-in, springback; OP10 thickness field)
2. exp8_ddacs.py _E4_ddacs_extract.npz prep <seed> 48 ; exp8_ddacs.py _E4_ddacs_extract.npz pol <seed> 48 0:12
   exp8_ddacs.py _E4_ddacs_extract.npz trace 0,1,...,24 48 trace.json
   (set OMP_NUM_THREADS=1; seeds 0-9 for the gate, 0-24 for tracing)
3. tab8.py -> tab_exp8.tex ; make_fig_small.py <h5 folder> _E4_ddacs_extract.npz -> fig_small.npz ; fig10.py -> fig10_ddacs.pdf
Data: Baum & Heinzelmann (2025), DDACS, https://doi.org/10.18419/DARUS-4801
