"""Build fig_small.npz for fig10.py.

usage: python make_fig_small.py <folder with the DDACS .h5 files> <_E4_ddacs_extract.npz>

P, Q : process parameters and QoIs of all runs (copied from the extract written by extract_ddacs.py)
cc_*, cv_* : OP10 element-centroid coordinates at the end of OP10 (xyz; DDACS "node_displacement" stores current positions) and final/initial shell-thickness
             ratio (r) of the two runs shown in Fig. 10(a,b): 500 kN, t0 = 0.98 mm, mu = 0.12,
             concave (index 186865) and convex (index 390013).
"""
import os, sys, h5py, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src, ext = sys.argv[1], sys.argv[2]
E = np.load(ext, allow_pickle=True)
out = dict(P=E["P"], Q=E["Q"])
for nm, run in (("cc", 186865), ("cv", 390013)):
    f = h5py.File(os.path.join(src, "%d.h5" % run), "r"); b = f["OP10/blank"]
    X = b["node_displacement"][-1]; conn = b["element_shell_node_indexes"][:]
    out[nm + "_xyz"] = X[conn].mean(1)
    out[nm + "_r"] = b["element_shell_thickness"][-1] / float(f.attrs["sheet_metal_thickness"])
np.savez_compressed(os.path.join(HERE, "fig_small.npz"), **out)
print({k: v.shape for k, v in out.items()})
