"""Build a per-wafer table from the PHM 2016 CMP data (train, validation, test with released answers)."""
import glob, os, sys
import numpy as np, pandas as pd
D = os.environ.get("PHM16_DIR", os.path.expanduser("~/phm16_data/raw/repo/PHM-Data-Challenge-master/data/2016 PHM Data Challenge"))
rows = []
sets = [("training", D + "/2016 PHM DATA CHALLENGE CMP DATA SET/CMP-data/training", D + "/2016 PHM DATA CHALLENGE CMP DATA SET/CMP-training-removalrate.csv"),
        ("test", D + "/2016 PHM DATA CHALLENGE CMP DATA SET/CMP-data/test", D + "/PHM16TestValidationAnswers/PHM16TestValidationAnswers/orig_CMP-test-removalrate.csv"),
        ("validation", D + "/2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET/CMP-data/validation", D + "/PHM16TestValidationAnswers/PHM16TestValidationAnswers/orig_CMP-validation-removalrate.csv")]
U = ["USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE", "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET"]
P = ["PRESSURIZED_CHAMBER_PRESSURE", "MAIN_OUTER_AIR_BAG_PRESSURE", "CENTER_AIR_BAG_PRESSURE", "RETAINER_RING_PRESSURE", "RIPPLE_AIR_BAG_PRESSURE",
     "SLURRY_FLOW_LINE_A", "SLURRY_FLOW_LINE_B", "SLURRY_FLOW_LINE_C", "WAFER_ROTATION", "STAGE_ROTATION", "HEAD_ROTATION", "EDGE_AIR_BAG_PRESSURE", "DRESSING_WATER_STATUS"]
for name, folder, lab in sets:
    if not os.path.isdir(folder):
        print("missing", folder); continue
    y = pd.read_csv(lab)
    for f in sorted(glob.glob(folder + "/*.csv")):
        d = pd.read_csv(f)
        for (w, st), g in d.groupby(["WAFER_ID", "STAGE"]):
            r = dict(set=name, WAFER_ID=w, STAGE=st, MACHINE_ID=int(g.MACHINE_ID.iloc[0]), CHAMBER=float(g.CHAMBER.median()),
                     t_start=float(g.TIMESTAMP.min()), t_end=float(g.TIMESTAMP.max()), n_obs=len(g))
            for u in U: r[u] = float(g[u].min())
            for p in P:
                r[p + "_mean"] = float(g[p].mean()); r[p + "_max"] = float(g[p].max())
            rows.append(r)
    print(name, len(rows), flush=True)
T = pd.DataFrame(rows)
Y = []
for name, folder, lab in sets:
    y = pd.read_csv(lab); y["set"] = name; Y.append(y)
Y = pd.concat(Y)
T = T.merge(Y, on=["set", "WAFER_ID", "STAGE"], how="left")
T.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmp_wafers.csv"), index=False)
print(T.shape, T.AVG_REMOVAL_RATE.isna().sum())
