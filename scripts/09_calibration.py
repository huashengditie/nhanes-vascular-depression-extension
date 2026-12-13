"""Step 09 - calibration in the held-out 2015-2018 cycles, before and after isotonic recalibration.
[reconstructed]

Calibration slope and intercept (calibration-in-the-large) from survey-weighted logistic
recalibration; weighted Brier score. The isotonic map is fitted on the 2011-2014 out-of-fold
predictions only (documented: 'isotonic recalibration fitted on the training cycles').
Writes tables/table5_calibration.csv and models/temporal_predictions_calibrated.csv.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import pandas as pd
from _common import parse
from sklearn.isotonic import IsotonicRegression

from nhanes_vadep.evaluation import calibration
from nhanes_vadep.survey import wauc

cfg, name, s, out = parse(__doc__)
tp = pd.read_csv(out / "models" / "temporal_predictions.csv")
tr, te = tp[tp.split == "train_oof"], tp[tp.split == "test"]
rows, cal = [], te[["SEQN", "depressed", "wt8yr"]].copy()
for col in [c for c in tp.columns if "|" in c]:
    model, fs = col.split("|")
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
    iso.fit(tr[col], tr.depressed, sample_weight=tr.wt8yr)
    for label, p in [("uncalibrated", te[col].values), ("isotonic-recalibrated", iso.predict(te[col]))]:
        c = calibration(te.depressed, p, te.wt8yr)
        rows.append({"model": model, "feature_set": fs, "calibration": label, **c,
                     "AUROC_w": wauc(te.depressed, p, te.wt8yr)})
        cal[f"{col}|{label}"] = p
t5 = pd.DataFrame(rows)
t5.round(4).to_csv(out / "tables" / "table5_calibration.csv", index=False)
cal.to_csv(out / "models" / "temporal_predictions_calibrated.csv", index=False)
print(t5.round(3).to_string(index=False))
