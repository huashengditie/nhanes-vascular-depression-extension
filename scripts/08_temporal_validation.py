"""Step 08 - temporal validation: train 2011-2014, test 2015-2018. [reconstructed]

replication: hyper-parameters are the modal values of the nested CV on ALL four cycles, the
  reduced feature set comes from the SHAP ranking on ALL four cycles (step 07) and imputation
  values come from the full cohort - so the 2015-2018 test cycles influenced all three.
corrected: imputation, hyper-parameter search (inner CV grid) and SHAP-based feature selection
  are all re-done using 2011-2014 only; the 2015-2018 cycles are touched once, for scoring.

Writes tables/table4_temporal_validation.csv and models/temporal_predictions.csv (test-cycle
predictions and training-cycle out-of-fold predictions, used by steps 09-10).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import json

import numpy as np
import pandas as pd
from _common import modal, parse, stratum_xy

from nhanes_vadep.modeling import cv_oof, fit_predict, full_params, inner_search
from nhanes_vadep.selection import select_features
from nhanes_vadep.survey import wauc, wauprc

cfg, name, s, out = parse(__doc__)
X, y, meta = stratum_xy(cfg, s)
w = meta.wt8yr.values
seed, impute = cfg["seed"], s["impute_within_folds"]
train = meta.sfx.isin(["G", "H"]).values
test = ~train
Xtr, ytr, wtr = X[train].reset_index(drop=True), y[train], w[train]
Xte, yte, wte = X[test].reset_index(drop=True), y[test], w[test]
print(f"[{name}] train 2011-2014 n={train.sum()} cases={ytr.sum()} | test 2015-2018 n={test.sum()} cases={yte.sum()}")

rows, preds = [], {"split": np.where(train, "train_oof", "test"), "SEQN": meta.SEQN.values,
                   "depressed": y, "wt8yr": w, "SDMVSTRA": meta.SDMVSTRA.values, "SDMVPSU": meta.SDMVPSU.values}
red_global = json.loads((out / "models" / "reduced_features.json").read_text())["features"]
for model in [cfg["reference_model"], cfg["secondary_model"]]:
    if s["temporal_uses_full_data_decisions"]:
        params = modal(out, model, cfg)
    else:
        g, _, _ = inner_search(model, cfg, Xtr, ytr, seed, impute)
        params = full_params(cfg, model, g)
    if s["temporal_uses_full_data_decisions"]:
        reduced = red_global
    else:
        xgb_params = params if model == "XGBoost" else full_params(cfg, "XGBoost", inner_search("XGBoost", cfg, Xtr, ytr, seed, impute)[0])
        reduced, _, _ = select_features(xgb_params, Xtr, ytr, wtr, cfg, seed, impute)
    for fs_name, cols in [(f"all {X.shape[1]} features", list(X.columns)), (f"reduced {len(reduced)} features", reduced)]:
        oof_tr = cv_oof(model, params, Xtr[cols], ytr, cfg["cv"]["fixed_eval_folds"], seed, impute)
        p_te = fit_predict(model, params, Xtr[cols], ytr, Xte[cols], seed, impute)
        internal, external = wauc(ytr, oof_tr, wtr), wauc(yte, p_te, wte)
        rows.append({"model": model, "feature_set": fs_name, "features": ";".join(cols) if len(cols) < 30 else "all",
                     "internal_2011_2014_AUROC_w": internal, "external_2015_2018_AUROC_w": external,
                     "external_AUPRC_w": wauprc(yte, p_te, wte), "drop": internal - external,
                     "params": json.dumps({k: v for k, v in params.items() if k in cfg["models"][model]["grid"]})})
        col = np.empty(len(y)); col[train] = oof_tr; col[test] = p_te
        preds[f"{model}|{fs_name}"] = col
        print(f"  {model} {fs_name}: internal {internal:.3f} external {external:.3f}", flush=True)
t4 = pd.DataFrame(rows)
t4.to_csv(out / "tables" / "table4_temporal_validation.csv", index=False)
pd.DataFrame(preds).to_csv(out / "models" / "temporal_predictions.csv", index=False)
print(t4.drop(columns=["features", "params"]).round(3).to_string(index=False))
