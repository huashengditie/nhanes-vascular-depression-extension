"""Step 07 - SHAP importance and SHAP-ranked sequential forward selection. [reconstructed]

replication: XGBoost (modal nested-CV hyper-parameters) is fitted on the WHOLE vascular stratum,
  features are ranked by mean |SHAP|, and the top-k curve is evaluated by 5-fold CV on the same
  data. The selection therefore sees every outcome it is later evaluated on (documented as a
  limitation in the original REPORT.md).
corrected: the same procedure is additionally evaluated honestly - SHAP ranking and the choice of k
  are repeated inside each outer training fold and the selected model is scored on the held-out
  fold. The global ranking is still reported (it is the model one would deploy).

Writes tables/shap_importance.csv, tables/sfs_curve.csv, models/reduced_features.json,
figures/fig1_shap_reduction.png and, for corrected, tables/sfs_nested_evaluation.csv.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import modal, parse, stratum_xy

from nhanes_vadep.modeling import cv_oof, fit_predict, folds
from nhanes_vadep.selection import plateau_k, ranked_curve, select_features, shap_importance
from nhanes_vadep.survey import wauc

cfg, name, s, out = parse(__doc__)
X, y, meta = stratum_xy(cfg, s)
w = meta.wt8yr.values
params = modal(out, "XGBoost", cfg)
seed, impute = cfg["seed"], s["impute_within_folds"]

imp = shap_importance(params, X, y, seed, impute)
imp.rename("mean_abs_shap").to_csv(out / "tables" / "shap_importance.csv", index_label="feature")
curve = ranked_curve(params, X, y, w, list(imp.index), cfg["sfs"]["max_features"],
                     cfg["cv"]["fixed_eval_folds"], seed, impute)
full = cv_oof("XGBoost", params, X, y, cfg["cv"]["fixed_eval_folds"], seed, impute)
curve.to_csv(out / "tables" / "sfs_curve.csv", index=False)
k = plateau_k(curve, cfg["sfs"]["plateau_tolerance"])
reduced = list(imp.index[:k])
summary = {"k": k, "features": reduced,
           "auroc_w_reduced_cv": float(curve.loc[curve.k == k, "auroc_w"].iloc[0]),
           "auroc_w_full_cv": wauc(y, full, w), "selection": "global (full stratum)"}
print(json.dumps(summary, indent=1))

if s["feature_selection_within_folds"]:
    oof = np.zeros(len(y)); chosen = []
    Xr = X.reset_index(drop=True)
    for f, (tr, te) in enumerate(folds(y, cfg["cv"]["outer_folds"], seed)):
        sel, _, _ = select_features(params, Xr.iloc[tr], y[tr], w[tr], cfg, seed, impute)
        oof[te] = fit_predict("XGBoost", params, Xr.iloc[tr][sel], y[tr], Xr.iloc[te][sel], seed, impute)
        chosen.append({"fold": f, "k": len(sel), "features": ";".join(sel)})
        print(f"  fold {f}: k={len(sel)} {sel}", flush=True)
    ne = pd.DataFrame(chosen)
    ne.to_csv(out / "tables" / "sfs_nested_evaluation.csv", index=False)
    freq = pd.Series(";".join(ne.features).split(";")).value_counts()
    summary.update({"auroc_w_selection_nested": wauc(y, oof, w), "auroc_unw_selection_nested": wauc(y, oof),
                    "k_per_fold": ne.k.tolist(), "selection_frequency": freq.to_dict()})
    pd.DataFrame({"SEQN": meta.SEQN, "reduced_nested": oof}).to_csv(out / "models" / "oof_reduced_nested.csv", index=False)
    print("nested-selection weighted AUROC:", round(summary["auroc_w_selection_nested"], 4))
(out / "models" / "reduced_features.json").write_text(json.dumps(summary, indent=2))

# Methods: fig1_shap_reduction.png
# 1. XGBoost with the modal nested-CV hyper-parameters fitted on the vascular stratum.
# 2. Left: mean absolute SHAP value of the 20 highest-ranked features.
# 3. Right: survey-weighted AUROC (5-fold CV) when the top-k SHAP-ranked features are used, k = 1..25.
# 4. Dashed line: weighted AUROC with all features; dotted line: the selected k (plateau rule).
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
top = imp.head(20)[::-1]
ax[0].barh(top.index, top.values, color="#4C72B0")
ax[0].set_xlabel("Mean |SHAP value|")
ax[0].set_title("SHAP importance (top 20)")
ax[1].plot(curve.k, curve.auroc_w, marker="o", color="#4C72B0", label="Top-k SHAP features")
ax[1].axhline(summary["auroc_w_full_cv"], ls="--", color="grey", label=f"All {X.shape[1]} features")
ax[1].axvline(k, ls=":", color="#C44E52", label=f"Selected k = {k}")
ax[1].set_xlabel("Number of features (k)")
ax[1].set_ylabel("Survey-weighted AUROC (5-fold CV)")
ax[1].set_title("SHAP-ranked forward selection")
ax[1].legend(frameon=False)
fig.suptitle(f"[{name}] SHAP ranking and feature reduction", fontsize=11)
fig.tight_layout()
fig.savefig(out / "figures" / "fig1_shap_reduction.png", dpi=150)
plt.close(fig)
