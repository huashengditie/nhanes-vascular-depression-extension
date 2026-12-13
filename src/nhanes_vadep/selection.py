"""SHAP importance and SHAP-ranked forward selection. [reconstructed]

The published sfs_curve.csv adds features one at a time in exact SHAP-rank order (k = 1..25), so
the 'sequential forward selection' is a ranked forward addition, not a greedy wrapper search.
The plateau rule that picks k is not documented; `plateau_k` (smallest k within a tolerance of the
curve maximum) reproduces k = 8 on the published curve with tolerance 0.01.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .modeling import cv_oof, fit_model, safe_names
from .preprocess import FoldImputer
from .survey import wauc


def shap_importance(params, X: pd.DataFrame, y, seed: int, impute: bool) -> pd.Series:
    """Mean |SHAP| of an XGBoost model fitted on (X, y). With impute=True the median/mode fill is
    fitted on X itself (which, inside a CV loop, is the training part only)."""
    Xi = FoldImputer().fit(X).transform(X) if impute else X
    mdl = fit_model("XGBoost", params, Xi, y, seed, impute=False)
    sv = shap.TreeExplainer(mdl).shap_values(safe_names(Xi))
    return pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)


def plateau_k(curve: pd.DataFrame, tol: float, col: str = "auroc_w") -> int:
    best = curve[col].max()
    return int(curve.loc[curve[col] >= best - tol, "k"].min())


def ranked_curve(params, X, y, w, ranking, kmax, folds, seed, impute) -> pd.DataFrame:
    rows = []
    for k in range(1, min(kmax, len(ranking)) + 1):
        cols = list(ranking[:k])
        oof = cv_oof("XGBoost", params, X[cols], y, folds, seed, impute)
        rows.append({"k": k, "features": ";".join(cols), "auroc_unw": wauc(y, oof),
                     "auroc_w": wauc(y, oof, w)})
    return pd.DataFrame(rows)


def select_features(params, X, y, w, cfg, seed, impute) -> tuple[list[str], pd.Series, pd.DataFrame]:
    """The full selection procedure on one data set: SHAP rank -> ranked curve -> plateau k."""
    imp = shap_importance(params, X, y, seed, impute)
    curve = ranked_curve(params, X, y, w, list(imp.index), cfg["sfs"]["max_features"],
                         cfg["cv"]["inner_folds"], seed + 7, impute)
    k = plateau_k(curve, cfg["sfs"]["plateau_tolerance"])
    return list(imp.index[:k]), imp, curve
