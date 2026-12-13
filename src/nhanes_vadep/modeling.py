"""Model factory, nested cross-validation and fixed-hyper-parameter CV. [reconstructed]

Documented: six tree ensembles (XGBoost, LightGBM, Random Forest, Extra Trees, AdaBoost, Bagging)
under nested 5 x 3 cross-validation; survey weights used for evaluation, not training.
Not documented (reconstructed): hyper-parameter grids (configs/analysis_config.yaml), inner scoring
(unweighted ROC AUC), fold seeds, the CV used for downstream fixed-parameter analyses.
"""
from __future__ import annotations

import itertools
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              RandomForestClassifier)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .preprocess import FoldImputer
from .survey import wauc

warnings.filterwarnings("ignore", category=UserWarning)

MODEL_NAMES = ["XGBoost", "LightGBM", "RandomForest", "ExtraTrees", "AdaBoost", "Bagging"]
# parallel workers for the grid search; override with the NHANES_VADEP_JOBS environment variable
import os
N_JOBS = int(os.environ.get("NHANES_VADEP_JOBS", "-1"))


def make_estimator(name: str, params: dict, seed: int, n_jobs: int = 1):
    p = dict(params)
    if name == "XGBoost":
        return XGBClassifier(random_state=seed, n_jobs=n_jobs, tree_method="hist", **p)
    if name == "LightGBM":
        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, **p)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **p)
    if name == "ExtraTrees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs, **p)
    if name == "AdaBoost":
        return AdaBoostClassifier(random_state=seed, **p)
    if name == "Bagging":
        return BaggingClassifier(random_state=seed, n_jobs=n_jobs, **p)
    raise ValueError(name)


def grid(cfg: dict, name: str) -> list[dict]:
    g = cfg["models"][name]["grid"]
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[g[k] for k in keys])]


def full_params(cfg: dict, name: str, tuned: dict) -> dict:
    return {**cfg["models"][name]["fixed"], **tuned}


def build(name: str, params: dict, seed: int, impute: bool):
    est = make_estimator(name, params, seed)
    return Pipeline([("impute", FoldImputer()), ("model", est)]) if impute else est


def safe_names(X: pd.DataFrame) -> pd.DataFrame:
    """XGBoost/LightGBM reject '[', ']', '<' in feature names (e.g. 'education_<9th')."""
    X = pd.DataFrame(X).copy()
    X.columns = [str(c).replace("<", "lt").replace("[", "_").replace("]", "_") for c in X.columns]
    return X


def fit_model(name, params, Xtr, ytr, seed, impute, wtr=None):
    mdl = build(name, params, seed, impute)
    kw = {}
    if wtr is not None:
        key = "model__sample_weight" if impute else "sample_weight"
        kw[key] = np.asarray(wtr) / np.mean(wtr)
    mdl.fit(safe_names(Xtr), ytr, **kw)
    return mdl


def fit_predict(name, params, Xtr, ytr, Xte, seed, impute, wtr=None) -> np.ndarray:
    Xtr, Xte = safe_names(Xtr), safe_names(Xte)
    mdl = build(name, params, seed, impute)
    kw = {}
    if wtr is not None:
        key = "model__sample_weight" if impute else "sample_weight"
        kw[key] = np.asarray(wtr) / np.mean(wtr)
    mdl.fit(Xtr, ytr, **kw)
    return mdl.predict_proba(Xte)[:, 1]


def folds(y, k: int, seed: int):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def cv_oof(name, params, X, y, k, seed, impute, w=None) -> np.ndarray:
    """Out-of-fold predictions with fixed hyper-parameters."""
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    oof = np.zeros(len(y))
    for tr, te in folds(y, k, seed):
        oof[te] = fit_predict(name, params, X.iloc[tr], y[tr], X.iloc[te], seed, impute,
                              None if w is None else np.asarray(w)[tr])
    return oof


def youden(y, p, w=None) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p, sample_weight=w)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def inner_search(name, cfg, X, y, seed, impute, w=None) -> tuple[dict, float, np.ndarray]:
    """Grid search by inner k-fold CV (unweighted ROC AUC). Returns best tuned params, its inner CV
    AUROC and its inner out-of-fold predictions (used for training-side threshold selection)."""
    from joblib import Parallel, delayed
    k = cfg["cv"]["inner_folds"]
    gs = grid(cfg, name)
    oofs = Parallel(n_jobs=N_JOBS)(delayed(cv_oof)(name, full_params(cfg, name, g), X, y, k,
                                                  seed + 1, impute, w) for g in gs)
    scores = [wauc(y, o) for o in oofs]
    i = int(np.argmax(scores))
    return gs[i], scores[i], oofs[i]


def nested_cv(name, cfg, X, y, wt, seed, impute, threshold_rule, train_weights=None) -> dict:
    """Nested CV. Returns outer out-of-fold predictions, per-fold chosen params and, for
    threshold_rule == 'youden_on_training', a per-fold threshold chosen on inner OOF predictions."""
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    oof = np.zeros(len(y))
    thr_train = np.full(len(y), np.nan)
    chosen = []
    for f, (tr, te) in enumerate(folds(y, cfg["cv"]["outer_folds"], seed)):
        wtr = None if train_weights is None else np.asarray(train_weights)[tr]
        g, inner_auc, inner_oof = inner_search(name, cfg, X.iloc[tr], y[tr], seed, impute, wtr)
        params = full_params(cfg, name, g)
        oof[te] = fit_predict(name, params, X.iloc[tr], y[tr], X.iloc[te], seed, impute, wtr)
        if threshold_rule == "youden_on_training":
            thr_train[te] = youden(y[tr], inner_oof, np.asarray(wt)[tr])
        chosen.append({"fold": f, "inner_auroc": round(inner_auc, 4), **g})
        print(f"    {name} fold {f}: {g} inner AUROC {inner_auc:.3f}", flush=True)
    return {"oof": oof, "params": chosen, "threshold_train": thr_train}


def modal_params(chosen: list[dict]) -> dict:
    """Most frequent hyper-parameter combination across outer folds (documented: 'modal nested-CV
    values'); ties broken by the best mean inner AUROC."""
    keys = [k for k in chosen[0] if k not in ("fold", "inner_auroc")]
    combos = [json.dumps({k: c[k] for k in keys}, sort_keys=True) for c in chosen]
    counts = Counter(combos)
    top = max(counts.values())
    cands = [c for c, n in counts.items() if n == top]
    if len(cands) > 1:
        mean_auc = {c: np.mean([ch["inner_auroc"] for ch, cc in zip(chosen, combos) if cc == c])
                    for c in cands}
        cands = [max(cands, key=mean_auc.get)]
    return json.loads(cands[0])
