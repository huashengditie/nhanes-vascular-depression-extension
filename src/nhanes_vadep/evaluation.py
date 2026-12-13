"""Threshold metrics, calibration and decision-curve analysis, all survey-weighted. [reconstructed]"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logit


def threshold_metrics(y, p, w, thr) -> dict:
    """Weighted accuracy, sensitivity, specificity, precision and F1 at a cut-off. `thr` may be a
    scalar or a per-row array (fold-specific training-side thresholds)."""
    y = np.asarray(y).astype(int)
    w = np.asarray(w, dtype=float)
    pred = (np.asarray(p) >= np.asarray(thr)).astype(int)
    tp = w[(pred == 1) & (y == 1)].sum()
    tn = w[(pred == 0) & (y == 0)].sum()
    fp = w[(pred == 1) & (y == 0)].sum()
    fn = w[(pred == 0) & (y == 1)].sum()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    prec = tp / (tp + fp) if tp + fp > 0 else np.nan
    f1 = 2 * prec * sens / (prec + sens) if prec + sens > 0 else np.nan
    return {"Accuracy": (tp + tn) / w.sum(), "Sensitivity": sens, "Specificity": spec,
            "Precision": prec, "F1": f1}


def calibration(y, p, w) -> dict:
    """Weighted logistic recalibration: slope from logit(y) ~ a + b*logit(p); intercept is
    calibration-in-the-large, logit(y) ~ a + offset(logit(p)). Weights normalised to mean 1."""
    y = np.asarray(y).astype(float)
    lp = logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
    vw = np.asarray(w, dtype=float) / np.mean(w)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), var_weights=vw).fit()
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp,
                  var_weights=vw).fit()
    brier = float(np.average((np.asarray(p) - y) ** 2, weights=w))
    return {"slope": float(slope.params[1]), "intercept": float(citl.params[0]), "Brier": brier}


def net_benefit(y, p, w, thresholds) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    w = np.asarray(w, dtype=float)
    N = w.sum()
    prev = w[y == 1].sum() / N
    rows = []
    for t in thresholds:
        pred = np.asarray(p) >= t
        tp = w[pred & (y == 1)].sum() / N
        fp = w[pred & (y == 0)].sum() / N
        odds = t / (1 - t)
        rows.append({"threshold": round(float(t), 4), "model": tp - fp * odds,
                     "treat_all": prev - (1 - prev) * odds, "treat_none": 0.0})
    return pd.DataFrame(rows)


def calibration_curve_w(y, p, w, n_bins=10) -> pd.DataFrame:
    """Weighted observed vs mean predicted risk by decile of predicted risk (for plotting)."""
    df = pd.DataFrame({"y": y, "p": p, "w": w})
    df["bin"] = pd.qcut(df.p.rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").apply(lambda x: pd.Series({
        "pred": np.average(x.p, weights=x.w), "obs": np.average(x.y, weights=x.w)}),
        include_groups=False)
    return g.reset_index()
