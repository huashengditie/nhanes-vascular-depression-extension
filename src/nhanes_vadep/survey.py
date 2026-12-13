"""Survey-weighted performance metrics and design-based bootstrap. [reconstructed]

Design: NHANES masked variance units. Strata (SDMVSTRA) are numbered uniquely across the four
cycles; PSUs (SDMVPSU = 1, 2) are NOT, so a PSU is identified by (stratum, PSU) -> `psu_id`.

Two bootstraps are provided:
  naive_psu : resample n_h PSUs with replacement within each stratum (what the original documents as
              'bootstrap resampling PSUs within strata'). With n_h = 2 PSUs per stratum this
              under-estimates the design variance by a factor (n_h - 1) / n_h = 1/2.
  rao_wu    : Rao-Wu (1988) rescaling bootstrap with m_h = n_h - 1, the standard correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def wauc(y, p, w=None) -> float:
    return float(roc_auc_score(y, p, sample_weight=w))


def wauprc(y, p, w=None) -> float:
    return float(average_precision_score(y, p, sample_weight=w))


def replicate_multipliers(strata, psu, method: str, n_boot: int, seed: int) -> np.ndarray:
    """Return an (n_boot, n_rows) array of weight multipliers."""
    strata = np.asarray(strata)
    psu = np.asarray(psu)
    rng = np.random.default_rng(seed)
    keys = pd.MultiIndex.from_arrays([strata, psu])
    uniq = keys.unique()
    psu_index = uniq.get_indexer(keys)
    s_of_psu = np.asarray(uniq.get_level_values(0))
    by_stratum = {s: np.flatnonzero(s_of_psu == s) for s in np.unique(s_of_psu)}
    mult_psu = np.zeros((n_boot, len(uniq)))
    for s, idx in by_stratum.items():
        n_h = len(idx)
        if method == "naive_psu":
            m_h, scale = n_h, 1.0
        elif method == "rao_wu":
            if n_h < 2:
                mult_psu[:, idx] = 1.0
                continue
            m_h, scale = n_h - 1, n_h / (n_h - 1)
        else:
            raise ValueError(method)
        draws = rng.integers(0, n_h, size=(n_boot, m_h))
        for b in range(n_boot):
            cnt = np.bincount(draws[b], minlength=n_h)
            mult_psu[b, idx] = cnt * scale
    return mult_psu[:, psu_index]


def bootstrap_stat(fn, y, preds: dict, w, mult: np.ndarray) -> pd.DataFrame:
    """Evaluate fn(y, p, w_b) for every prediction vector and replicate. Replicates in which a
    class is absent are skipped."""
    y = np.asarray(y)
    out = {k: [] for k in preds}
    for b in range(mult.shape[0]):
        wb = np.asarray(w) * mult[b]
        keep = wb > 0
        if len(np.unique(y[keep])) < 2:
            continue
        for k, p in preds.items():
            out[k].append(fn(y[keep], np.asarray(p)[keep], wb[keep]))
    return pd.DataFrame(out)


def percentile_ci(x, level=0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.nanquantile(x, a)), float(np.nanquantile(x, 1 - a))


def paired_boot_p(diff_reps) -> float:
    """Two-sided bootstrap p-value for H0: difference = 0 (percentile method)."""
    d = np.asarray(diff_reps)
    d = d[np.isfinite(d)]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1.0 / (len(d) + 1))))


# --------------------------------------------------------------------------------------------
# DeLong test for two correlated (paired) AUROCs, unweighted. Fast implementation following
# Sun & Xu (2014), IEEE Signal Processing Letters 21:1389.
# --------------------------------------------------------------------------------------------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_test(y, p1, p2) -> tuple[float, float, float]:
    """Return (auc1, auc2, two-sided p)."""
    y = np.asarray(y).astype(int)
    preds = np.vstack([p1, p2])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))
