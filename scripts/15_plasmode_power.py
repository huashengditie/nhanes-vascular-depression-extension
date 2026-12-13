"""Step 15 - effect-recovery (plasmode) simulation: what vascular effect could the depression
pipeline have detected? [new, Dec 2026; design pre-registered in docs/positive_control_protocol.md]

On the depression vascular stratum's REAL predictors:
  1. fit a logistic model for PHQ-9 >= 10 on the demographic + lifestyle features (baseline
     structure);
  2. add a vascular composite = standardised first principal component of the standardised
     vascular-block features, with odds ratio per SD of 1.0, 1.2, 1.4, 1.6;
  3. shift the intercept so the expected prevalence equals the observed one;
  4. simulate 50 outcome vectors per odds ratio and run step 11's comparison (demographic +
     lifestyle vs + vascular; frozen XGBoost settings, 5-fold CV, this configuration's bootstrap).
Reports the share of replicates whose increment CI excludes 0 (detection rate) and the mean
increment. Runs for the corrected configuration (Rao-Wu bootstrap) only.
Writes tables/plasmode_detection.csv and models/plasmode_replicates.csv.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import numpy as np
import pandas as pd
from _common import increment_ci, modal, parse, stratum_xy
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nhanes_vadep.modeling import N_JOBS, cv_oof
from nhanes_vadep.preprocess import FoldImputer

cfg, name, s, out = parse(__doc__)
if cfg["outcome"]["profile"] != "depression" or name != "corrected":
    print("step 15 runs for the depression profile, corrected configuration only; skipped"); sys.exit(0)
ORS, REPS = [1.0, 1.2, 1.4, 1.6], 50
X, y_obs, meta = stratum_xy(cfg, s)
w = meta.wt8yr.values
params = modal(out, "XGBoost", cfg)
k, seed, impute = cfg["cv"]["fixed_eval_folds"], cfg["seed"], s["impute_within_folds"]
B = {b: [f for f in cfg["feature_blocks"][b] if f in X.columns] for b in ["demographic", "lifestyle", "vascular"]}
base_cols = B["demographic"] + B["lifestyle"]
full_cols = base_cols + B["vascular"]
Xi = FoldImputer().fit(X).transform(X)          # data-generating model only; the CV re-imputes per fold
lr = LogisticRegression(max_iter=5000).fit(StandardScaler().fit_transform(Xi[base_cols]), y_obs)
lp0 = lr.decision_function(StandardScaler().fit_transform(Xi[base_cols]))
z = PCA(n_components=1).fit_transform(StandardScaler().fit_transform(Xi[B["vascular"]]))[:, 0]
z = (z - z.mean()) / z.std()
prev = y_obs.mean()
print(f"stratum n={len(y_obs)}, observed prevalence {prev:.3f}; composite from {len(B['vascular'])} vascular features")


def one(or_, r):
    beta = np.log(or_)
    c = brentq(lambda c: expit(lp0 + beta * z + c).mean() - prev, -20, 20)
    rng = np.random.default_rng(seed + 1000 * r + int(100 * or_))
    ys = rng.binomial(1, expit(lp0 + beta * z + c))
    p0 = cv_oof("XGBoost", params, X[base_cols], ys, k, seed, impute)
    p1 = cv_oof("XGBoost", params, X[full_cols], ys, k, seed, impute)
    inc, lo, hi, pv, _ = increment_ci(cfg, s, meta, ys, w, p0, p1)
    return {"odds_ratio_per_SD": or_, "replicate": r, "cases": int(ys.sum()), "increment": inc,
            "CI_low": lo, "CI_high": hi, "detected": bool(lo > 0)}


rows = Parallel(n_jobs=N_JOBS, prefer="threads")(delayed(one)(o, r) for o in ORS for r in range(REPS))  # threads: the closure is not picklable
reps = pd.DataFrame(rows)
reps.to_csv(out / "models" / "plasmode_replicates.csv", index=False)
summ = reps.groupby("odds_ratio_per_SD").agg(replicates=("detected", "size"), detection_rate=("detected", "mean"),
                                             mean_increment=("increment", "mean"), sd_increment=("increment", "std"),
                                             mean_cases=("cases", "mean")).reset_index()
mde = summ.loc[summ.detection_rate >= 0.8, "odds_ratio_per_SD"]
summ["minimum_detectable_OR_80pct"] = mde.min() if len(mde) else np.nan
summ.to_csv(out / "tables" / "plasmode_detection.csv", index=False)
print(summ.round(4).to_string(index=False))
