"""Step 06 - six-algorithm comparison with survey-weighted metrics and design-based CIs. [reconstructed]

Reads outputs/<config>/models/oof_nested.csv. Writes outputs/<config>/tables/
table2_model_performance.csv and table3_delong.csv.

Threshold-dependent metrics: replication uses the weighted Youden cut-off of the pooled
out-of-fold predictions (i.e. chosen with the held-out outcomes); corrected uses, for each outer
fold, the weighted Youden cut-off of the inner out-of-fold predictions on the training part.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import numpy as np
import pandas as pd
from _common import parse

from nhanes_vadep.evaluation import threshold_metrics
from nhanes_vadep.modeling import MODEL_NAMES, youden
from nhanes_vadep.survey import (bootstrap_stat, delong_test, paired_boot_p, percentile_ci,
                                 replicate_multipliers, wauc, wauprc)

cfg, name, s, out = parse(__doc__)
oof = pd.read_csv(out / "models" / "oof_nested.csv")
models = [m for m in MODEL_NAMES if m in oof]
y, w = oof.depressed.values, oof.wt8yr.values
mult = replicate_multipliers(oof.SDMVSTRA, oof.SDMVPSU, s["bootstrap"], cfg["bootstrap"]["n_boot"], cfg["seed"])
reps = bootstrap_stat(wauc, y, {m: oof[m].values for m in models}, w, mult)
reps.to_csv(out / "models" / "bootstrap_auroc_nested.csv", index=False)

rows = []
for m in models:
    p = oof[m].values
    if s["threshold"] == "youden_on_test":
        thr = youden(y, p, w)
        thr_report = thr
    else:
        thr = oof[f"thr_train_{m}"].values
        thr_report = float(np.median(thr))
    lo, hi = percentile_ci(reps[m], cfg["bootstrap"]["ci_level"])
    tm = threshold_metrics(y, p, w, thr)
    rows.append({"model": m, "AUROC_unweighted": wauc(y, p), "AUROC_weighted": wauc(y, p, w),
                 "AUROC_CI_low": lo, "AUROC_CI_high": hi, "AUPRC_weighted": wauprc(y, p, w),
                 **tm, "threshold": thr_report})
t2 = pd.DataFrame(rows).sort_values("AUROC_weighted", ascending=False)
t2.round(4).to_csv(out / "tables" / "table2_model_performance.csv", index=False)
print(t2.round(3).to_string(index=False))

best = cfg["reference_model"]
rows = []
for m in models:
    if m == best:
        continue
    a1, a2, p_dl = delong_test(y, oof[best].values, oof[m].values)
    d = reps[best] - reps[m]
    lo, hi = percentile_ci(d, cfg["bootstrap"]["ci_level"])
    rows.append({"comparison": f"{best} vs {m}", "dAUROC_unweighted": a1 - a2, "p_DeLong": p_dl,
                 "dAUROC_weighted": wauc(y, oof[best], w) - wauc(y, oof[m], w),
                 "d_CI_low": lo, "d_CI_high": hi, "p_designboot": paired_boot_p(d)})
t3 = pd.DataFrame(rows)
t3.to_csv(out / "tables" / "table3_delong.csv", index=False)
print(t3.round(4).to_string(index=False))
