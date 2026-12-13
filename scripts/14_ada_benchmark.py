"""Step 14 - benchmark against the ADA diabetes risk score (Bang et al. 2009). [new, Dec 2026]

The published points (age, sex, family history, hypertension, obesity from BMI or waist,
physically active -1) are scored for every participant in the modelling population and compared
with the nested-CV XGBoost predictions of step 05 on the same people: weighted AUROC of each and
the paired difference with a design-based bootstrap CI (criterion C5 of the protocol).
Writes tables/table11_ada_benchmark.csv.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import numpy as np
import pandas as pd
from _common import boot, parse

from nhanes_vadep.data import load_cohort
from nhanes_vadep.outcomes import ada_risk_score
from nhanes_vadep.survey import bootstrap_stat, paired_boot_p, percentile_ci, wauc

cfg, name, s, out = parse(__doc__)
if cfg["outcome"]["profile"] != "undiagnosed_diabetes":
    print("step 14 applies to the undiagnosed-diabetes profile only; skipped"); sys.exit(0)
oof = pd.read_csv(out / "models" / "oof_nested.csv")
coh = load_cohort(cfg)
coh["ada_score"] = ada_risk_score(coh)
d = oof.merge(coh[["SEQN", "ada_score", "fam_hx_dm"]], on="SEQN", how="left")
assert len(d) == len(oof) and d.ada_score.notna().all()
y, w = d.label.values, d.wt8yr.values
preds = {"XGBoost (nested CV)": d.XGBoost.values, "ADA risk score": d.ada_score.values}
reps = bootstrap_stat(wauc, y, preds, w, boot(cfg, s, d))
rows = []
for k, p in preds.items():
    lo, hi = percentile_ci(reps[k], cfg["bootstrap"]["ci_level"])
    rows.append({"model": k, "AUROC_w": wauc(y, p, w), "CI_low": lo, "CI_high": hi})
diff = reps["XGBoost (nested CV)"] - reps["ADA risk score"]
lo, hi = percentile_ci(diff, cfg["bootstrap"]["ci_level"])
rows.append({"model": "difference (XGBoost - ADA)", "AUROC_w": rows[0]["AUROC_w"] - rows[1]["AUROC_w"],
             "CI_low": lo, "CI_high": hi, "p": paired_boot_p(diff)})
cut = d.ada_score >= 5
rows.append({"model": "ADA score >= 5: share flagged / sensitivity / specificity (weighted)",
             "AUROC_w": float(np.average(cut, weights=w)),
             "CI_low": float(np.average(cut[y == 1], weights=w[y == 1])),
             "CI_high": float(np.average(~cut[y == 0], weights=w[y == 0]))})
t = pd.DataFrame(rows)
t.to_csv(out / "tables" / "table11_ada_benchmark.csv", index=False)
print(t.round(4).to_string(index=False))
print(f"family history missing: {d.fam_hx_dm.isna().mean():.1%} (scored 0, as the questionnaire does)")
