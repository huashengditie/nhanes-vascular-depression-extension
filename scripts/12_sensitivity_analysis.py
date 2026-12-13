"""Step 12 - sensitivity analyses. [reconstructed]

  (a) restricted-cycle / laboratory sub-samples (table8): hs-CRP (2015-2018), cognition
      (2011-2014), fasting lipids (fasting sub-sample). AUROC with vs without the block, within the
      sub-sample. corrected: the fasting-lipid analysis uses the fasting sub-sample weight
      (WTSAF2YR / 4) instead of the MEC weight.
  (b) case definition (table9, table9b): vascular stratum vs all adults >= 60, SHAP rank concordance.
  (c) sleep-variable exclusion (table9c): drop trouble_sleep and sleep_hours (criterion
      contamination with PHQ-9 item 3), with block increments in that variant.
  (d) survey-weighted training (table9d): sample_weight = wt8yr in fitting, vs unweighted.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import numpy as np
import pandas as pd
from _common import increment_ci, modal, parse, stratum_xy
from scipy.stats import spearmanr

from nhanes_vadep.data import load_analytic, load_cohort, load_features
from nhanes_vadep.evaluation import calibration
from nhanes_vadep.modeling import cv_oof
from nhanes_vadep.selection import shap_importance
from nhanes_vadep.survey import wauc, wauprc

cfg, name, s, out = parse(__doc__)
feats = load_features(cfg)
params = modal(out, "XGBoost", cfg)
k, seed, impute = cfg["cv"]["fixed_eval_folds"], cfg["seed"], s["impute_within_folds"]
an = load_analytic(cfg, imputed=not impute)
coh = load_cohort(cfg)[["SEQN", "hscrp", "cerad_total", "cerad_recall", "animal_fluency", "dsst",
                        "chol_ldl", "triglycerides"]]
an = an.merge(coh, on="SEQN", how="left")
LAB, POP = cfg["outcome"]["label_column"], cfg["outcome"]["population_column"]
st = an[an[POP] == 1].reset_index(drop=True)
oof = lambda df, cols, wts=None, lab=LAB: cv_oof("XGBoost", params, df[cols], df[lab].astype(int).values, k, seed, impute, wts)

# (a) restricted blocks --------------------------------------------------------------------
restricted = {
    "hs-CRP (2015-2018 only)": (["hscrp"], st.sfx.isin(["I", "J"]) & st.hscrp.notna(), "wt8yr"),
    "cognition (2011-2014 only)": (["cerad_total", "cerad_recall", "animal_fluency", "dsst"],
                                   st.sfx.isin(["G", "H"]) & st[["cerad_total", "cerad_recall", "animal_fluency", "dsst"]].notna().all(axis=1), "wt8yr"),
    "fasting lipids (subsample)": (["chol_ldl", "triglycerides"],
                                   st[["chol_ldl", "triglycerides"]].notna().all(axis=1)
                                   & ((st.WTSAF8YR > 0) if s["fasting_weight_for_fasting_labs"] else True),
                                   "WTSAF8YR" if s["fasting_weight_for_fasting_labs"] else "wt8yr"),
}
# decomposition: same fasting-weight-eligible subsample, but MEC weight - separates the effect of the
# weight from the effect of dropping participants with a zero fasting weight
restricted["fasting lipids (WTSAF>0 subsample, MEC weight)"] = (
    ["chol_ldl", "triglycerides"], st[["chol_ldl", "triglycerides"]].notna().all(axis=1) & (st.WTSAF8YR > 0), "wt8yr")
rows = []
for lab, (extra, mask, wcol) in restricted.items():
    sub = st[mask].reset_index(drop=True)
    y, w = sub[LAB].astype(int).values, sub[wcol].values
    p0, p1 = oof(sub, feats), oof(sub, feats + extra)
    inc, lo, hi, pv, _ = increment_ci(cfg, s, sub, y, w, p0, p1)
    rows.append({"restricted_block": lab, "n": len(sub), "cases": int(y.sum()), "weight": wcol,
                 "AUROC_w_without": wauc(y, p0, w), "AUROC_w_with": wauc(y, p1, w), "increment": inc,
                 "inc_CI_low": lo, "inc_CI_high": hi})
t8 = pd.DataFrame(rows); t8.to_csv(out / "tables" / "table8_restricted_blocks.csv", index=False)
print(t8.round(4).to_string(index=False))

# (b) case definition -----------------------------------------------------------------------
DEFAULT_CASE_DEFS = [{"name": "vascular stratum (vb>=2)", "population": "vascular_stratum", "label": "depressed"},
                     {"name": "all adults >=60", "population": "all", "label": "depressed"}]
case_defs = cfg.get("sensitivity", {}).get("case_definitions", DEFAULT_CASE_DEFS)
rows, ranks = [], {}
for cd in case_defs:
    lab, df = cd["name"], (an if cd["population"] == "all" else an[an[cd["population"]] == 1].reset_index(drop=True))
    y, w = df[cd["label"]].astype(int).values, df.wt8yr.values
    p = oof(df, feats, lab=cd["label"])
    rows.append({"definition": lab, "n": len(df), "cases": int(y.sum()),
                 "weighted_prevalence": float(np.average(y, weights=w)), "AUROC_w": wauc(y, p, w),
                 "AUPRC_w": wauprc(y, p, w)})
    ranks[lab] = shap_importance(params, df[feats], y, seed, impute).rank(ascending=False, method="first")
t9 = pd.DataFrame(rows); t9.to_csv(out / "tables" / "table9_case_definition.csv", index=False)
rk = pd.DataFrame(ranks).sort_values(case_defs[0]["name"])
rho = spearmanr(rk.iloc[:, 0], rk.iloc[:, 1]).statistic
rk.columns = cfg.get("sensitivity", {}).get("rank_columns", ["vascular_stratum_rank", "all_elderly_rank"])
rk.astype(int).to_csv(out / "tables" / "table9b_shap_rank_comparison.csv", index_label="feature")
print(t9.round(4).to_string(index=False)); print(f"SHAP rank Spearman rho (all {len(feats)} features) = {rho:.3f}")

# (c) sleep exclusion -----------------------------------------------------------------------
y, w = st[LAB].astype(int).values, st.wt8yr.values
sleep = cfg["feature_blocks"]["sleep"]
nosleep = [f for f in feats if f not in sleep]
p_all, p_ns = oof(st, feats), oof(st, nosleep)
blocks = {b: [f for f in cfg["feature_blocks"][b] if f not in sleep and f in feats] for b in ["demographic", "lifestyle", "vascular", "laboratory"]}
base = blocks["demographic"] + blocks["lifestyle"]
p_base, p_vasc = oof(st, base), oof(st, base + blocks["vascular"])
rows = [{"variant": "all features", "n_features": len(feats), "AUROC_w": wauc(y, p_all, w)},
        {"variant": "sleep variables removed", "n_features": len(nosleep), "AUROC_w": wauc(y, p_ns, w)}]
for lab, a, b in [("  +vascular over demographic+lifestyle (no sleep)", p_base, p_vasc),
                  ("  +laboratory over the above (no sleep)", p_vasc, p_ns)]:
    inc, lo, hi, pv, _ = increment_ci(cfg, s, st, y, w, a, b)
    rows.append({"variant": lab, "n_features": None, "AUROC_w": wauc(y, b, w), "increment": inc,
                 "inc_CI_low": lo, "inc_CI_high": hi})
t9c = pd.DataFrame(rows); t9c.to_csv(out / "tables" / "table9c_sleep_exclusion.csv", index=False)
print(t9c.round(4).to_string(index=False))

# (d) weighted training -----------------------------------------------------------------------
rows = []
for lab, wts in [("unweighted training", None), ("survey-weighted training", w)]:
    p = oof(st, feats, wts)
    rows.append({"training": lab, "AUROC_w": wauc(y, p, w), "AUPRC_w": wauprc(y, p, w),
                 **{f"cv_{k_}": v for k_, v in calibration(y, p, w).items()}})
t9d = pd.DataFrame(rows); t9d.to_csv(out / "tables" / "table9d_weighted_training.csv", index=False)
print(t9d.round(4).to_string(index=False))
