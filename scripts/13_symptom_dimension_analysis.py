"""Step 13 - PHQ-9 symptom-dimension analysis. [reconstructed]

Documented (NEXT_STEPS_PROPOSAL_bilingual.md section 1): apathy/anergia = items 1, 4, 7, 8;
affective = items 2, 6, 9; item 3 (sleep) and item 5 (appetite) excluded; both targets 'set to
identical prevalence'; sleep features removed from the predictors in every arm; endpoint = AUROC
increment of the vascular + laboratory blocks over demographic + lifestyle, and the difference
between dimensions.
Reconstructed: 'identical prevalence' is implemented by labelling as cases the N participants with
the highest dimension score, N = number of PHQ-9 >= 10 cases in the stratum, ties broken by a
seeded random draw. CIs and the between-dimension p-value come from the design-based bootstrap.
Writes tables/table10_symptom_dimension_test.csv and tables/table10b_dimension_difference.csv.

Added in the reconstruction (table10c): because the target labels depend on how ties at the
prevalence cut are broken, the increments are recomputed for 20 tie-break seeds and for a
cut-off definition (score >= the integer cut-off whose prevalence is closest to the PHQ-9 >= 10
prevalence), to show how stable the dimension contrast is.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
import numpy as np
import pandas as pd
from _common import increment_ci, modal, parse

from nhanes_vadep.data import load_analytic, load_cohort, load_features
from nhanes_vadep.modeling import cv_oof
from nhanes_vadep.survey import paired_boot_p, percentile_ci, wauc

cfg, name, s, out = parse(__doc__)
feats = load_features(cfg)
params = modal(out, "XGBoost", cfg)
k, seed, impute = cfg["cv"]["fixed_eval_folds"], cfg["seed"], s["impute_within_folds"]
an = load_analytic(cfg, imputed=not impute)
items = load_cohort(cfg)[["SEQN"] + [f"DPQ0{i}0" for i in range(1, 10)]]
if cfg["outcome"]["profile"] != "depression":
    print("step 13 applies to the PHQ-9 depression profile only; skipped"); sys.exit(0)
st = an[an.vascular_stratum == 1].merge(items, on="SEQN", how="left").reset_index(drop=True)
w = st.wt8yr.values
n_cases = int(st.depressed.sum())
rng = np.random.default_rng(cfg["seed"])


def top_n(score):
    order = np.lexsort((rng.random(len(score)), -score.values))
    lab = np.zeros(len(score), int); lab[order[:n_cases]] = 1
    return lab


targets = {d: top_n(st[cols].sum(axis=1)) for d, cols in cfg["symptom_dimensions"].items()}
targets["PHQ-9>=10 (original target)"] = st.depressed.astype(int).values
sleep = cfg["feature_blocks"]["sleep"]
base = [f for b in ["demographic", "lifestyle"] for f in cfg["feature_blocks"][b] if f not in sleep]
full = base + cfg["feature_blocks"]["vascular"] + cfg["feature_blocks"]["laboratory"]
rows, diffs = [], {}
for t, y in targets.items():
    p0 = cv_oof("XGBoost", params, st[base], y, k, seed, impute)
    p1 = cv_oof("XGBoost", params, st[full], y, k, seed, impute)
    inc, lo, hi, pv, d = increment_ci(cfg, s, st, y, w, p0, p1)
    diffs[t] = d
    rows.append({"target": t, "cases": int(y.sum()), "AUROC_base": wauc(y, p0, w), "AUROC_plus_vasc_lab": wauc(y, p1, w),
                 "increment": inc, "inc_CI_low": lo, "inc_CI_high": hi, "inc_p": pv})
    print(f"  {t}: increment {inc:+.4f} ({lo:+.4f}, {hi:+.4f})", flush=True)
t10 = pd.DataFrame(rows); t10.to_csv(out / "tables" / "table10_symptom_dimension_test.csv", index=False)
a, b = list(cfg["symptom_dimensions"])
dd = diffs[a] - diffs[b]   # same bootstrap replicates (same seed) -> paired difference
lo, hi = percentile_ci(dd, cfg["bootstrap"]["ci_level"])
t10b = pd.DataFrame([{"comparison": f"{a} - {b}", "difference": rows[0]["increment"] - rows[1]["increment"],
                      "CI_low": lo, "CI_high": hi, "p": paired_boot_p(dd)}])
t10b.to_csv(out / "tables" / "table10b_dimension_difference.csv", index=False)
print(t10.round(4).to_string(index=False)); print(t10b.round(4).to_string(index=False))

# --- label-construction sensitivity (table10c) ---------------------------------------------
def increments(lab_fn):
    res = {}
    for d, cols in cfg["symptom_dimensions"].items():
        y = lab_fn(st[cols].sum(axis=1))
        p0 = cv_oof("XGBoost", params, st[base], y, k, seed, impute)
        p1 = cv_oof("XGBoost", params, st[full], y, k, seed, impute)
        res[d] = wauc(y, p1, w) - wauc(y, p0, w)
        res[d + "_cases"] = int(y.sum())
    return res


rows = []
for tb in range(20):
    r_ = np.random.default_rng(1000 + tb)
    def lab(score, r_=r_):
        order = np.lexsort((r_.random(len(score)), -score.values))
        out_ = np.zeros(len(score), int); out_[order[:n_cases]] = 1
        return out_
    rows.append({"labelling": f"top-N, tie-break seed {1000 + tb}", **increments(lab)})
prev = n_cases / len(st)
def cutoff(score):
    cands = range(1, int(score.max()) + 1)
    c = min(cands, key=lambda c: abs((score >= c).mean() - prev))
    return (score >= c).astype(int).values
rows.append({"labelling": "integer cut-off closest to PHQ-9>=10 prevalence", **increments(cutoff)})
t10c = pd.DataFrame(rows)
a, b = list(cfg["symptom_dimensions"])
t10c["difference"] = t10c[a] - t10c[b]
t10c.to_csv(out / "tables" / "table10c_label_sensitivity.csv", index=False)
tb = t10c[t10c.labelling.str.startswith("top-N")]
print(f"over 20 tie-break seeds: {a} increment {tb[a].min():+.4f} to {tb[a].max():+.4f}; "
      f"{b} {tb[b].min():+.4f} to {tb[b].max():+.4f}; {a} > {b} in {(tb.difference > 0).sum()}/20")
print(t10c.tail(1).round(4).to_string(index=False))
