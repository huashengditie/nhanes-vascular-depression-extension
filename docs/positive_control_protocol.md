# Positive-control protocol: undiagnosed diabetes

*Written and committed on 14 December 2026, before any model was run on this outcome. The plan was
approved by the project owner on the same day. Results go in `docs/POSITIVE_CONTROL_REPORT.md`; any
departure from this protocol is reported there as a departure.*

## Purpose

The depression analysis found that the vascular and laboratory feature blocks add no
discrimination. This leaves two explanations:

1. the pipeline cannot detect signal that is there;
2. PHQ-9 ≥ 10 is a poor stand-in for vascular depression.

This protocol tests (1). It runs the **same, frozen pipeline** on an outcome that NHANES measures
directly and whose risk factors are known. It also estimates the smallest vascular effect the
depression pipeline could have detected. It does not test (2).

## Outcome profile (`configs/positive_control_diabetes.yaml`)

- **Cohort.** NHANES 2011–2018 participants aged ≥ 60 with a positive MEC weight and a measured
  HbA1c, and **without** diagnosed diabetes. Diagnosed means DIQ010 = 1, insulin (DIQ050 = 1) or
  diabetic pills (DIQ070 = 1). Borderline (DIQ010 = 3) counts as undiagnosed.
- **Label.** HbA1c ≥ 6.5%. The secondary label is HbA1c ≥ 5.7% (dysglycaemia).
- **Predictors.** The depression analysis's candidate set minus the variables that define or encode
  the label: `hba1c`, `glucose`, `dx_dm`, `med_insulin`. The vascular-burden count is rebuilt
  without its HbA1c-defined diabetes component. `scripts/04_preprocess.py` stops with an error if
  any excluded variable reaches the feature list.
- **Frozen settings.** Hyper-parameter grids, seeds, folds, missingness rule, imputation, VIF
  screen, bootstrap and both analysis configurations are inherited unchanged from
  `configs/analysis_config.yaml`.

## Primary analysis and success criteria

Pass/fail is judged on the **corrected** configuration: within-fold imputation and selection,
training-cycle-only temporal decisions, and a Rao–Wu bootstrap. The replication configuration is
reported alongside. The positive control **passes** only if all five criteria hold.

| # | Criterion | Source of the number |
|---|---|---|
| C1 | XGBoost survey-weighted AUROC under nested 5 × 3 CV ≥ 0.70 | `table2_model_performance.csv` |
| C2 | `bmi` or `waist` among the five highest mean-SHAP features | `shap_importance.csv` |
| C3 | Laboratory-block increment over demographic + lifestyle + vascular has a 95% CI excluding 0 | `table7_ablation.csv` |
| C4 | Temporal drop (internal 2011–14 minus external 2015–18 weighted AUROC, XGBoost, all features) ≤ 0.03 | `table4_temporal_validation.csv` |
| C5 | Weighted AUROC of the nested-CV XGBoost minus that of the ADA risk score (Bang 2009 points) ≥ −0.02 | `table11_ada_benchmark.csv` |

Thresholds come from the published benchmarks:
- Zafer 2026 reported AUROC 0.712 at age ≥ 60 for HbA1c ≥ 5.7%.
- De Silva 2021 found machine-learning models level with the ADA test.

## Effect-recovery simulation (plasmode)

This simulation runs on the **depression** vascular stratum (n = 4,725), with its real predictors.

1. Fit a logistic model for PHQ-9 ≥ 10 on the demographic and lifestyle features. This keeps
   realistic baseline structure.
2. Add a vascular-composite term: the standardised first principal component of the standardised
   vascular-block features. Use odds ratios per SD of 1.0, 1.2, 1.4 and 1.6.
3. Shift the intercept so that the expected prevalence stays at the observed 10.4% (unweighted).
4. Simulate 50 outcome vectors per odds ratio. For each, run step 11's comparison (demographic +
   lifestyle against + vascular) with the frozen XGBoost settings, 5-fold CV and the Rao–Wu
   bootstrap.

**Reported:** the share of replicates whose vascular increment CI excludes 0 (detection rate), and
the mean increment, per odds ratio. The **minimum detectable effect** is the smallest odds ratio
with detection ≥ 80%. OR = 1.0 gives the false-positive rate, which should be about 5%. No
pass/fail is attached to the simulation.

## Additional reporting

- A dataset-shift table (TRIPOD+AI item 20c) comparing the depression stratum with the diabetes
  cohort, and 2011–14 with 2015–18 within the diabetes cohort, with membership-model AUROCs
  (`scripts/03b_shift_report.py`).
- All other steps (calibration, decision curve, restricted subsamples, sensitivity analyses) are
  reported without pass/fail.
