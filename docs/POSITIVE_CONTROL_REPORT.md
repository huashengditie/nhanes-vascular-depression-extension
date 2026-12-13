# Positive-control report: undiagnosed diabetes

*Analysis run 14 December 2026 under the protocol committed beforehand
(`docs/positive_control_protocol.md`, commit `dbf67b8`). Every number below is read from the
files named beside it.*

## Verdict

**The positive control fails two of the five pre-registered criteria (C3 and C4).** The failures
are informative, not a bug:

- **Discrimination works.** The frozen pipeline finds the known risk structure of undiagnosed
  diabetes: weighted AUROC 0.750, HDL cholesterol and adiposity at the top of the SHAP ranking. It
  beats the ADA risk score by 0.106 AUROC.
- **The block-increment test is weak.** It returns "no increment" for the laboratory block, even
  though the outcome's top predictor (HDL) is a laboratory measure.
- **Too few cases to train on.** The full model does not hold up on the later cycles. With only
  131 training cases the model overfits (external calibration slope 0.66).

The effect-recovery simulation answers the question the depression analysis left open. The
pipeline that reported "vascular block adds −0.002" would have detected a vascular composite with
odds ratio 1.4 per SD in **28%** of simulated datasets, and one with OR 1.6 in **62%**. The
depression null is therefore compatible with a real, moderate vascular effect.

## Cohort and shift

The analysis uses 4,995 NHANES 2011–2018 participants aged 60 or over, with a positive MEC weight,
a measured HbA1c and no diagnosed diabetes. Of them, 255 have HbA1c ≥ 6.5% (3.05% weighted) and
2,621 have HbA1c ≥ 5.7% (`outputs/positive_control/interim/cohort_flow.csv`). The protocol
estimate of 315 cases counted only DIQ010 and insulin. The approved definition also excludes
people taking diabetic pills.

The model used 51 predictors: the depression analysis's 55 minus `hba1c`, `glucose`, `dx_dm` and
`med_insulin`. The vascular-burden count was rebuilt without its HbA1c-defined component. The
preprocessing removed `sbp`, `sii` and `dx_htn` by VIF, as in the depression analysis.

**Shift.** The diabetes cohort differs clearly from the depression vascular stratum: a membership
model separates the two with weighted AUROC 0.786. The largest standardised differences are
vascular-burden count (−1.09, lower by construction), BP medication (−0.53) and high cholesterol
(−0.41). The two time periods are much closer (0.647), apart from sleep hours (SMD 0.43, where the
questionnaire changed). The weighted prevalence of undiagnosed diabetes fell from 3.36% in
2011–2014 to 2.76% in 2015–2018 (`outputs/positive_control/verification/shift_*.csv`).

## Pre-registered criteria

Primary analysis: corrected configuration (`outputs/positive_control/criteria.csv`).

| # | Criterion | Corrected | Met | Replication | Met |
|---|---|---|---|---|---|
| C1 | XGBoost weighted AUROC (nested CV) ≥ 0.70 | 0.750 (0.692–0.812) | yes | 0.750 (0.703–0.795) | yes |
| C2 | `bmi` or `waist` in SHAP top 5 | chol_hdl, race_eth_NHWhite, bmi, waist, albumin_serum | yes | same | yes |
| C3 | Laboratory-block increment CI excludes 0 | +0.004 (−0.021, +0.031) | **no** | +0.005 (−0.012, +0.024) | **no** |
| C4 | Temporal drop ≤ 0.03 (XGBoost, all features) | 0.064 (0.757 → 0.694) | **no** | 0.068 (0.763 → 0.695) | **no** |
| C5 | XGBoost − ADA AUROC ≥ −0.02 | +0.106 (+0.058, +0.168); ADA 0.644 | yes | +0.106 (+0.068, +0.146) | yes |

## What each result means

### C1, C2 and C5: the pipeline finds known signal

The AUROC of 0.750 is in line with the one published age-specific estimate (0.712 at age 60+ for
the broader HbA1c ≥ 5.7% outcome, Zafer 2026).

The SHAP ranking is clinically coherent. Low HDL cholesterol leads, followed by ethnicity (the
non-Hispanic white indicator, lower risk), BMI, waist and serum albumin.

The ADA score does poorly here (0.644) for an expected reason: every participant aged 60 or over
receives its maximum 3 age points. At its cut-off of 5 it flags 74% of the cohort, with
sensitivity 0.91 and specificity 0.27 (`table11_ada_benchmark.csv`). Bang's physical-activity item
was approximated by `phys_active` (protocol deviation, stated in advance).

### C3: the block-increment test misses a real laboratory signal

The laboratory block alone reaches AUROC 0.691, but added after demographic, lifestyle and
vascular features it changes AUROC by only +0.004 (`table7_ablation.csv`). Its information
overlaps with adiposity. The same pipeline does detect laboratory signal when a measure is added
in its own subsample (`table8_restricted_blocks.csv`, corrected):

- hs-CRP adds +0.031 (95% CI +0.012 to +0.053) in 2015–2018;
- fasting triglycerides and LDL add +0.014 (+0.0005 to +0.027) in the valid fasting subsample.

So, for an outcome where laboratory markers are known to matter, the sequential ablation reports a
null. **The depression analysis's "vascular and laboratory blocks add nothing" therefore cannot be
read as evidence of no association.** It means the blocks add nothing *detectable* beyond the
blocks entered before them.

### C4: too few training cases for the full model to hold up later

Trained on 2011–2014 (131 cases, 51 predictors), the full model loses 0.064 AUROC in 2015–2018.
Its external calibration slope is 0.66 with intercept −0.39 (`table5_calibration.csv`), the
signature of overfitting plus a fall in prevalence. The depression model had 239 training cases
and dropped only 0.012.

The two configurations differ on the reduced model, which illustrates audit item A3:
- In replication, where the feature set was chosen using all four cycles, the reduced model
  appears to transport almost perfectly (drop 0.015).
- In the corrected configuration, where selection uses 2011–2014 only, the drop is 0.062.

## Depression versus diabetes, same pipeline

Corrected configuration (`outputs/positive_control/depression_vs_diabetes.csv`).

| | Depression (PHQ-9 ≥ 10) | Undiagnosed diabetes (HbA1c ≥ 6.5%) |
|---|---|---|
| n / cases (weighted prevalence) | 4,725 / 490 (8.8%) | 4,995 / 255 (3.1%) |
| XGBoost weighted AUROC | 0.782 (0.754–0.814) | 0.750 (0.692–0.812) |
| Demographics only | 0.709 | 0.659 |
| + lifestyle | +0.075 | +0.088 |
| + vascular | +0.001 (−0.011, +0.014) | −0.001 (−0.027, +0.027) |
| + laboratory | −0.006 (−0.013, +0.002) | +0.004 (−0.021, +0.031) |
| SHAP top 5 | trouble_sleep, income_pir, sleep_hours, vb_count, age | chol_hdl, race_eth_NHWhite, bmi, waist, albumin_serum |
| Temporal drop / external calibration slope | 0.012 / 0.95 | 0.064 / 0.66 |

## Effect-recovery simulation (depression stratum)

This uses the corrected configuration, 50 replicates per odds ratio
(`outputs/corrected/tables/plasmode_detection.csv`). A detection is a vascular-increment 95% CI
that excludes 0.

| Odds ratio per SD of vascular composite | Detection rate | Mean increment (SD) |
|---|---|---|
| 1.0 (no effect) | 0.02 | −0.003 (0.004) |
| 1.2 | 0.04 | +0.002 (0.005) |
| 1.4 | 0.28 | +0.009 (0.007) |
| 1.6 | 0.62 | +0.018 (0.008) |

The false-positive rate is 2%, below the nominal 5%, so the test is conservative. No tested effect
size reached the 80% detection that defines the minimum detectable effect, which therefore lies
**above OR 1.6 per SD**. The observed depression increment (+0.001 corrected, −0.002 originally)
is what the simulation produces for odds ratios between 1.0 and 1.2. Larger effects remain
plausible because the test so often misses them.

## Implications for the vascular-depression conclusions

1. **Reword the main claim.** Write "the vascular block adds no *detectable* discrimination; the
   design could miss effects up to about OR 1.6 per SD". Do not write "the vascular signal is
   redundant with social position".
2. **Use better tests of added value.** Block-increment AUROC is a weak tool. Restricted-subsample
   additions found real laboratory signal for diabetes. Likelihood-based measures, or a continuous
   PHQ-9 outcome (NEXT_STEPS §5.3), are likely to be more sensitive.
3. **Transport claims need enough events.** With about 130 training cases, the transport claims
   should not be trusted. More cycles (NEXT_STEPS §2) would help both analyses.

## Departures from the protocol

- The cohort has 255 cases, not the ~315 estimated in the plan, because the approved
  "diagnosed" definition excludes users of diabetic pills.
- The VIF tie-break was made robust to floating-point error, which treats VIF > 10⁴ as infinite.
  Without it, this cohort would have dropped `pulse_pressure` instead of `sbp`. The re-run of the
  depression profile after this change reproduced all 44 previously published output tables
  exactly.
- `scripts/03b_shift_report.py` originally read the depression cohort from the depression run's
  files. The clean-environment run exposed this dependency, and the step now rebuilds that cohort
  itself. Its output is unchanged.
- No other departures.

## Reproducibility

The diabetes profile was re-run from scratch: a fresh virtual environment from
`requirements.txt`, a fresh CDC download and `run_pipeline.py --config-file
configs/positive_control_diabetes.yaml`. All 39 output tables were identical to the run reported
here. All 35 unit tests pass.
