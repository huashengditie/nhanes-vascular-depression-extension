# Reproducibility report

*Code recovery, independent re-execution and methodological audit of the NHANES 2011–2018
vascular-depression extension. Prepared 13 December 2026.*

## 0. Summary

- **No original analysis code could be recovered.** The release of 10 December 2026 contained
  outputs only. Its README says the work ran as interactive kernel sessions. **Every line of code
  in `scripts/`, `src/`, `run_pipeline.py` and `compare_results.py` is a reconstruction** from the
  documented methods and the published outputs.
- **The data pipeline is reproduced exactly.** Rebuilt from the CDC XPT files, the analytic dataset
  is identical to the published `data/nhanes_vadep_analytic.csv` in every cell: 6,674 rows × 62
  compared columns, 0 cells differing. It has the same 55 features, in the same order, and the same
  cohort: 6,674 adults, 4,725 in the vascular stratum, 490 cases, 8.8% weighted prevalence.
- **The modelling results are reproduced approximately, not exactly.** The hyper-parameter grids,
  seeds and fold assignments were never recorded. The headline conclusions hold:
  - gradient boosting leads;
  - discrimination is about 0.77–0.78;
  - transport to 2015–2018 is near-lossless;
  - the vascular and laboratory blocks add about nothing beyond demographics and lifestyle.

  Random Forest and Extra Trees are **not** reproduced (0.773 / 0.777 against the reported
  0.679 / 0.703), and neither is Bagging (0.732 against 0.766).
- **The PHQ-9 symptom-dimension finding is not reproduced.** The original reported that the
  vascular increment was larger, and excluded zero, for the *affective* dimension (+0.021). The
  reconstruction finds the larger increment for *apathy/anergia* (+0.025, 95% CI +0.008 to
  +0.040), the dimension the vascular-depression hypothesis predicts. A label-construction
  sensitivity check shows that how ties are broken when setting prevalence alone moves each
  increment by up to about 0.03. **Neither the original claim nor its reversal should be treated
  as a finding.**
- **The audit found ten methodological problems (section 4).** Four materially change a reported
  number or its uncertainty:
  1. The design-based CIs are about 30% too narrow.
  2. The reduced model's AUROC is optimistic by about 0.013.
  3. Temporal validation borrowed decisions from the test cycles.
  4. The fasting-lipid sensitivity analysis included 112 participants outside the fasting
     subsample. Without them, lipids add +0.021 (95% CI +0.006 to +0.036) rather than "nothing".

## 1. What was searched for, and what was found

| Source searched | Result |
|---|---|
| GitHub repository `huashengditie/nhanes-vascular-depression-extension` (1 commit, 10 Dec 2026) | Outputs, data, documents. **No code.** README states analyses ran in interactive kernels. |
| Previous Claude conversations (topic and date search) | Statements of purpose and CVs mention the project; **no conversation contains the analysis code or execution history**. |
| The local `python` folder on the author's Mac (all sub-folders, `*.py`, `*.ipynb`, `*.xpt`) | **Nothing NHANES-related** (only unrelated pandas test files). |
| Claude Science work folders (cloud and the Mac's VM) | Empty of prior runs. |
| Standalone Claude Science data folder (`~/.claude-science`) | **Not searched.** The automated permission system blocked access because the folder also holds sign-in tokens and keys. If the original kernel history survives anywhere, it is most likely there. |
| Downloaded NHANES XPT files, intermediate datasets, saved model configurations | None found. The published `data/download_log.csv` and `data/nhanes_vadep_analytic.csv` are the only intermediate artefacts. |

**Recovered original code: none. Reconstructed code: all of it.** Each module and script carries a
`[reconstructed]` tag. `configs/analysis_config.yaml` marks each setting `[documented]` (stated in
the original REPORT, WALKTHROUGH or README) or `[reconstructed]` (chosen now).

## 2. How the reconstruction was checked against the original

The published analytic dataset (imputed and encoded) was the strongest evidence available. Each
derived variable was rebuilt from the raw XPT files and compared with it on SEQN. Where the
documentation was silent, the comparison fixed the definition. Every such case is listed below, and
in each one the published file shows the original's choice.

| Variable | Documentation said | Reconstructed definition (verified against published file) |
|---|---|---|
| `med_bp` | "BP medication" | BPQ040A, *told to take* prescribed medication, not BPQ050A *taking now* |
| `med_chol` | "cholesterol medication" | BPQ090D, *told to take*; structural 0 when cholesterol never checked and BPQ080 = 2 |
| `phys_active` | — | Any vigorous or moderate work or recreational activity (PAQ605/620/650/665); walking or cycling (PAQ635) not counted; "don't know" counted as no |
| Dyslipidaemia component | "dyslipidaemia" | Told high cholesterol, told to take cholesterol medication, TC ≥ 240 mg/dL **or LDL ≥ 160 mg/dL** |
| Imputation population | "median/mode imputation" | Medians and modes of the **full cohort** (n = 6,674), not of training folds |
| VIF screen population | "VIF > 10" | **Full imputed cohort**. It removes exactly `sbp`, `sii`, `dx_htn`. On the vascular stratum `dx_htn` would be kept (VIF 6.8). |
| `current_drinker` | dropped for "> 20% missingness" | Could not be reproduced. The most plausible definition is 16.8% missing, so the documented exclusion is applied explicitly (`force_exclude`) |

Result (`outputs/verification/analytic_dataset_check.csv`): **6,674 of 6,674 rows matched,
feature list identical, 0 of 413,788 compared cells differ.** The data stage (scripts 01–04) is
therefore an exact reproduction. Everything after it depends on undocumented modelling settings.

## 3. Reported versus reproduced results

Two configurations were run from the same code (`--config replication` / `--config corrected`):

- **replication** re-implements the documented method, flaws included.
- **corrected** applies the fixes in section 4.

"Previously reported" values are read by `compare_results.py` from the original `tables/` and
`data/` files, which are kept unchanged. No result is typed into any analysis script.

Status rule, fixed before the comparison was run:

- Counts must be identical.
- AUROCs are "reproduced" if within ±0.005 and "approximately reproduced" if within ±0.020.
- Increments must also keep their sign.
- The last row checks the qualitative conclusion directly.

| Experiment | Previously reported | Reproduced (replication) | Difference | Explanation | Verification status |
|---|---|---|---|---|---|
| Total analytic cohort (n) | 6,674 | 6,674 | 0 | Same SEQNs | **Reproduced** |
| High vascular burden cohort (n) | 4,725 | 4,725 | 0 | Requires the LDL ≥ 160 rule | **Reproduced** |
| Screening-positive cases in stratum (n) | 490 | 490 | 0 | — | **Reproduced** |
| Weighted prevalence in stratum | 8.8% | 8.8% | 0.0 pp | — | **Reproduced** |
| XGBoost weighted AUROC (nested CV) | 0.772 | 0.781 | +0.009 | Grid and seed not recorded. The reconstructed grid favours shallow trees (depth 2, rate 0.03). | Approximately reproduced |
| LightGBM weighted AUROC (nested CV) | 0.769 | 0.780 | +0.011 | As above | Approximately reproduced |
| Bagging weighted AUROC | 0.766 | 0.732 | −0.034 | Base learner and settings not recorded | **Not reproduced** |
| AdaBoost weighted AUROC | 0.743 | 0.752 | +0.009 | — | Approximately reproduced |
| Extra Trees weighted AUROC | 0.703 | 0.777 | +0.074 | The reconstructed grid includes depth/leaf limits. The original values are consistent with unregularised deep trees, but that cannot be confirmed. | **Not reproduced** |
| Random Forest weighted AUROC | 0.679 | 0.773 | +0.094 | As above | **Not reproduced** |
| Top-8 SHAP features, CV AUROC | 0.775 | 0.782 | +0.008 | Same first six features in the same order (trouble_sleep, income_pir, sleep_hours, vb_count, age, education_CollegeGrad) | Approximately reproduced |
| Number of features selected | 8 | 7 | −1 | Plateau rule reconstructed (smallest k within 0.01 of the curve maximum) | Not reproduced (k = 8 in the corrected run) |
| Temporal XGBoost AUROC, 2015–2018, all features | 0.763 | 0.758 | −0.005 | — | **Reproduced** |
| Temporal XGBoost AUROC, 2015–2018, reduced | 0.754 | 0.745 | −0.009 | Reduced set has 7 features, not 8 | Approximately reproduced |
| Demographics-only AUROC | 0.704 | 0.708 | +0.004 | — | **Reproduced** |
| Demographics + lifestyle AUROC | 0.781 | 0.784 | +0.004 | — | **Reproduced** |
| Vascular-block increment | −0.002 | +0.000 (95% CI −0.009, +0.010) | +0.002 | Conclusion unchanged: no contribution | **Reproduced** |
| Laboratory-block increment | −0.001 | −0.004 (−0.009, −0.000) | −0.003 | Conclusion unchanged: no contribution | **Reproduced** |
| All adults ≥ 60 AUROC (case definition) | 0.777 | 0.778 | +0.001 | SHAP rank ρ = 0.938 (reported 0.898) | **Reproduced** |
| Sleep variables removed, AUROC | 0.718 | 0.723 | +0.005 | `table9c` | **Reproduced** |
| Affective dimension increment | +0.021 (+0.003, +0.039) | +0.008 (−0.006, +0.022) | −0.013 | The CI now includes zero | **Not reproduced** |
| Apathy/anergia dimension increment | +0.010 (−0.007, +0.030) | +0.025 (+0.008, +0.040) | +0.014 | The CI now excludes zero | **Not reproduced** |
| Dimension with the larger vascular increment | affective | apathy/anergia | — | Conclusion reversed. Fragile to labelling (section 5). | **Not reproduced** |

Notes on the table:

- The original CIs for the two dimensions come from `NEXT_STEPS_PROPOSAL_bilingual.md` and the
  sleep-exclusion value from REPORT.md. All other reported values come from the original CSVs.
- The automatic status rule labels the two dimension increments "approximately reproduced"
  (|difference| < 0.02, same sign). They are overridden to "not reproduced" here, because the
  rule misses that the conclusion drawn from them reverses.
- The machine-generated version of this table, with the corrected configuration alongside, is in
  `outputs/comparison/reproducibility_comparison.md`. The original numbers are preserved unchanged
  in `tables/`, `figures/` and `data/`. Reproduced numbers are in `outputs/replication/` and
  `outputs/corrected/`.

## 4. Methodological audit

Each item states what the original did (from documentation, or inferred from the published
outputs), the evidence, the correction, and its measured impact (replication → corrected).

**A1. Imputation was not confined to training folds. Confirmed; small impact.** Every imputed value
in the published dataset equals the full-cohort median or mode (for example, income_pir 2.04 and
egfr 78.72), so the held-out folds and the 2015–2018 test cycles contributed to the fill values.
*Correction:* median/mode fitted inside each training fold (`FoldImputer` in a pipeline). *Impact:*
XGBoost nested AUROC 0.7815 → 0.7824. This is negligible for discrimination, but it is a leak in
principle.

**A2. Feature selection used the whole stratum. Confirmed (documented as a limitation); moderate
impact.** SHAP ranking and the choice of k were made on all 4,725 participants and then scored by
CV on the same people. *Correction:* the whole selection procedure is repeated inside each outer
training fold (`sfs_nested_evaluation.csv`). *Impact:* the reduced model's AUROC falls from 0.780
(global selection, k = 8) to **0.769** (honest nested selection). k varied between 5 and 7 across
folds. trouble_sleep, income_pir, sleep_hours and age were selected in 5/5 folds and vb_count in
3/5.

**A3. The temporal test cycles influenced model choices. Confirmed; moderate impact.** The
2011–2014 → 2015–2018 validation used:

- hyper-parameters from the nested CV on all four cycles;
- the reduced feature set from the all-cycle SHAP ranking;
- all-cycle imputation values.

*Correction:* imputation, grid search and SHAP selection are all re-done on 2011–2014 only.
*Impact:* XGBoost (all features), external AUROC 0.758 → **0.748**; LightGBM 0.751 → 0.755; the
reduced set shrinks to 5 features (0.745 → 0.746). The original's "−0.003 drop" (0.759 internal,
0.763 external) is best read as "about 0.00–0.01". Transport remains close to lossless.

**A4. Survey weights for laboratory subsamples. Partly incorrect; large impact on one
sensitivity analysis.**

- The MEC examination weight (WTMEC2YR / 4) is the correct weight for the main analyses. PHQ-9 is
  administered in the MEC, and every main predictor comes from the MEC exam, the MEC interview or
  MEC laboratory tests on the full MEC sample (HbA1c, biochemistry, CBC, urine ACR, hs-CRP).
- Triglycerides and LDL come from the morning fasting subsample, which has its own weight
  (WTSAF2YR). The original fasting-lipid analysis (table 8) used the MEC weight. It also kept
  **112 participants whose fasting weight is zero**, meaning they had lipid values but are not part
  of the valid fasting sample.

*Correction:* restrict to WTSAF2YR > 0 and weight by WTSAF2YR / 4. *Impact:* the lipid increment
goes from +0.008 (95% CI −0.003, +0.019) to **+0.021 (+0.006, +0.036)**. A decomposition row
(same restricted subsample, MEC weight: +0.024 in replication, +0.021 in corrected) shows that **excluding the zero-weight participants,
not the choice of weight, drives the change.** This is one of several sensitivity analyses and
should be treated as a lead to replicate, not a finding.

A related, uncorrected issue: the dyslipidaemia component uses LDL, which exists only for the
fasting subsample. That component is therefore more sensitive for about 45% of the cohort. In the
stratum, it changes the classification of 12 people.

**A5. Strata and PSUs across cycles. Correct.** SDMVSTRA is unique across the four cycles (G
90–103, H 104–118, I 119–133, J 134–148; no stratum is shared). PSUs are identified as (stratum,
PSU) pairs, and 3 of the 59 strata have 3 PSUs. No correction was needed. The code builds an
explicit `psu_id` so that PSU numbers 1 and 2 are never pooled across strata.

**A6. Weights in training. Documented: evaluation only.** Survey-weighted training was tested as a
sensitivity analysis (`table9d`, 5-fold CV with fixed hyper-parameters). Weighted AUROC 0.782 → 0.766 and calibration slope 1.09 → 0.93.
Unweighted training is kept in both configurations. This is a legitimate design choice for
discrimination, now reported.

**A7. Sleep predictors and PHQ-9 item 3. Confirmed criterion contamination.** "Ever told a doctor
of trouble sleeping" ranks first by SHAP in every run and overlaps PHQ-9 item 3. Removing both sleep
variables lowers AUROC from 0.782 to 0.723 (corrected: 0.781 → 0.722). In the no-sleep variant, the
vascular block adds +0.012 (95% CI −0.001, +0.026; corrected −0.006, +0.031). That is a borderline
signal the original summarised as "non-contributory". A model meant to *detect* depression should
not use a symptom of the outcome. The sleep-free model is the more defensible primary analysis for
any future write-up.

**A8. Bootstrap CIs under-represent the design. Confirmed; large impact on uncertainty.** With 2
PSUs per stratum, resampling n_h PSUs with replacement (the "naive" PSU bootstrap) halves the
between-PSU variance. The original XGBoost CI width (0.752–0.795, width 0.043) matches the naive
method (replication width 0.041). *Correction:* Rao–Wu rescaling bootstrap (m_h = n_h − 1).
*Impact:* XGBoost CI 0.762–0.803 → **0.754–0.814** (width 0.041 → 0.060). XGBoost versus Random
Forest is no longer significant (design-bootstrap p 0.038 → 0.142). The DeLong p-values are
unweighted and ignore the design, so they should not be read as population inferences.

**A9. Thresholds chosen with test outcomes. Confirmed by inference; small-to-moderate impact.** The
reported thresholds (0.095–0.129 for five of the six models) and the balanced sensitivity and
specificity match a Youden
cut-off on the pooled out-of-fold predictions, which uses the outcomes being scored.
*Correction:* within each outer fold, the cut-off is chosen on inner out-of-fold predictions from
the training part only. *Impact (XGBoost):* sensitivity 0.795 → 0.757, specificity 0.638 → 0.628,
F1 0.287 → 0.270. Threshold-free metrics are unaffected.

**A10. Undocumented or unreproducible choices. Reported, not corrected:**

- **`current_drinker` exclusion.** It cannot be reproduced from any definition tried. It is applied
  explicitly to keep the documented 55-feature set.
- **`hx_cancer` in the "vascular" block.** It is required by the documented block size of 15.
- **The reconstructed XGBoost and LightGBM grids put the optimum at their lower edge** (depth 2 /
  4 leaves, learning rate 0.03). A wider grid could change absolute AUROCs slightly.
- **Medication variables mean "ever told to take" rather than "currently taking".**

## 5. Symptom-dimension result: why it is not reproduced

The documented method sets both dimension targets "to identical prevalence". With integer scores,
the participants at the cut-off are tied, so the labels depend on how those ties are broken, and
that was not recorded. `table10c_label_sensitivity.csv` repeats the analysis with 20 random
tie-breaks and with a plain integer cut-off.

| Labelling (replication) | Apathy/anergia increment | Affective increment |
|---|---|---|
| Seeded tie-break used in table 10 | +0.025 | +0.008 |
| Range over 20 tie-break seeds | −0.002 to +0.026 | −0.007 to +0.012 |
| Mean over 20 seeds | +0.014 | +0.004 |
| Integer cut-off nearest the PHQ-9 ≥ 10 prevalence | +0.013 | +0.013 |

Apathy/anergia had the larger increment in 18 of 20 tie-breaks, and the two were equal under the
integer cut-off. The original's +0.021 for the affective dimension lies at or beyond the top of
the reconstructed affective range. The between-dimension difference is not significant in any
configuration:

- original: p = 0.35;
- replication: +0.017 (−0.002, +0.036), p = 0.10;
- corrected: +0.012 (−0.017, +0.041), p = 0.47.

**Conclusion: the data do not support a dimension-specific vascular signal in either direction.**
The NEXT_STEPS document's claim that "label refinement recovers a statistically detectable vascular
contribution in the affective dimension" should be withdrawn, or restated as not robust.

## 6. What was executed, and what remains unverified

**Executed successfully, December 2026:**

- scripts 01–13 for both configurations, then `compare_results.py`;
- 22 unit tests;
- a clean-environment run (fresh virtual environment from `requirements.txt`, fresh CDC download,
  `python run_pipeline.py`). Its outcome is recorded in section 7.

**Not verified:**

- the original hyper-parameter grids, seeds and folds, and therefore exact AUROC values;
- the original Random Forest, Extra Trees and Bagging configurations;
- why `current_drinker` was excluded;
- the original symptom-dimension labelling;
- whether `~/.claude-science` still holds the original kernel history.

Library versions differ slightly from the originals: XGBoost 3.4.1 against 3.4.2, shap 0.54.1
against 0.51.0, pandas 3.0.5 against 3.1.2, NumPy 2.5.3 against 2.4.6.

## 7. Clean-environment execution

The repository was copied without `outputs/`, `data/raw/` or `.git` into an empty folder. A new
virtual environment was built there from `requirements.txt` (Python 3.13), and then:

- `python -m pytest` ran 22 tests, all of which passed;
- `python run_pipeline.py` downloaded all 80 XPT files from CDC and ran every step for both
  configurations, finishing in about 28 minutes on 2 CPU cores, package installation included.

All 40 output tables the two runs share are **identical** to the run reported above, with numeric
differences of at most 1e-9. The pipeline is therefore deterministic for a fixed seed and library
versions.
