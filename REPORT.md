# Methodological extension of the vascular-depression ML pipeline to NHANES 2011–2018

> **Status note (13 Dec 2026).** This is the original report of 10 December 2026, unchanged. The
> analysis code was later reconstructed and re-run. See REPRODUCIBILITY_REPORT.md for what
> reproduced, what did not, and the methodological corrections, including design-based CIs that are
> about 30% wider and the symptom-dimension result in NEXT_STEPS §1, which did not reproduce.

Zhang et al. (*BMC Medicine* 2025;23:448) trained six tree-ensemble classifiers on 602 hospital
participants from Wuhan, reduced a LightGBM model to eight features by SHAP ranking, and reported
AUROC 0.937 internally and 0.896 in an external cohort of 171. This extension asks a question the
original design cannot answer: **how much of that pipeline survives when the same architecture is
moved to a nationally representative population in which neither neuroimaging nor the serum
biomarkers are available, and in which the disorder is rare rather than artificially enriched?**

## 1. Cohort and phenotype

NHANES cycles 2011–2012 through 2017–2018, adults aged ≥60 with a complete PHQ-9 and a positive
MEC examination weight: **n = 6,674**, of whom 602 (9.0% unweighted, 7.4% survey-weighted) screened
positive at PHQ-9 ≥ 10.

The original VaDep case definition requires MRI evidence (Fazekas white-matter-hyperintensity score,
lacune count). NHANES has no neuroimaging, so vascular burden was reconstructed from six clinical
components — stroke; coronary disease/MI/angina/heart failure; hypertension (diagnosis, medication,
or measured ≥140/90); diabetes (diagnosis, insulin, or HbA1c ≥ 6.5%); chronic kidney disease
(eGFR < 60 by CKD-EPI 2021, ACR ≥ 30, or self-report); and dyslipidaemia. The **primary analytic
stratum** is participants carrying ≥ 2 components (**n = 4,725; 490 cases; 8.8% weighted
prevalence**), with cases contrasted against non-depressed participants of comparable vascular
burden — the closest available analogue of the paper's VaDep-versus-vascular-control design.

Preprocessing followed the original: questionnaire skip patterns resolved, features with > 20%
missingness dropped, median/mode imputation, one-hot encoding, and a VIF > 10 collinearity screen
(which removed systolic BP — the exact sum of the retained diastolic and pulse-pressure terms —
plus the systemic immune-inflammation index and the hypertension diagnosis flag). **55 features**
entered the models. Standardisation was omitted because it is invariant for the split-based
learners used here, and raw units keep the SHAP values interpretable.

Cases differed from vascular-burden-matched controls in the expected direction: stroke history
17.2% vs 9.2%, heart failure 18.0% vs 8.8%, self-reported kidney disease 18.8% vs 7.0%, and
income-to-poverty ratio 2.0 vs 2.9 (all survey-weighted; [Table 1](tables/table1_cohort_characteristics.csv)).

## 2. What was extended, and why

| # | Extension | Rationale |
|---|-----------|-----------|
| 1 | Complex-survey-aware evaluation: weighted AUROC/AUPRC and bootstrap CIs resampling PSUs within strata | The original is an unweighted clinic sample; population inference needs the design |
| 2 | Nested 5 × 3 cross-validation replacing a single 80/20 split with grid search | Removes the optimism of selecting hyperparameters and reporting on overlapping data |
| 3 | Temporal external validation (train 2011–2014, test 2015–2018) | A genuine held-out analogue of the paper's independent cohort |
| 4 | Calibration and decision-curve analysis at true prevalence | Neither was reported originally; a model trained at 39% prevalence says little about use at 9% |
| 5 | Nested feature-block ablation | Isolates how much discrimination the unavailable biomarker block was carrying |
| 6 | Case-definition sensitivity | Tests whether vascular stratification changes what the model learns |

## 3. Results

**Model comparison** ([Table 2](tables/table2_model_performance.csv)). XGBoost led with weighted
AUROC **0.772 (95% CI 0.752–0.795)**, LightGBM 0.769, Bagging 0.766, AdaBoost 0.743, Extra Trees
0.703, Random Forest 0.679. XGBoost was statistically indistinguishable from LightGBM
(DeLong p = 0.55; design-based paired bootstrap p = 0.49) and from Bagging, and superior to the
other three ([Table 3](tables/table3_delong.csv)). Discrimination is therefore
**~0.17 AUROC below the original study's internal estimate**.

**Feature reduction reproduces the original's structure but not its content.** SHAP ranking followed
by sequential forward selection reached a plateau at **eight features (weighted AUROC 0.775)**,
matching the full 55-feature model (0.769) — the same compression the paper reported. The retained
features, however, are sleep complaint, income-to-poverty ratio, sleep duration, vascular burden
count, age, two education levels, and marital status. Vascular burden enters at rank 4; no
laboratory analyte enters the top eight.

![SHAP ranking and sequential feature reduction](figures/fig1_shap_reduction.png)

**Temporal transport is essentially lossless** ([Table 4](tables/table4_temporal_validation.csv)).
Trained on 2011–2014 and applied to 2015–2018, XGBoost scored 0.763 externally against 0.759
internally (drop −0.003); the 8-feature model dropped 0.019. The original study lost 0.041 moving to
its external cohort.

**Calibration holds without correction, and net benefit is positive.** Transported predictions had
calibration slope 0.98–1.29 and intercept ≈ 0 ([Table 5](tables/table5_calibration.csv));
isotonic recalibration fitted on the training cycles slightly *degraded* both slope and
discrimination, so it was not adopted. Decision-curve analysis gives net benefit above screen-everyone from a threshold probability of
0.04 upward (the two strategies are within 0.002 of each other below that, and screen-everyone is
marginally ahead at 0.03) and above screen-no-one up to 0.42, beyond which the model classifies
no one and the two coincide.

![Calibration and decision curve in the held-out cycles](figures/fig2_calibration_dca.png)

**The vascular and laboratory blocks contribute nothing** ([Table 7](tables/table7_ablation.csv),
[Table 7b](tables/table7b_leave_one_block_out.csv)). Demographics alone reach 0.704; adding
lifestyle rises to 0.781; adding the 15-feature vascular block changes it by **−0.002**, and the
16-feature laboratory block by a further **−0.001**. Leave-one-block-out agrees: removing the
vascular block costs −0.002 and the laboratory block 0.001, while removing lifestyle costs 0.063 and
demographics 0.039. The blocks are not uninformative in isolation (vascular alone 0.606, laboratory
alone 0.610) — they are redundant with demography.

The three blocks excluded by the missingness rule behave the same way in their own subsamples
([Table 8](tables/table8_restricted_blocks.csv)): **hs-CRP adds 0.000** (2015–2018, n = 2,366),
the cognitive battery adds 0.004 (2011–2014, n = 2,005), fasting lipids add 0.006.

**Case definition is immaterial** ([Table 9](tables/table9_case_definition.csv)). Refitting on
all 6,674 adults ≥ 60 gave 0.777 against 0.778 in the vascular stratum, with SHAP rank concordance
Spearman ρ = 0.898. Stratifying on vascular burden does not change what the model learns.

## 4. Interpretation

Three findings bear on the original work.

1. **The architecture transports; the performance does not.** The six-algorithm comparison, the
   gradient-boosting winner, and the eight-feature SHAP compression all reproduce. AUROC falls from
   0.937 to 0.772. Part of that gap is case-mix — a hospital case-control series at 39% prevalence
   against a household survey at 9% — and part is the absent predictors.
2. **In NHANES, the vascular signal is redundant with social position.** Every vascular and
   inflammatory feature NHANES offers, including hs-CRP, is absorbed by demographics and lifestyle.
   This does not refute the vascular-depression hypothesis: it shows that the hypothesis cannot be
   tested with clinical surrogates, and that the original model's performance most plausibly rested
   on the imaging and neurotrophic/inflammatory measurements (WMH score, VEGF, BDNF, IL-6, TNF-α,
   serotonin) that no population survey carries.
3. **A model can be well-calibrated and clinically useful while being biologically uninformative.**
   The 8-feature model transports with stable calibration and positive net benefit, yet its content
   is sleep complaint, poverty and education — a case-finding tool, not a mechanistic one.

## 5. Limitations

- **No neuroimaging.** Without WMH burden and lacune counts this is not vascular depression as the
  original defines it; it is depression within a clinically vascular stratum.
- **Criterion contamination.** The top feature, "ever told a doctor of trouble sleeping", overlaps
  PHQ-9 item 3. Removing both sleep variables lowers weighted AUROC from 0.778 to 0.718, so sleep
  carries real but partly circular signal. Vascular and laboratory blocks remain non-contributory
  in that variant.
- **PHQ-9 ≥ 10 is a screening threshold, not a diagnosis**, and NHANES is cross-sectional, so
  "diagnosis" here means concurrent detection.
- **Self-reported vascular history** is subject to recall and diagnostic-access bias, which would
  bias the vascular block toward the null.
- **Sleep duration changed instrument** between cycles (SLD010H → SLD012); a minor harmonisation.
- Hyperparameters were fixed at modal nested-CV values for the SHAP, ablation and transport
  analyses, and the SHAP ranking used for forward selection was computed on the full stratum, which
  mildly favours the reduced model — the temporal validation is the unbiased check.
- Assumption diagnostics beyond calibration were not assessed.

## 6. Reproducing

Analytic dataset: [nhanes_vadep_analytic.csv](data/nhanes_vadep_analytic.csv) —
6,674 rows, 55 modelling features plus SEQN, cycle, PHQ-9 total, outcome flag, vascular stratum,
and the design variables (WTMEC2YR, 8-year weight, SDMVSTRA, SDMVPSU). Source files are NHANES
public-use XPT releases from CDC/NCHS.

*Research output, not clinical guidance. PHQ-9 screening results and any individual's depression
risk must be interpreted by a qualified clinician with the full patient context.*
