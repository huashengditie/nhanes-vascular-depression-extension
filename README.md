# NHANES 2011–2018 extension of an explainable vascular-depression ML pipeline

A methodological extension of Zhang et al., *BMC Medicine* 2025;23:448 —
"Identification and validation of an explainable machine learning model for vascular depression
diagnosis in the older adults: a multicenter cohort study", doi:10.1186/s12916-025-04283-9,
published under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) — transported
from a 602-participant hospital case-control series in Wuhan to the nationally representative NHANES
survey.

This repository contains **no material from that article**: no text, figures, tables or data. It
re-implements the published method on independent, public-domain data and cites the article's
reported results as facts. The article itself is not redistributed here and should not be added.

**Start with [REPORT.md](REPORT.md)** for the full methods and results, or
**[WALKTHROUGH_bilingual.md](WALKTHROUGH_bilingual.md)** for a stage-by-stage account in English
and 中文.

## Headline findings

| | Original (Zhang et al.) | This extension (NHANES) |
|---|---|---|
| Design | Hospital case-control, Wuhan | Household survey, complex design, weighted |
| n (training) | 602 | 4,725 (vascular stratum) |
| Case prevalence | 39% | 8.8% (survey-weighted) |
| Best algorithm | LightGBM | XGBoost (tied with LightGBM, p = 0.55) |
| Internal AUROC | 0.937 | 0.772 (95% CI 0.752–0.795) |
| External AUROC | 0.896 (−0.041) | 0.763 (−0.003, held-out 2015–2018 cycles) |
| Reduced model | 8 features | 8 features (AUROC 0.775) |

The central result is the feature-block ablation: after demographics and lifestyle, the 15-feature
vascular block changes weighted AUROC by **−0.002** and the 16-feature laboratory block by
**−0.001**. hs-CRP adds 0.000. Every vascular and inflammatory measure NHANES offers is redundant
with social position, which suggests the original model's discrimination rested on the neuroimaging
and neurotrophic/inflammatory assays (WMH score, VEGF, BDNF, IL-6, TNF-α, serotonin) that no
population survey carries.

A follow-up test (table10) split the PHQ-9 into pre-specified symptom dimensions with sleep features
removed from the predictors. The vascular-depression hypothesis predicts the vascular signal should
concentrate in the apathy/anergia dimension; it does not (+0.010, 95% CI −0.007 to +0.030). The
affective dimension is the one target whose vascular increment excludes zero (+0.021, 95% CI +0.003
to +0.039). Label refinement recovers a small vascular contribution the binary label hides — not in
the dimension theory predicts, and small enough to need replication.

## Contents

```
README.md                          this file
REPORT.md                          full methods, results, limitations (English)
WALKTHROUGH_bilingual.md           ten-stage walkthrough, English + 中文
NEXT_STEPS_PROPOSAL_bilingual.md   five routes to non-null outcomes, English + 中文
GITHUB_UPLOAD_PROMPT.md            prompt used to publish this repository
MANIFEST.csv                       every file with size and one-line description
data/
  nhanes_vadep_analytic.csv        6,674 rows; 55 features + PHQ-9, outcome, design variables
  features.csv                     the 55 modelling features
  excluded_variables.csv           variables dropped for >20% missingness
  download_log.csv                 provenance of every NHANES component pulled
figures/
  fig1_shap_reduction.png          SHAP ranking and sequential forward selection
  fig2_calibration_dca.png         calibration and decision curve, held-out cycles
tables/
  table1 … table10                 cohort characteristics through symptom-dimension test
  shap_importance.csv              mean |SHAP| for all 55 features
  sfs_curve.csv                    weighted AUROC against features retained
```

## Data provenance

NHANES public-use files, cycles 2011–2012 (G) through 2017–2018 (J), downloaded from CDC/NCHS at
`https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{COMPONENT}_{suffix}.xpt`.
Components: DEMO, DPQ, BPQ, BPX, DIQ, MCQ, KIQ_U, SMQ, ALQ, PAQ, SLQ, BMX, HDL, TCHOL, TRIGLY, GHB,
BIOPRO, CBC, HSCRP, ALB_CR, CFQ. NHANES is public-domain and de-identified; no IRB approval is
required for secondary analysis.

## Methods summary

Cohort: adults ≥60 with a complete PHQ-9 and positive MEC examination weight. Outcome: PHQ-9 ≥ 10.
Primary stratum: ≥2 of six clinical vascular-burden components (stroke; cardiac disease;
hypertension; diabetes; CKD by CKD-EPI 2021 eGFR, ACR or self-report; dyslipidaemia).
Preprocessing followed the original paper: skip patterns resolved, >20% missingness dropped,
median/mode imputation, one-hot encoding, VIF > 10 collinearity screen. Six tree ensembles
(XGBoost, LightGBM, Random Forest, Extra Trees, AdaBoost, Bagging) under nested 5 × 3
cross-validation. Evaluation used survey weights with bootstrap confidence intervals resampling
PSUs within strata.

## Caveats

NHANES has no neuroimaging, so this is depression within a clinically vascular stratum, not vascular
depression as originally defined. PHQ-9 ≥ 10 is a screening threshold, not a diagnosis, and the
survey is cross-sectional. The top-ranked feature overlaps PHQ-9 item 3 (sleep); excluding both
sleep variables lowers weighted AUROC from 0.778 to 0.718, with the vascular and laboratory blocks
still non-contributory.

This repository contains analysis outputs, not the analysis code — the work ran as interactive
kernel sessions rather than as a script.

Research output, not clinical guidance.

## References

**Source pipeline.** Zhang R, Li T, Fan F, et al. Identification and validation of an explainable
machine learning model for vascular depression diagnosis in the older adults: a multicenter cohort
study. *BMC Medicine* 2025;23:448. doi:10.1186/s12916-025-04283-9. Licensed CC BY-NC-ND 4.0.

**Data.** National Health and Nutrition Examination Survey, cycles 2011–2018. National Center for
Health Statistics, Centers for Disease Control and Prevention. Public domain.

**Instruments and methods.**
- Kroenke K, Spitzer RL, Williams JBW. The PHQ-9: validity of a brief depression severity measure.
  *J Gen Intern Med* 2001;16:606–613. doi:10.1046/j.1525-1497.2001.016009606.x
- Inker LA, Eneanya ND, Coresh J, et al. New creatinine- and cystatin C-based equations to estimate
  GFR without race. *N Engl J Med* 2021;385:1737–1749. doi:10.1056/NEJMoa2102953 — eGFR (CKD-EPI 2021)
- DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver
  operating characteristic curves: a nonparametric approach. *Biometrics* 1988;44:837–845.
  PMID 3203132 — AUROC comparison
- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models.
  *Med Decis Making* 2006;26:565–574. doi:10.1177/0272989X06295361 — net benefit
- Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. *Advances in Neural
  Information Processing Systems* 2017;30:4765–4774 — SHAP

**Software.** scikit-learn 1.9.1 (Pedregosa et al., *JMLR* 2011;12:2825–2830); XGBoost 3.4.2
(Chen & Guestrin, *KDD* 2016); LightGBM 4.7.0 (Ke et al., *NeurIPS* 2017); shap 0.51.0;
statsmodels 0.15.0 (Seabold & Perktold, *SciPy* 2010); NumPy 2.4.6; pandas 3.1.2; SciPy 1.17.1.

## License

Analysis outputs in this repository are released under CC BY 4.0. The underlying NHANES data are US
Government public domain. This licence covers only the work in this repository; it does not extend
to the Zhang et al. article, which remains under its own CC BY-NC-ND 4.0 terms and is not
reproduced here.
