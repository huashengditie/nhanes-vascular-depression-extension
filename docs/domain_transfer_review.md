# Moving a prediction pipeline to a new outcome: what the literature asks for

## What this exercise is

Running the vascular-depression pipeline on undiagnosed diabetes is best called a **positive-control
outcome**, not domain transfer or transfer learning. No fitted model or weight is carried across.
What carries across is the *procedure*: cohort rules, preprocessing, nested tuning, SHAP selection
and survey-weighted evaluation. The procedure is applied to an outcome whose answer is known, so the
test is whether the procedure can find signal where signal is known to exist. Known-answer designs
of this kind are standard in pharmacoepidemiology. The closest template is plasmode simulation,
which keeps the real covariate data, injects an effect of chosen size into a simulated outcome, and
checks that a method recovers it
([Franklin 2014](https://doi.org/10.1016/j.csda.2013.10.018)). Negative-control outcomes, where no
effect should be found, are the mirror image
([Lipsitch 2010](https://doi.org/10.1097/ede.0b013e3181d61eeb) (not read in full)).

## Steps the guidance expects

### Defining the target before touching data

Current reporting and appraisal standards treat the new outcome and setting as things to be stated
and compared, not assumed. TRIPOD+AI asks authors to define the outcome and how it was assessed
(item 8a), and to identify differences between development and evaluation data in setting,
eligibility, outcome and predictors (item 16). It also asks for a comparison of predictor and
outcome distributions between the two (item 20c)
([Collins 2024](https://doi.org/10.1136/bmj-2023-078378)). PROBAST+AI scores the outcome domain on
whether it was assessed without using the predictor data
([Moons 2025](https://doi.org/10.1136/bmj-2024-082505)). For a lab-defined outcome, this means the
variables that *define* the label (HbA1c, and glucose that tracks it) cannot also be predictors.
Kapoor and Narayanan call such variables "illegitimate features". Their survey found leakage
affecting at least 294 papers in 17 fields
([Kapoor 2023](https://doi.org/10.1016/j.patter.2023.100804)). Riley and colleagues add that the
outcome and predictors must be measured the same way for everyone, and that the population must
match the intended use ([Riley 2024](https://doi.org/10.1136/bmj-2023-074820)).

### Choosing the label

Label choice changes what a diabetes screener learns. In NHANES 2003–2006, A1C criteria found about
one-third as much undiagnosed diabetes as glucose criteria
([Cowie 2010](https://doi.org/10.2337/dc09-1524) (not read in full)). Models trained on
self-reported diagnosis partly learn *access to testing*: under that label, access and
socioeconomic items carried more of the attribution than under an HbA1c-anchored label
([Chowdhury 2026](https://doi.org/10.1016/j.ijmedinf.2026.106811) (not read in full)). This is the
same proxy-label problem the depression analysis faced, and it argues for a measured label (HbA1c)
over a self-reported one.

### Dataset shift and transportability

When the population shifts, an unweighted estimate of performance from the source data can be badly
optimistic. One remedy reweights source data by the inverse odds of membership in the target
population, estimated with a membership classifier. Under conditional transportability and
positivity, this recovers the target Brier score. In their application, which transported a lung
cancer model to US adults in NHANES, the weighted target Brier score was 0.053 against an
unweighted 0.035 ([Steingrimsson 2022](https://doi.org/10.1093/aje/kwac128)). The same membership
model also quantifies how related two samples are. A framework for using it this way, alongside a
case-mix comparison of the linear predictor, separates reproducibility from transportability
([Debray 2015](https://doi.org/10.1016/j.jclinepi.2014.06.018) (not read in full)). Shift can
also arise from changes in practice and measurement over time, which is why a held-out later
survey cycle is a useful test
([Finlayson 2021](https://doi.org/10.1056/NEJMc2104626) (not read in full);
[Subbaswamy 2020](https://doi.org/10.1093/biostatistics/kxz041) (not read in full)).

## Preprocessing and evaluation choices

### Missing data and leakage-free preprocessing

Every data-dependent step has to be learned inside the training folds. Leakage types 1.2 and 1.3 in
Kapoor's taxonomy are imputation or oversampling on the full data and feature selection on the full
data ([Kapoor 2023](https://doi.org/10.1016/j.patter.2023.100804)). PROBAST+AI asks whether
resampling repeated all development steps
([Moons 2025](https://doi.org/10.1136/bmj-2024-082505)). For missing data in prediction, the
imputation model must be usable at deployment, so it should not use the outcome
([Sperrin 2020](https://doi.org/10.1016/j.jclinepi.2020.03.028) (not read in full)). The closest
published NHANES analogue does exactly this. It used 20 chained-equation imputations fitted
within each outer fold on predictors only, with outcome and design variables excluded, and spline
knots and standardisation learned per fold
([Zafer 2026](https://doi.org/10.3390/healthcare14223903)).

### Survey weights and design

Survey weights matter most for *evaluation*. On NHANES III mortality, fitting and scoring
gradient boosting without weights inflated F1 by about 5 points. Scoring the unweighted model with
weights removed that gap, and in simulations at n = 10,000 this matched fully weighted fitting
([MacNell 2023](https://doi.org/10.1371/journal.pone.0280387)). That study did not address strata
or PSUs in cross-validation. The NHANES diabetes model above fitted without weights, evaluated with
MEC weights, and took confidence intervals from a Rao–Wu bootstrap of PSUs within strata
([Zafer 2026](https://doi.org/10.3390/healthcare14223903)). This matches the corrected
configuration already in this repository.

### Imbalance, calibration and updating

Resampling to fix class imbalance distorts predicted risks. TRIPOD+AI asks authors to report
whether such methods were used and any recalibration that followed (item 13)
([Collins 2024](https://doi.org/10.1136/bmj-2023-078378)). Calibration should be read as an
intercept (ideal 0), a slope (ideal 1) and a flexible curve, which needs roughly 200 events and 200
non-events. A better-calibrated model can be more useful than one with higher AUROC. Updating
starts with the intercept and moves to full refitting only with large samples
([Van Calster 2019](https://doi.org/10.1186/s12916-019-1466-7);
[Janssen 2008](https://doi.org/10.1016/j.jclinepi.2007.04.018) (not read in full)).
Riley's external-validation guidance adds net benefit at pre-specified thresholds
([Riley 2024](https://doi.org/10.1136/bmj-2023-074820)). Sample size limits all of this, and an
outcome with few events supports only a modest number of predictor parameters
([Riley 2020](https://doi.org/10.1136/bmj.m441) (not read in full)).

## Benchmarks for undiagnosed diabetes

### Published NHANES results

The ADA risk test began as an NHANES-derived score.
- **Development:** NHANES 1999–2004 (n = 5,258) for undiagnosed diabetes defined as FPG ≥ 126 mg/dL.
- **Items:** age band, male sex, family history, hypertension (self-report, medication or measured
  ≥ 140/90), an obesity category from BMI or waist, and being physically active (−1).
- **Performance:** AUC 0.79 in development and 0.83 in NHANES 2005–2006. A cut-off of 5 gave
  sensitivity 79% and specificity 67%
  ([Bang 2009](https://doi.org/10.7326/0003-4819-151-11-200912010-00005)).

Machine learning has added little beyond that score:
- Logistic regression and random forests on NHANES 2007–2016 nutritional and behavioural
  predictors reached AUROC about 0.75 externally, statistically level with the ADA test
  ([De Silva 2021](https://doi.org/10.1371/journal.pone.0250832)).
- A routine-blood-panel model (HbA1c ≥ 5.7% target, no glycaemic predictors) reached AUROC 0.818 in
  a held-back cycle against 0.741 for the ADA test, with gradient boosting no better than ridge
  regression. Its AUROC fell to 0.712 at age 60 or over
  ([Zafer 2026](https://doi.org/10.3390/healthcare14223903)).

### What the benchmarks imply here

For a cohort restricted to adults aged 60 and over, an AUROC near 0.70–0.75 would be a credible
pass. Clear gains from adiposity and lipid measures over demographics would show the pipeline can
detect known structure.
