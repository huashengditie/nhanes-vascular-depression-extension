# NHANES 2011–2018 extension of an explainable vascular-depression ML pipeline

A methodological extension and **population-level transportability investigation** of Zhang et al.,
*BMC Medicine* 2025;23:448: "Identification and validation of an explainable machine learning model
for vascular depression diagnosis in the older adults: a multicenter cohort study",
doi:10.1186/s12916-025-04283-9, published under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

> **Code status (December 2026).** The original analysis ran in interactive kernel sessions and its
> code was not preserved. The executable pipeline in this repository was **reconstructed** from the
> documented methodology and the published outputs, then re-executed. The reconstructed data
> pipeline reproduces the published analytic dataset **exactly**: 6,674 rows, 0 differing cells.
> The modelling results reproduce **approximately**. One secondary finding, the PHQ-9
> symptom-dimension contrast, does **not** reproduce. Full details are in
> **[REPRODUCIBILITY_REPORT.md](REPRODUCIBILITY_REPORT.md)**.

## What this project predicts, and what it does not

This project predicts **significant concurrent depressive symptoms (PHQ-9 ≥ 10) among adults aged
60 or over with elevated clinical vascular burden** (at least 2 of 6 components). It does **not**
establish a clinically diagnosed vascular-depression phenotype. That phenotype is defined by
neuroimaging (white-matter hyperintensities, lacunes), and NHANES has none.

The study is a **methodological extension**. It re-implements the published pipeline on
independent, public data with a survey design, and asks how much of it carries over. It is **not**
an external validation of the original trained model: that model and its imaging and serum
predictors were never available here.

## Research motivation

Zhang et al. trained six tree ensembles on 602 hospital participants in Wuhan (39% cases). They
reduced a LightGBM model to eight SHAP-selected features, mostly neuroimaging and serum biomarkers,
and reported AUROC 0.937 internally and 0.896 externally. This repository asks what happens to the
same pipeline in a nationally representative population that differs in three ways:

1. the disorder is rare (about 9%) rather than enriched;
2. the imaging and neurotrophic or inflammatory biomarkers are absent;
3. the sample has a complex survey design.

## Main findings (original release, confirmed by the reconstruction unless stated)

| | Original (Zhang et al.) | This extension, as published | Reconstruction (replication config) |
|---|---|---|---|
| Design | Hospital case-control, Wuhan | Household survey, weighted | same |
| n (vascular stratum), cases | 602 | 4,725, 490 | 4,725, 490 (identical) |
| Case prevalence | 39% | 8.8% (weighted) | 8.8% |
| Best algorithm | LightGBM | XGBoost (≈ LightGBM) | XGBoost (≈ LightGBM, ≈ Extra Trees, ≈ Random Forest) |
| Internal AUROC | 0.937 | 0.772 (0.752–0.795) | 0.781 (0.762–0.803); 0.782 (0.754–0.814) with the corrected Rao–Wu CI |
| Temporal / external AUROC | 0.896 | 0.763 | 0.758; 0.748 when no decision uses the test cycles |
| Vascular-block increment | — | −0.002 | +0.000 (−0.009, +0.010) |
| Laboratory-block increment | — | −0.001 | −0.004 (−0.009, −0.000) |

The central result holds. After demographics and lifestyle, every vascular and laboratory measure
NHANES offers adds essentially nothing to discrimination. In NHANES, the vascular signal is
redundant with social position. Two qualifications came out of the audit:

- **Without the sleep variables**, which overlap PHQ-9 item 3, the vascular block adds +0.012
  (95% CI −0.001, +0.026). That is borderline rather than null.
- **Fasting lipids** add +0.021 (+0.006, +0.036) once the analysis is restricted to the valid
  fasting subsample.

Both are leads to replicate, not findings. The symptom-dimension result in
`NEXT_STEPS_PROPOSAL_bilingual.md` §1 (an affective-dimension increment of +0.021) is **not robust**.
The reconstruction finds the larger increment in apathy/anergia instead, and either ordering can
appear depending on how prevalence ties are broken.

## Methodological extension: undiagnosed diabetes as a positive control (Dec 2026)

To find out whether the null vascular result reflects the data or the pipeline, the **same,
frozen pipeline** was run on an outcome NHANES measures directly: undiagnosed diabetes
(HbA1c ≥ 6.5%) in adults aged 60 or over without diagnosed diabetes (n = 4,995, 255 cases). An
effect-recovery (plasmode) simulation was also run on the depression stratum. The protocol and its
five success criteria were committed before any run (`docs/positive_control_protocol.md`). The
literature basis is `docs/domain_transfer_review.md`.

**Result: 3 of 5 criteria met.**

- **Discrimination works.** The pipeline recovers known diabetes risk structure: AUROC 0.750,
  HDL and adiposity at the top of the SHAP ranking. It beats the ADA risk score by 0.106.
- **The block-increment test misses known signal.** It reports no laboratory increment
  (+0.004, CI −0.021 to +0.031) even for diabetes.
- **The full model does not hold up on the later cycles.** With 131 training cases it loses
  0.064 AUROC.
- **The simulation shows how much the depression analysis could miss.** It would have detected a
  vascular effect of OR 1.6 per SD only 62% of the time.

So the depression finding should read "no *detectable* vascular increment", not "no vascular
signal". See **[docs/POSITIVE_CONTROL_REPORT.md](docs/POSITIVE_CONTROL_REPORT.md)**. To run it:

```bash
python run_pipeline.py --config-file configs/positive_control_diabetes.yaml   # about 25 min
python scripts/15_plasmode_power.py --config corrected                        # about 15 min
python positive_control_summary.py                                            # criteria table
```

## Repository architecture

```
README.md                        this file
REPORT.md                        original methods and results (10 Dec 2026; unchanged)
WALKTHROUGH_bilingual.md         original ten-stage walkthrough, English + 中文 (unchanged)
NEXT_STEPS_PROPOSAL_bilingual.md PROPOSED future analyses (not completed work; §1 see caveat above)
REPRODUCIBILITY_REPORT.md        code recovery, reproduction, audit (13 Dec 2026)
configs/analysis_config.yaml     every setting, tagged [documented] or [reconstructed]; two configurations
src/nhanes_vadep/                reconstructed library
  download.py                    CDC/NCHS XPT download
  assemble.py                    merge by SEQN, cycle harmonisation, skip patterns, derived variables
  phenotype.py                   PHQ-9, CKD-EPI 2021 eGFR, six-component vascular burden
  preprocess.py                  missingness filter, imputation (global or within-fold), encoding, VIF
  survey.py                      weighted AUROC/AUPRC, naive and Rao-Wu PSU bootstrap, DeLong
  modeling.py                    six ensembles, nested CV, modal hyper-parameters
  selection.py                   SHAP importance, SHAP-ranked forward selection, plateau rule
  evaluation.py                  threshold metrics, calibration, net benefit
scripts/01 … 15                  one script per pipeline stage (table below; 03b, 14, 15 added Dec 2026)
configs/positive_control_diabetes.yaml  outcome profile for the positive control (inherits all settings)
src/nhanes_vadep/outcomes.py     outcome profiles, label-leak guard, ADA risk score
positive_control_summary.py      evaluates the pre-registered criteria C1-C5
docs/                            literature review, positive-control protocol and report
run_pipeline.py                  runs everything
compare_results.py               reported vs reproduced comparison (reads the original tables)
notebooks/complete_analysis.ipynb guided tour of all outputs
tests/                           unit tests (phenotype, survey statistics, preprocessing)
data/                            ORIGINAL published analytic dataset and logs (unchanged)
tables/, figures/                ORIGINAL published results (unchanged)
outputs/replication/, outputs/corrected/   reproduced tables and figures
outputs/comparison/              reported-vs-reproduced comparison
outputs/verification/            reconstructed-vs-published dataset checks
```

The published results in `tables/`, `figures/` and `data/` are kept exactly as released. Every
reproduced number lives under `outputs/`.

## Installation

Python 3.11 or later. Tested with Python 3.13 and the versions pinned in `requirements.txt`.

```bash
git clone https://github.com/huashengditie/nhanes-vascular-depression-extension.git
cd nhanes-vascular-depression-extension
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 35 tests
```

## Running the complete pipeline

```bash
python run_pipeline.py                      # download -> both configurations -> comparison
```

This downloads 80 NHANES XPT files (about 125 MB) from `wwwn.cdc.gov` into `data/raw/`. It
then runs steps 01–04 once, steps 05–13 for each configuration, and `compare_results.py`.

Other forms:

```bash
python run_pipeline.py --configs replication    # one configuration only
python run_pipeline.py --skip-data --from 07     # re-run from step 07 using existing intermediates
```

## Reproducing individual experiments

Each script runs on its own, after the steps it depends on, with `--config replication` or
`--config corrected`.

| Step | Script | Output (`outputs/<config>/…`) | Original counterpart |
|---|---|---|---|
| Download | `01_download_nhanes.py` | `outputs/interim/download_log.csv` | `data/download_log.csv` |
| Merge by SEQN | `02_merge_components.py` | `outputs/interim/merged.csv` | — |
| Phenotype, cohort | `03_construct_phenotype.py` | `outputs/interim/cohort.csv`, `verification/variable_agreement.csv` | — |
| Preprocessing | `04_preprocess.py` | `outputs/interim/analytic_*.csv`, `verification/analytic_dataset_check.csv` | `data/nhanes_vadep_analytic.csv` |
| Nested 5 × 3 CV | `05_nested_cross_validation.py` | `models/oof_nested.csv`, `modal_params.json` | — |
| Model comparison | `06_model_comparison.py` | `tables/table2_*`, `table3_*` | `tables/table2`, `table3` |
| SHAP, forward selection | `07_shap_feature_selection.py` | `tables/shap_importance.csv`, `sfs_curve.csv`, `figures/fig1_*` | same names |
| Temporal validation | `08_temporal_validation.py` | `tables/table4_*` | `tables/table4` |
| Calibration | `09_calibration.py` | `tables/table5_*` | `tables/table5` |
| Decision curves | `10_decision_curve_analysis.py` | `tables/table6_*`, `figures/fig2_*` | `tables/table6`, `figures/fig2` |
| Block ablation | `11_feature_block_ablation.py` | `tables/table7_*`, `table7b_*` | `tables/table7`, `7b` |
| Sensitivity | `12_sensitivity_analysis.py` | `tables/table8_*`, `table9_*`, `9b`, `9c` (sleep), `9d` (weighted training) | `tables/table8`, `9`, `9b` |
| Symptom dimensions | `13_symptom_dimension_analysis.py` | `tables/table10_*`, `10b`, `10c` (label sensitivity) | `tables/table10` |
| Dataset shift (TRIPOD+AI 20c) | `03b_shift_report.py` | `verification/shift_report.csv`, `shift_membership_auroc.csv` | — |
| ADA benchmark (diabetes profile) | `14_ada_benchmark.py` | `tables/table11_ada_benchmark.csv` | — |
| Effect-recovery simulation | `15_plasmode_power.py` | `tables/plasmode_detection.csv` (corrected only) | — |

## The two analysis configurations

- **replication** re-implements the original method as documented, including its known flaws:
  - imputation on the whole cohort;
  - SHAP selection on the whole stratum;
  - temporal validation that reuses decisions made with the test cycles;
  - a naive PSU bootstrap;
  - Youden thresholds chosen on the scored predictions.
- **corrected** fixes each of these. It adds within-fold imputation, nested feature selection,
  training-cycle-only temporal decisions, a Rao–Wu bootstrap, training-side thresholds and the
  fasting-subsample weight for fasting lipids.

The impact of each correction is quantified in REPRODUCIBILITY_REPORT.md, section 4.

## Data provenance

NHANES public-use files, cycles 2011–2012 (G) to 2017–2018 (J), from CDC/NCHS at
`https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{COMPONENT}_{suffix}.xpt`. The
components are DEMO, DPQ, BPQ, BPX, DIQ, MCQ, KIQ_U, SMQ, ALQ, PAQ, SLQ, BMX, HDL, TCHOL, TRIGLY,
GHB, BIOPRO, CBC, HSCRP (2015–2018 only) and ALB_CR, plus CFQ (2011–2014 only). Survey design uses
the MEC weight WTMEC2YR / 4, the fasting weight WTSAF2YR / 4 for fasting-lipid analyses, and
SDMVSTRA and SDMVPSU. NHANES is public-domain and de-identified, so secondary analysis needs no IRB
approval. Raw XPT files are not committed; `run_pipeline.py` downloads them.

## Known methodological limitations

- **No neuroimaging.** This is depression within a clinically vascular stratum, not vascular
  depression as originally defined.
- **PHQ-9 ≥ 10 is a screening threshold, not a diagnosis.** NHANES is cross-sectional, so
  "detection" means concurrent detection.
- **Criterion contamination.** The top predictor (doctor-told trouble sleeping) overlaps PHQ-9
  item 3. Removing the sleep variables lowers AUROC by about 0.06.
- **Self-reported history.** Vascular history and medication ("ever told to take") are
  self-reported, which biases the vascular block toward the null.
- **Coarse burden score.** A 0–6 component count is a coarse instrument. The dyslipidaemia
  component uses LDL, which is measured only in the fasting subsample.
- **Undocumented settings.** The hyper-parameter grids, seeds, fold assignments and several
  operational definitions were not recorded in the original and are reconstructed. Absolute AUROCs
  therefore differ from the published values by up to about 0.01 for the boosting models, and by
  more for Random Forest, Extra Trees and Bagging.
- **Inference limits.** DeLong tests ignore the survey design. The design-based bootstrap CIs
  (Rao–Wu, corrected configuration) are the appropriate population-level intervals.

## Computational requirements

The full pipeline (both configurations, including the download) took about 28 minutes on 2 CPU cores with 8 GB of RAM.
Nested CV of Random Forest, Extra Trees and Bagging dominates the time. Disk use is about 150 MB,
including the downloads and the intermediate files. No GPU is needed. Set
`NHANES_VADEP_JOBS=<n>` to control parallel workers.

## Completed analyses versus proposals

Everything in REPORT.md, REPRODUCIBILITY_REPORT.md and `outputs/` has been executed.
`NEXT_STEPS_PROPOSAL_bilingual.md` describes **proposed** extensions that have not been carried
out: cycles 2005–2018, mortality linkage, a treatment-gap target, multiple imputation and a
continuous risk score. Its §1 (symptom dimensions) was executed, and the reconstruction found it
not robust.

## References

**Source pipeline.** Zhang R, Li T, Fan F, et al. Identification and validation of an explainable
machine learning model for vascular depression diagnosis in the older adults: a multicenter cohort
study. *BMC Medicine* 2025;23:448. doi:10.1186/s12916-025-04283-9. Licensed CC BY-NC-ND 4.0. This
repository contains no material from that article: no text, figures, tables or data. It cites the
article's reported results as facts.

**Data.** National Health and Nutrition Examination Survey, cycles 2011–2018. National Center for
Health Statistics, Centers for Disease Control and Prevention. Public domain.

**Instruments and methods.**
- Kroenke K, Spitzer RL, Williams JBW. The PHQ-9: validity of a brief depression severity measure.
  *J Gen Intern Med* 2001;16:606–613. doi:10.1046/j.1525-1497.2001.016009606.x
- Inker LA, Eneanya ND, Coresh J, et al. New creatinine- and cystatin C-based equations to estimate
  GFR without race. *N Engl J Med* 2021;385:1737–1749. doi:10.1056/NEJMoa2102953
- DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver
  operating characteristic curves: a nonparametric approach. *Biometrics* 1988;44:837–845. PMID 3203132
- Rao JNK, Wu CFJ. Resampling inference with complex survey data. *J Am Stat Assoc*
  1988;83:231–241.
- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models.
  *Med Decis Making* 2006;26:565–574. doi:10.1177/0272989X06295361
- Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. *Advances in Neural
  Information Processing Systems* 2017;30:4765–4774.

**Software.** scikit-learn (Pedregosa et al., *JMLR* 2011;12:2825–2830), XGBoost (Chen & Guestrin,
*KDD* 2016), LightGBM (Ke et al., *NeurIPS* 2017), shap, statsmodels (Seabold & Perktold, *SciPy*
2010), NumPy, pandas, SciPy. Versions are in `requirements.txt`.

## License

Analysis outputs (documents, tables, figures, derived data) are released under CC BY 4.0 (see
`LICENSE`). The underlying NHANES data are US Government public domain. No licence has yet been
chosen for the code; the repository owner should add one (for example MIT) before reuse is
encouraged. None of these licences extends to the Zhang et al. article, which remains under its own
CC BY-NC-ND 4.0 terms and is not reproduced here.

*Research output, not clinical guidance.*
