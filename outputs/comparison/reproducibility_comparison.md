| Experiment | Previously reported | Reproduced (replication) | Difference | Status (replication) | Corrected analysis | Status (corrected) |
|---|---|---|---|---|---|---|
| Total analytic cohort (n) | 6,674 | 6,674 | 0 | reproduced | 6,674 | reproduced |
| High vascular burden cohort (n) | 4,725 | 4,725 | 0 | reproduced | 4,725 | reproduced |
| Screening-positive cases in stratum (n) | 490 | 490 | 0 | reproduced | 490 | reproduced |
| Weighted prevalence in stratum | 8.8% | 8.8% | 0.0% | reproduced | 8.8% | reproduced |
| XGBoost weighted AUROC (nested CV) | 0.772 | 0.781 | +0.009 | approximately reproduced | 0.782 | approximately reproduced |
| LightGBM weighted AUROC (nested CV) | 0.769 | 0.780 | +0.011 | approximately reproduced | 0.781 | approximately reproduced |
| Bagging weighted AUROC (nested CV) | 0.766 | 0.732 | -0.034 | not reproduced | 0.732 | not reproduced |
| AdaBoost weighted AUROC (nested CV) | 0.743 | 0.752 | +0.009 | approximately reproduced | 0.752 | approximately reproduced |
| Extra Trees weighted AUROC (nested CV) | 0.703 | 0.777 | +0.074 | not reproduced | 0.777 | not reproduced |
| Random Forest weighted AUROC (nested CV) | 0.679 | 0.773 | +0.094 | not reproduced | 0.772 | not reproduced |
| SHAP-ranked curve, top-8 features, CV AUROC | 0.775 | 0.782 | +0.008 | approximately reproduced | 0.780 | reproduced |
| Selected reduced model AUROC (k chosen by plateau rule) | 0.775 | 0.782 | +0.007 | approximately reproduced | 0.769 | approximately reproduced |
| Number of features selected (k) | 8 | 7 | -1 | not reproduced | 8 | reproduced |
| Temporal XGBoost AUROC (2015-2018, all features) | 0.763 | 0.758 | -0.005 | reproduced | 0.748 | approximately reproduced |
| Temporal XGBoost AUROC (2015-2018, reduced) | 0.754 | 0.745 | -0.009 | approximately reproduced | 0.746 | approximately reproduced |
| Demographics-only AUROC | 0.704 | 0.708 | +0.004 | reproduced | 0.709 | approximately reproduced |
| Demographics + lifestyle AUROC | 0.781 | 0.784 | +0.004 | reproduced | 0.784 | reproduced |
| Vascular-block incremental AUROC | -0.002 | +0.000 | +0.002 | reproduced | +0.001 | reproduced |
| Laboratory-block incremental AUROC | -0.001 | -0.004 | -0.003 | reproduced | -0.006 | reproduced |
| All adults >= 60 AUROC (case definition) | 0.777 | 0.778 | +0.001 | reproduced | 0.778 | reproduced |
| Affective dimension incremental AUROC | +0.021 | +0.008 | -0.013 | approximately reproduced | +0.012 | approximately reproduced |
| Apathy-anergia dimension incremental AUROC | +0.010 | +0.025 | +0.014 | approximately reproduced | +0.023 | approximately reproduced |
| Dimension with the larger vascular increment | affective | apathy-anergia | — | not reproduced (conclusion reversed) | apathy-anergia | not reproduced (conclusion reversed) |
