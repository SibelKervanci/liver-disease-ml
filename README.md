# liver-disease-ml

Code for *An Interpretable Ensemble Machine Learning Pipeline for Liver Disease: Survival Prognosis in Cirrhosis and Diagnosis from Routine Laboratory Data* (SAUCIS).

## Data (put in `./data/`, or set `LIVER_DATA_DIR`)
| File | Cohort | Format |
|---|---|---|
| `cirrhosis.csv` | DS1, Mayo Clinic PBC cirrhosis (n=418), prognosis (death vs. survival/transplant) | comma-separated, header row (Kaggle/UCI cirrhosis file) |
| `ILPD.csv` | DS2, Indian Liver Patient Dataset (n=583), diagnosis | **semicolon-separated with header row** (columns Age;Gender;TB;DB;Alkphos;Sgpt;Sgot;TP;ALB;A/G_Ratio;Selector). `Selector==1` = liver disease |

The ILPD file contains 13 exact duplicate records; they are kept, and a de-duplicated sensitivity analysis is reported in the paper.

## Scripts
| Script | Purpose | Paper |
|---|---|---|
| `pipeline_lib.py` | pipeline definition, fixed hyperparameters (`P`), models, ensembles | Methods, Appendix A |
| `data_loading.py` | loaders for both cohorts | |
| `bayesian_search.py` | Optuna TPE search (30 trials/model, train split only, inner 5-fold CV, ROC-AUC) | Appendix A, Table 8 |
| `run_main_pipeline.py` | hold-out evaluation (80/20, seed 42), SHAP/LIME | Tables 2-3, Figs 1-4, 8 |
| `run_cv_analysis.py` | repeated stratified 5-fold CV (4 repeats), all models incl. Blending | Table 4 |
| `run_cv_statistics.py` | Friedman, Wilcoxon + Holm, Nadeau-Bengio corrected t-test, calibration | Sections 4.4, 4.6 |
| `make_figures.py` | confusion matrix, calibration/DCA, subgroups, leakage ladder | Figs 3, 5-7 |
| `run_leakage_ladder_S0_S3.py`, `run_leakage_S4_S5.py` | factorial leakage experiment (S0 clean ... S5) | Section 4.7, Tables 6-7 |

Run order for the full analysis: `run_main_pipeline.py` -> `run_cv_analysis.py` -> `run_cv_statistics.py` -> `run_leakage_ladder_S0_S3.py` -> `run_leakage_S4_S5.py` -> `make_figures.py`. Outputs go to `./results` and `./figs`.

## Reproducibility notes
* The hyperparameters reported in the paper are **fixed** in `pipeline_lib.P`. `bayesian_search.py` documents how they were obtained; Optuna reruns can give different values (stochastic search, library versions, parallel execution), and `bayesian_search.py` does not overwrite `P`.
* `SVC(probability=True)` uses internal cross-validated Platt scaling; `random_state=42` is now set. On the small ILPD test set (n=117) results for SVC-dependent ensembles are sensitive to this seed (Blending accuracy 0.786-0.821 across seeds).
* TabNet is optional (needs `torch` and `pytorch-tabnet`); the repeated-CV and leakage scripts do not include it.
* Matplotlib uses the non-interactive `Agg` backend.

## License
See `License`.
