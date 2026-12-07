# CENG 463 – Machine Learning: Take-Home Midterm

**Student:** Hüseyin Eker (310201044) · İzmir Institute of Technology
**Repository:** <ADD GITHUB LINK HERE>

This repository contains the full, reproducible code for the five questions of the take-home
midterm: data preparation and leakage control (Q1), classification and error analysis (Q2),
regression and regularization (Q3), decision trees and ensembles (Q4), and robustness,
statistical comparison and model selection (Q5). The LaTeX report is in `report/`.

---

## 1. Datasets

| Questions | Dataset | Task | Source (downloaded automatically) |
|---|---|---|---|
| Q1, Q2, Q4, Q5 | **Adult / Census Income** (OpenML id `adult`, version 2) | Binary classification: income `>50K` vs `<=50K` | `sklearn.datasets.fetch_openml("adult", version=2)` |
| Q3 | **California Housing** (1990 U.S. census) | Regression: median house value (in $100k) | `sklearn.datasets.fetch_california_housing()` |

No data files need to be downloaded manually. On the first run scikit-learn downloads both
datasets (internet connection required) and caches them in `~/scikit_learn_data/`.

Cleaning decisions applied before splitting (none of them is learned from the data, so they
cannot leak information; see Q1 in the report):

* 52 exact duplicate rows are removed from Adult (48,842 → 48,790 rows).
* `fnlwgt` (census sampling weight) and `education` (1-to-1 duplicate of `education-num`) are dropped.

---

## 2. Repository structure

```
CENG463_TakeHomeMidterm/
├── README.md
├── requirements.txt          # pinned top-level packages
├── requirements-lock.txt     # full `pip freeze` of the environment used for the report
├── .gitignore
├── src/
│   ├── common.py             # shared constants, data loading, saved split, CV splitter, preprocessing
│   └── env_info.py           # writes requirements.txt and results/environment.txt
├── notebooks/
│   ├── 01_q1.ipynb           # Q1: audit, splits, leakage-safe pipeline, leakage demonstration
│   ├── 02_q2.ipynb           # Q2: Dummy, LR, Naive Bayes, k-NN, metrics, imbalance, error analysis
│   ├── 03_q3.ipynb           # Q3: regression, complexity/learning curves, Ridge/Lasso, residuals
│   ├── 04_q4.ipynb           # Q4: decision tree, random forest, AdaBoost, gradient boosting, importance
│   └── 05_q5.ipynb           # Q5: CV comparison, robustness, paired bootstrap, MCDA, final test
├── data/
│   ├── splits.npz            # Adult train/val/test row indices (created by 01_q1)
│   └── splits_q3.npz         # California Housing train/val/test indices (created by 03_q3)
├── results/
│   ├── environment.txt       # hardware / software summary
│   ├── tables/               # every table in the report (CSV, some also .tex)
│   └── figures/              # every figure in the report (PDF for LaTeX, PNG for preview)
└── report/
    ├── main.tex              # LaTeX source of the report
    └── main.pdf              # compiled report
```

---

## 3. Setup

Tested on Linux (Ubuntu, Python 3.12.3). Other operating systems should work with the same steps.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt
# For an exact copy of the original environment use instead:
# pip install -r requirements-lock.txt
```

Pinned versions (`requirements.txt`):

| Package | Version |
|---|---|
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| imbalanced-learn | 0.14.2 |
| jupyter | 1.1.1 |

> **Version note.** Some plotting and preprocessing APIs used here changed in scikit-learn 1.9
> (e.g. `curve_kwargs` in `RocCurveDisplay`, the `cv` argument of `TargetEncoder`).
> Use the pinned versions to run the code unchanged.

---

## 4. Reproducing the results

Run the notebooks **in order**. Each notebook must be executed from the `notebooks/` folder
(the default in VS Code and Jupyter), because it adds the project root to `sys.path` to import `src`.

| Order | Notebook | Produces | Approx. runtime* |
|---|---|---|---|
| 1 | `01_q1.ipynb` | `data/splits.npz`, Q1 tables | < 1 min |
| 2 | `02_q2.ipynb` | Q2 tables and figures | ~ 3 min |
| 3 | `03_q3.ipynb` | `data/splits_q3.npz`, Q3 tables and figures | ~ 2 min |
| 4 | `04_q4.ipynb` | Q4 tables and figures | ~ 30 min (boosting grids) |
| 5 | `05_q5.ipynb` | Q5 tables and figures, **final test evaluation** | ~ 5 min |

\* Measured on the machine in Section 6, with `n_jobs=-1`.

From the command line, all notebooks can be executed in place with:

```bash
cd notebooks
for nb in 01_q1 02_q2 03_q3 04_q4 05_q5; do
    jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
```

`01_q1.ipynb` must run before Q2, Q4 and Q5, because they load the saved split indices
instead of re-splitting. `src/common.py` checks the row count after cleaning
(`N_ROWS_EXPECTED = 48,790`) and stops with an error if the data differ, so stale indices can
never silently point to the wrong rows.

---

## 5. Experimental protocol (summary)

* **Random seed:** `SEED = 42` in `src/common.py`, used for every split, model and resampling step.
* **Adult split:** stratified 60 / 20 / 20 → train 29,274 · validation 9,758 · test 9,758
  (positive rate 0.2394 in every part).
* **California split:** 60 / 20 / 20 stratified on target deciles → train 12,384 · validation 4,128 · test 4,128.
* **Hyperparameter selection:** 5-fold CV on the training set only (`StratifiedKFold(5, shuffle=True, random_state=42)` for
  classification, `KFold(5, shuffle=True, random_state=42)` for regression). Selection metric:
  Macro-F1 (classification), RMSE (regression).
* **Leakage control:** all imputation, scaling, encoding, discretization, resampling and target
  encoding are inside `Pipeline` / `imblearn.Pipeline` objects, so they are fitted only on the
  training fold. The only invalid procedures in the code are the two labelled `INVALID`
  demonstrations in Q1(d).
* **Validation set:** used for analysis only (metrics, error analysis, robustness, bootstrap), not for tuning.
* **Test set:** opened **once**, in the last cell of `05_q5.ipynb`. The model-selection rule was
  written to `results/tables/q5_selection_rule.txt` *before* that cell was executed.

---

## 6. Computing environment

From `results/environment.txt`:

| | |
|---|---|
| OS | Linux 7.0.0-44-generic x86_64 (glibc 2.39) |
| CPU | 13th Gen Intel Core i7-13650HX (20 logical cores) |
| RAM | 15.3 GB |
| Python | 3.12.3 |

Training/inference times reported in Q4 and Q5 were measured on this machine with single-threaded
models (`n_jobs=1`) and will differ on other hardware.

---

## 7. Where to find each result

| Question | Main tables (`results/tables/`) | Main figures (`results/figures/`) |
|---|---|---|
| Q1 | `q1_audit`, `q1_leakage_demo` | `q1_protocol` |
| Q2 | `q2_tuning_summary`, `q2_val_metrics`, `q2_val_per_class`, `q2_imbalance_interventions`, `q2_error_examples_*`, `q2_group_errors_*` | `q2_tuning_curves`, `q2_confusion_matrices`, `q2_roc_pr_curves`, `q2_calibration`, `q2_threshold_curve` |
| Q3 | `q3_baseline_cv`, `q3_tree_depth_curve`, `q3_poly_degree_curve`, `q3_coefficients`, `q3_collinearity_stability`, `q3_val_metrics`, `q3_top_residuals_rf` | `q3_target_distribution`, `q3_correlation`, `q3_complexity_learning_curves`, `q3_ridge_lasso`, `q3_pred_vs_actual_residuals` |
| Q4 | `q4_gini_vs_entropy`, `q4_rf_cv_results`, `q4_rf_tree_correlation`, `q4_boosting_stages`, `q4_gb_cv_results_extended`, `q4_model_comparison`, `q4_feature_importance`, `q4_joint_permutation*` | `q4_tree_complexity`, `q4_small_tree`, `q4_rf_n_trees`, `q4_boosting_stages`, `q4_feature_importance` |
| Q5 | `q5_cv_comparison`, `q5_cv_fold_scores`, `q5_robustness_*`, `q5_paired_bootstrap`, `q5_mcda_table`, `q5_sensitivity_*`, `q5_selection_rule.txt`, `q5_final_test_results` | `q5_cv_folds`, `q5_robustness`, `q5_bootstrap`, `q5_mcda_sweep` |

---

## 8. Use of generative AI

An LLM assistant (Claude, Anthropic) was used throughout this practice run: for coding,
debugging and environment setup, for explanations of the methods, and for drafting the README
and the report text. All experiments were executed by the author on the machine in Section 6,
and every reported number comes from the files in `results/`. Details are given in the
*LLM Usage Disclosure* section of the report.
