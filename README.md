# SurveyFormer: Survey-Aware Foundation Model Prototype for Complex Health Surveys

A reproducible research prototype exploring how complex survey sampling designs (**sampling weights, strata, and PSU clustering**) can be integrated into tabular transformer training, design-aware imputation, and uncertainty estimation.

> **Status:** Research prototype & simulation benchmark (demonstrated on synthetic complex survey data; cross-checked against R's `survey` package). Full cross-country DHS pre-training (BDHS 2022, NFHS-5, Nepal, Pakistan) is in progress.

## Repository Structure
- `configs/synthetic_demo.yaml` — Experiment configuration and column schema.
- `src/data_sim.py` — Synthetic complex survey generator with intra-cluster correlation and MAR missingness.
- `src/audit.py` — Pre-flight survey diagnostics (DEFF, ESS, weight CV/ratios, lonely strata, weighting bias).
- `src/preprocess.py` — PSU-aware split and design-aware MICE imputation.
- `src/model.py` — `SurveyFormerV2` and `ClusterAwareBlock`.
- `src/inference.py` — MC Dropout, stratified PSU bootstrap, and Rubin's pooling.
- `src/train_eval.py` — End-to-end training, baseline comparison (Weighted Logistic & XGBoost), and JSON export.
- `r_audit/full_survey_audit.R` — Taylor linearization (`svydesign`, `svyglm`, `svyby`) and replicate bootstrap.

## Quick Start
```bash
pip install -r requirements.txt
python -m src.train_eval
Rscript r_audit/full_survey_audit.R
```
