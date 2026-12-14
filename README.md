# Tourism Experience Analytics

**From visitor records to destination insight.**

An end-to-end tourism analytics and decision-support project built from historical visitor transactions, geographic reference tables and an expanded attraction catalogue. The project combines data preparation, exploratory analysis, visitor segmentation, attraction performance analysis, supervised machine learning and attraction recommendation experiments in one Streamlit application.

## What the project does

- **Executive Overview** — summarizes historical demand, visitor mix, attraction concentration, data quality and model readiness.
- **User Analysis & Behaviour** — analyses aggregated visitor segments, repeat behaviour, origin markets, visit preferences and attraction exploration. The page does not require individual User IDs.
- **Tourism Explorer** — filters historical activity by visitor origin, visit mode and year.
- **Attraction Performance** — compares attraction demand, observed satisfaction, visitor markets and management priorities.
- **Visit Mode Prediction** — presents an experimental visit-mode classifier alongside the observed class mix and baseline performance.
- **Attraction Recommendations** — creates a ranked attraction shortlist from an aggregate visitor profile and catalogue signals.
- **ML Training & Results** — documents candidate algorithms, cross-validation, final holdout results, feature importance and recommender benchmarks.

The application is a historical research prototype. It is not a live booking, revenue, payment or customer-management system.

## Dataset at a glance

| Measure | Included data |
|---|---:|
| Historical period | 2013–2022 |
| Cleaned visit transactions | 52,930 |
| Unique visitors | 33,530 |
| Attraction catalogue records | 1,698 |
| Attractions with transaction history | 30 |
| Visit-mode classes | 5 |
| Rating scale | 1–5 |

Only 30 of the 1,698 catalogue attractions have historical transaction ratings. Recommendations for the remaining catalogue items rely on attraction content and ranking signals rather than direct visitor-rating evidence.

## Model results and interpretation

The saved evaluation reports record the following untouched user-holdout results:

| Task | Selected method | Final result | Interpretation |
|---|---|---:|---|
| Attraction rating regression | LightGBM | MAE 0.707 · RMSE 0.902 · R² 0.125 | Modest explanatory power; treat as an experimental estimate. |
| Visit-mode classification | HistGradientBoosting | Accuracy 36.5% · Macro F1 0.284 | Accuracy is below the 40.1% majority-class baseline; not suitable for automated targeting. |
| Attraction ranking | Hybrid | NDCG@5 0.603 · catalogue coverage 100% | Offline evaluation on 389 evaluable returning visitors; not evidence of live business uplift. |

The recommender benchmark evaluated six strategies. SVD had slightly higher NDCG@5 (0.614) but only 1.77% candidate-catalogue coverage. Hybrid was selected under the project's minimum 50% catalogue-coverage constraint. One-time visitors were not part of the recommender holdout evaluation.

## Quick start — Windows

Use Python 3.11. The saved estimators require the key runtime versions pinned in `requirements.txt` (scikit-learn 1.8.0 and LightGBM 4.7.0).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\verify_project.py
.\run_app.bat
```

The included saved models and reports are used by the dashboard; normal app startup does **not** retrain the models. For a full training rebuild, follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Project structure

```text
.
├── app.py                         # Streamlit application
├── train.py                       # CLI data + model + database rebuild
├── requirements.txt               # Runtime and training dependencies
├── run_app.bat                    # Windows app launcher
├── setup_and_train.ps1            # Create environment, install and retrain
├── fix_environment.ps1            # Install and verify saved-model runtime
├── src/
│   ├── tourism_pipeline.py        # Data preparation, modelling and database
│   ├── model_tournament.py        # Regression/classification tournament
│   ├── model_tournament_worker.py # Isolated model worker
│   ├── recommender_tournament.py  # Fold-based recommender evaluation
│   └── business_insights.py       # Attraction business-analysis functions
├── data/
│   ├── raw/                       # Original extracted source workbooks
│   └── processed/                 # Cleaned, joined analytical datasets
├── artifacts/                     # Deployment/development estimators and recommender assets
├── reports/                       # Evaluation evidence, tables and exported charts
│   └── charts/                    # PNG charts exported by the notebook
├── database/                      # SQLite analytical database
├── images/                        # Local attraction photos + image manifest
├── notebooks/                     # Canonical end-to-end model-tournament notebook
├── scripts/                       # Image downloader and project verifier
├── sql/                           # SQLite schema and example analysis queries
└── tests/                          # Data, modelling and dashboard regression tests
```

## Reproducibility and project documentation

- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) — environment setup, source data, training workflow, validation design, tests and outputs.
- `notebooks/Tourism_Experience_Analytics_Advanced_Model_Tournament.ipynb` — beginner-friendly canonical notebook with short code cells, separate table outputs and separate charts. The notebook exports 15 individual charts to `reports/charts/` as PNG files.

## Important release and licensing notes

- The source workbook licence is not included in this project archive. Keep the GitHub repository **private** until the dataset's redistribution terms have been confirmed.
- `images/manifest.csv` contains Wikimedia Commons source and licence details for 14 images. Sixteen additional local photos do not yet have source/creator/licence metadata; their files are kept locally but excluded from Git by `.gitignore` pending verification. Do not publicly redistribute them until their rights are confirmed.
- No open-source software licence has been added. Choose one only after reviewing rights for the source data and included visual assets.
- The data contains pseudonymous visitor and transaction identifiers plus geographic attributes. Do not attempt to identify individuals or combine it with external personal data.

## Status

Research and decision-support prototype. The descriptive analytics are grounded in the supplied historical records; predictive outputs have the limitations shown above and in the ML Training & Results page.


## Jupyter notebook workflow

The canonical notebook is `notebooks/Tourism_Experience_Analytics_Advanced_Model_Tournament.ipynb`. It follows a practical analyst sequence: business understanding, source-data inspection, cleaning and validation, cleaned-data export, feature engineering, EDA, predictive model comparison, recommendation evaluation, and conclusions.

The notebook uses short, focused code cells. Tables are displayed separately from charts. It exports 15 individual PNG charts to `reports/charts/`. By default it loads the saved model results; set `FORCE_RETRAIN = True` only when intentionally rerunning the full model tournaments.
