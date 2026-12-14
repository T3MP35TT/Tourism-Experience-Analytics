# Reproducibility Guide

This guide describes how to recreate the Tourism Experience Analytics environment, cleaned datasets, trained models, recommendation assets, reports and SQLite database from the files in this repository.

## 1. Runtime

- Python: 3.11 (the project was developed with Python 3.11.x).
- Install dependencies from `requirements.txt` using the project interpreter.
- Important saved-model runtime pins: `scikit-learn==1.8.0` and `lightgbm==4.7.0`. Keep these versions aligned with the serialized estimators when loading the included joblib files.
- `requests` is required only when optionally refreshing attraction photos.

Do not rely on a globally installed `python`, `pip` or `streamlit`; invoke the virtual-environment interpreter explicitly.

## 2. Install and launch the saved application

From the repository root on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\verify_project.py
.\run_app.bat
```

`run_app.bat` starts Streamlit with the project's virtual environment. The dashboard loads the saved artefacts and reports; opening the app does not start a model-training run.

For an install-and-verify flow without retraining, use:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\fix_environment.ps1
```

## 3. Source data and lineage

The data-preparation pipeline reads the extracted workbooks under `data/raw/`:

| Input workbook | Role |
|---|---|
| `Transaction.xlsx` | Visit transaction, user, year/month, visit mode, attraction and rating |
| `User.xlsx` | Visitor geography keys |
| `City.xlsx` | City lookup |
| `Continent.xlsx` | Continent lookup |
| `Region.xlsx` | Region lookup |
| `Country.xlsx` | Country lookup |
| `Mode.xlsx` | Visit-mode labels |
| `Type.xlsx` | Attraction category lookup |
| `Item.xlsx` | Original 30-item attraction dimension |
| `Updated_Item.xlsx` | Expanded attraction catalogue |

The two original source ZIPs were removed from this cleaned distribution because each workbook was already extracted byte-for-byte into `data/raw/`. Training reads the extracted workbooks directly.

The pipeline normalizes keys and labels, validates year/month and rating ranges, removes unusable/duplicate transaction records, joins visitor geography and attraction metadata, and writes the audit to `reports/data_quality_audit.json`.

### Main generated data products

- `data/processed/cleaned_enriched_transactions.csv` — transaction-level analytical table.
- `data/processed/cleaned_user_geography.csv` — normalized visitor geography.
- `data/processed/cleaned_attraction_catalogue.csv` — expanded attraction dimension.
- `data/processed/user_profiles_and_segments.csv` — aggregated user profiles/behavioural segments used by the dashboard.
- `database/tourism_analytics.db` — SQLite tables built from the source and enriched tables.

The supplied data currently produces 52,930 cleaned transactions, 33,530 users, 30 historically observed attractions and 1,698 catalogue records.

### Known data-quality constraints

The audit reports 6,044 user/city/country key mismatches, 19 user region/continent key mismatches and one country/region mismatch. The pipeline preserves source geography values rather than silently forcing inconsistent relationships. The data has no exact visit timestamp or attraction latitude/longitude.

## 4. Rebuild all data, models, reports and database

The complete CLI rebuild is:

```powershell
.\.venv\Scripts\python.exe train.py
```

Or run the Windows setup-and-training script, which creates the environment if needed, installs dependencies and runs `train.py`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_and_train.ps1
```

The training workflow:

1. Loads the source workbooks and prepares the enriched transaction and attraction tables.
2. Produces user profiles, data-quality audits and exploratory outputs.
3. Splits users into development and untouched test sets.
4. Screens and tunes regression/classification candidates using user-disjoint folds and fold-local preprocessing.
5. Evaluates selected models once on untouched test users, then refits deployment estimators on all labelled rows.
6. Evaluates six attraction recommendation strategies with fold-specific training assets, selects a deployable method under a catalogue-coverage constraint and fits deployment assets.
7. Writes model metadata, comparison reports, feature importance and test-prediction outputs.
8. Builds/refreshes the SQLite database and final run summary.

The rebuild overwrites generated products under `data/processed/`, `artifacts/`, `reports/` and `database/`. Keep a backup before running it if you have local modifications to generated outputs.

## 5. Model evaluation design

### Regression and classification

- A `GroupShuffleSplit` grouped on `UserId` reserves 20% of unique users for the final test. The recorded split has 26,824 development users (42,475 rows) and 6,706 test users (10,455 rows), with zero user overlap.
- The broad candidate tournament uses a deterministic 60% sample of development users: 16,094 users and 25,556 rows.
- Five folds are used. Regression uses `GroupKFold(UserId)`. Classification stratifies using one modal visit-mode label per user, then maps assignments back to all that user's transaction rows so a user never appears in both sides of a fold.
- Encoders and scalers are fitted inside each fold. `UserId` is used only for grouping and is not a predictive feature. `Rating` is excluded from visit-mode classification because it is observed after a visit.
- Twelve regression candidates and eleven classification candidates are compared. The top two non-baseline finalists per task receive compact tuning on the development folds.
- Finalist tuning reuses the screening folds, so selected CV scores may contain selection optimism. The untouched user holdout is the primary final performance estimate.

Recorded selected-model test metrics:

| Task | Selected model | Metrics |
|---|---|---|
| Rating regression | LightGBM (`num_leaves=31`) | MAE 0.7071, RMSE 0.9021, R² 0.1246 |
| Visit-mode classification | HistGradientBoosting (`max_leaf_nodes=31`) | Accuracy 0.3650, Macro F1 0.2842, Weighted F1 0.3891, Balanced Accuracy 0.3558 |

The visit-mode test accuracy is below the approximately 0.401 majority-class baseline. The model is exploratory and should not be used as an automated customer-targeting decision-maker. Rating regression also has modest explanatory power.

### Attraction recommendations

- Six strategies are benchmarked: Popularity, ContentBased, ItemCF, SVD, NMF and Hybrid.
- Evaluation uses five user-partitioned folds and samples 500 returning users; 389 users were evaluable.
- A held-out attraction is relevant when that user's mean rating is at least 4.
- Fold-fitted signals are rebuilt without each fold's held-out user–attraction pairs.
- Hybrid was selected because it meets the minimum 50% candidate-catalogue-coverage constraint and covers 100% of the expanded catalogue. Its recorded NDCG@5 is 0.6027 and MAP@5 is 0.5405.
- The benchmark evaluates returning users with at least two distinct attractions. It does not measure recommendation quality for one-time visitors or prove live conversion/retention uplift.

## 6. Canonical Jupyter notebook

Open:

`notebooks/Tourism_Experience_Analytics_Advanced_Model_Tournament.ipynb`

Launch JupyterLab from the project root:

```powershell
.\.venv\Scripts\python.exe -m jupyter lab
```

The notebook resolves the project root from either the repository root or the `notebooks/` folder. Run cells from top to bottom. It is organised into short, focused code cells: every displayed table has its own cell, and charts are kept separate from tables. Visitor identifiers are not shown in the example transaction preview. The setup cell automatically creates `reports/charts/`; every notebook chart is saved there as a high-resolution PNG as well as displayed in Jupyter. The folder is relative to the detected project root, so it works whether Jupyter is launched from the repository root or `notebooks/`. In the setup cell, `FORCE_RETRAIN = False` loads saved model and tournament outputs when available; it does not silently retrain them. Set it to `True` only when deliberately rerunning the expensive predictive and recommendation experiments. The CLI command `train.py` remains the canonical full rebuild path.

### Notebook chart exports

The notebook exports 15 individual PNG charts under `reports/charts/`:

**Visitor and destination analysis**
- `visitor_rating_distribution.png`
- `visit_mode_distribution.png`
- `visitors_by_continent.png`
- `average_rating_by_year.png`
- `transactions_by_year.png`
- `monthly_visit_seasonality.png`
- `top_attractions_by_visits.png`
- `average_rating_by_visit_mode.png`

**Model evaluation and interpretation**
- `rating_regression_cv_rmse.png`
- `visit_mode_classification_cv_macro_f1.png`
- `rating_actual_vs_predicted.png`
- `visit_mode_confusion_matrix.png`
- `rating_model_feature_importance.png`
- `visit_mode_model_feature_importance.png`
- `recommendation_tournament_ndcg5.png`

Each chart is created in its own short notebook cell, shown separately from tabular outputs and saved at high resolution. Re-running a chart cell overwrites only its corresponding image.

## 7. Tests and verification

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the project artifact verifier:

```powershell
.\.venv\Scripts\python.exe scripts\verify_project.py
```

The verifier checks required inputs/outputs, loads the saved deployment and development-fit estimators, executes sample predictions, checks model-selection metadata and recommendation metrics, and confirms that the SQLite transaction count matches the cleaned transaction dataset.

## 8. SQL analysis

`sql/schema_and_analysis.sql` contains the canonical SQLite schema/analysis queries. The database is available at `database/tourism_analytics.db`. The training script rebuilds the database from the source and enriched tables.

## 9. Attraction photos and attribution

The application maps local photos by `AttractionId` in `images/`. Keep `images/manifest.csv` with the photo files; it records Commons file pages, creators and licence details where captured.

To optionally search/download verified Commons matches again:

```powershell
.\.venv\Scripts\python.exe scripts\download_attraction_images.py --delay 0.5 --min-score 0.30
```

The downloader intentionally skips uncertain matches. The 16 manually added photos whose IDs are listed in `.gitignore` currently lack source/creator/licence details in the manifest. They remain available locally but are not included in Git until their rights and attribution are confirmed. Review each source page and update the manifest before unignoring/redistributing an image.

## 10. Before a public release

1. Confirm the source tourism dataset's redistribution terms; the source workbook licence is not included in the supplied archive.
2. Verify the 16 manually added photo licences and attribution, or leave those files excluded from Git.
3. Keep credentials, `.env` files and local virtual environments out of Git.
4. Review the contents of `data/`, `database/` and `reports/` before changing the repository from private to public.
5. Do not add a blanket project licence until rights for source data and visual assets are understood.


## Canonical notebook structure

The notebook is designed as a reproducible analyst report and should be run from top to bottom. Its sections are ordered as follows:

1. Business understanding and analytical questions.
2. Environment setup and project-path detection.
3. Raw workbook loading and source-table inspection.
4. Data cleaning, key normalisation, dimension joins and quality audit.
5. Export of cleaned transactions, visitor geography and attraction catalogue.
6. Feature engineering for visitor segments, attraction performance and model feature contracts.
7. EDA with eight descriptive charts.
8. Regression and visit-mode model tournaments, cross-validation, finalist tuning and untouched test evaluation.
9. Six-method attraction recommendation benchmark and deployment assets.
10. SQLite database outputs.
11. Conclusions, business implications and limitations.

All 15 notebook charts are saved separately under `reports/charts/`. Each chart has its own short code cell. Tables have separate display cells. The notebook defaults to loading saved modelling results (`FORCE_RETRAIN = False`); setting it to `True` runs the full model tournaments again.
