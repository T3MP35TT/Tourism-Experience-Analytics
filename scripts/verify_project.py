from pathlib import Path
import json
import sqlite3
import joblib
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
required = [
    ROOT / 'app.py',
    ROOT / 'README.md',
    ROOT / 'data/processed/cleaned_enriched_transactions.csv',
    ROOT / 'data/processed/cleaned_attraction_catalogue.csv',
    ROOT / 'artifacts/rating_regressor.joblib',
    ROOT / 'artifacts/visit_mode_classifier.joblib',
    ROOT / 'artifacts/rating_regressor_development_fit.joblib',
    ROOT / 'artifacts/visit_mode_classifier_development_fit.joblib',
    ROOT / 'artifacts/attraction_tfidf_vectorizer.joblib',
    ROOT / 'artifacts/attraction_content_matrix.npz',
    ROOT / 'artifacts/item_similarity.npy',
    ROOT / 'artifacts/svd_item_factors.npy',
    ROOT / 'artifacts/nmf_item_factors.npy',
    ROOT / 'database/tourism_analytics.db',
    ROOT / 'reports/model_metrics.json',
    ROOT / 'reports/recommendation_metrics.json',
    ROOT / 'artifacts/metadata.json',
    ROOT / 'notebooks/Tourism_Experience_Analytics_Advanced_Model_Tournament.ipynb',
    ROOT / 'src/model_tournament.py',
    ROOT / 'src/model_tournament_worker.py',
    ROOT / 'src/recommender_tournament.py',
    ROOT / 'reports/regression_model_comparison.csv',
    ROOT / 'reports/classification_model_comparison.csv',
    ROOT / 'reports/recommendation_model_comparison.csv',
    ROOT / 'reports/feature_importance_rating.csv',
    ROOT / 'reports/feature_importance_visit_mode.csv',
    ROOT / 'reports/rating_test_predictions.csv',
    ROOT / 'reports/visit_mode_test_predictions.csv',
]
missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
if missing:
    raise SystemExit('Missing project outputs: ' + ', '.join(missing))

data = pd.read_csv(ROOT / 'data/processed/cleaned_enriched_transactions.csv')
metadata = json.loads((ROOT / 'artifacts/metadata.json').read_text(encoding='utf-8'))
rating_model = joblib.load(ROOT / 'artifacts/rating_regressor.joblib')
mode_model = joblib.load(ROOT / 'artifacts/visit_mode_classifier.joblib')
rating_dev_model = joblib.load(ROOT / 'artifacts/rating_regressor_development_fit.joblib')
mode_dev_model = joblib.load(ROOT / 'artifacts/visit_mode_classifier_development_fit.joblib')
from src.tourism_pipeline import load_recommendation_assets, recommend_attractions
assets = load_recommendation_assets(ROOT / 'artifacts')
cat = pd.read_csv(ROOT / 'data/processed/cleaned_attraction_catalogue.csv')

model_metrics = json.loads((ROOT / 'reports/model_metrics.json').read_text(encoding='utf-8'))
from src.model_tournament import CAT_FEATURES_REG, CAT_FEATURES_CLS, NUM_FEATURES
sample = data.iloc[[0]].copy()
for col in set(CAT_FEATURES_REG + CAT_FEATURES_CLS):
    sample[col] = sample[col].astype('string').fillna('Unknown').astype(str)
for col in NUM_FEATURES:
    sample[col] = pd.to_numeric(sample[col], errors='coerce').fillna(0)
assert len(rating_model.predict(sample[CAT_FEATURES_REG + NUM_FEATURES])) == 1
assert len(mode_model.predict(sample[CAT_FEATURES_CLS + NUM_FEATURES])) == 1
assert len(rating_dev_model.predict(sample[CAT_FEATURES_REG + NUM_FEATURES])) == 1
assert len(mode_dev_model.predict(sample[CAT_FEATURES_CLS + NUM_FEATURES])) == 1
recommendations = recommend_attractions(catalogue=cat, assets=assets, history=None, top_n=5)
assert len(recommendations) <= 5
assert model_metrics['split']['user_overlap'] == 0
cv = model_metrics['cross_validation']
assert cv['folds'] == 5
assert cv['development_user_fraction'] == 0.60
assert cv['validation_uses_all_development_users'] is False
assert 0 < cv['validation_users'] < model_metrics['split']['development_users']
assert cv['validation_rows'] == cv['cv_rows']
assert cv['validation_users'] == cv['cv_users']
assert len(model_metrics['regression']['comparison']) == 12
assert len(model_metrics['classification']['comparison']) == 11
assert model_metrics['regression']['final_test']['best_model'] == 'LightGBM'
assert model_metrics['classification']['final_test']['best_model'] == 'HistGradientBoosting'
assert all(row['RMSE'] >= 0 for row in model_metrics['regression']['comparison'])
recommendation_metrics = json.loads((ROOT / 'reports/recommendation_metrics.json').read_text(encoding='utf-8'))
assert recommendation_metrics['users_evaluated'] > 0
assert recommendation_metrics['folds_count'] == 5
assert len(recommendation_metrics['comparison']) == 6
assert recommendation_metrics['best_model'] == 'Hybrid'
assert next(x for x in recommendation_metrics['comparison'] if x['Model']=='Hybrid')['CandidateCatalogueCoverage'] >= 0.50
assert len(pd.read_csv(ROOT / 'reports/regression_model_comparison.csv')) == 12
assert len(pd.read_csv(ROOT / 'reports/classification_model_comparison.csv')) == 11
with sqlite3.connect(ROOT / 'database/tourism_analytics.db') as conn:
    database_rows = conn.execute('SELECT COUNT(*) FROM fact_visit_enriched').fetchone()[0]
assert len(data) == database_rows
print('Project verification passed.')
print(f'Transactions: {len(data):,}')
print(f'Users: {data.UserId.nunique():,}')
print(f'Catalogue attractions: {metadata["catalogue_attractions"]:,}')
print(f'Predictive tournament: 12 regression + 11 classification candidates, five folds')
print(f'CV user sample: {cv["validation_users"]:,}/{model_metrics["split"]["development_users"]:,} development users')
print(f'Recommendation tournament: {recommendation_metrics["folds_count"]} folds, {recommendation_metrics["users_evaluated"]} evaluated users')
app_source = (ROOT / 'app.py').read_text(encoding='utf-8')
assert 'ML Training & Results' in app_source
assert 'Executive Overview' in app_source
assert 'render_home' in app_source and 'render_executive_overview' in app_source
assert 'hero-shell' in app_source and 'brand-lockup' in app_source
assert 'Attraction Performance & Business Insights' in app_source
assert 'Optional: experimental ML rating estimate' in app_source
assert 'Observed rating distribution' in app_source
assert 'majority-class baseline' in app_source
assert 'Five-fold CV RMSE by model' in app_source
assert 'Confusion matrix' in app_source
assert 'Top rating-model feature importance' in app_source
assert 'chart-panel-heading' in app_source
assert 'chart-panel-caption' in app_source
assert 'def render_table_panel' in app_source
assert 'st.sidebar.radio' not in app_source
assert 'Hotel Recommendations' not in app_source
assert 'Restaurant Recommendations' not in app_source
assert 'hospitality_recommender' not in app_source
print('Streamlit ML Training & Results dashboard source checks passed.')
print('All final deployment and development-fit estimators load and predict.')
