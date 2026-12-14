from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"


def test_streamlit_app_compiles_and_exposes_all_primary_pages():
    source = APP.read_text(encoding="utf-8")
    ast.parse(source)
    for page in [
        '"Home"',
        '"Executive Overview"',
        '"Tourism Explorer"',
        '"Attraction Rating Prediction"',
        '"Visit Mode Prediction"',
        '"Attraction Recommendations"',
        '"ML Training & Results"',
    ]:
        assert page in source


def test_landing_page_and_sidebar_have_custom_dashboard_treatment():
    source = APP.read_text(encoding="utf-8")
    assert "hero-shell" in source
    assert "render_home" in source
    assert "render_sidebar" in source
    assert "st.sidebar.radio" not in source
    assert "brand-lockup" in source


def test_executive_overview_contains_business_insights_and_model_readiness():
    source = APP.read_text(encoding="utf-8")
    assert "render_executive_overview" in source
    assert "Management takeaway" in source
    assert "Visitor history depth" in source
    assert "Rated attraction coverage" in source
    assert "majority_baseline" in source


def test_prediction_pages_explain_model_limits_and_use_supported_year_range():
    source = APP.read_text(encoding="utf-8")
    assert "Reference year" in source
    assert "Historical average" not in source or "Business snapshot" in source
    assert "Optional: experimental ML rating estimate" in source
    assert "R² 0.125" in source
    assert "Scores are not calibrated probabilities" in source
    assert "majority-class baseline" in source
    assert "Reliability warning" in source
    assert "modest held-out explanatory power" in source


def test_prediction_and_recommendation_pages_show_context_before_submission():
    source = APP.read_text(encoding="utf-8")
    assert "Business snapshot" in source
    assert "Observed rating distribution" in source
    assert "What comparable visitors actually do" in source
    assert "Discovery snapshot" in source
    assert "How the shortlist is built" in source
    assert "rec-result-card" in source
    assert 'width="stretch"' in source
    assert "use_container_width=True" not in source


def test_ml_training_results_page_keeps_model_evaluation_content():
    source = APP.read_text(encoding="utf-8")
    assert '"ML Training & Results"' in source
    assert "Five-fold CV RMSE by model" in source
    assert "Confusion matrix" in source
    assert "feature_importance_rating.csv" in source
    assert "recommendation_model_comparison.csv" in source


def test_hospitality_modules_are_removed_from_app_scope():
    source = APP.read_text(encoding="utf-8")
    assert "Hotel Recommendations" not in source
    assert "Restaurant Recommendations" not in source
    assert "hospitality_recommender" not in source
    assert not (ROOT / "src" / "hospitality_recommender.py").exists()
    assert not (ROOT / "data" / "hospitality").exists()
