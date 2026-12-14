import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Tourism_Experience_Analytics_Advanced_Model_Tournament.ipynb"
CHARTS = ROOT / "reports" / "charts"
EXPECTED_CHARTS = {
    "average_rating_by_visit_mode.png",
    "average_rating_by_year.png",
    "monthly_visit_seasonality.png",
    "rating_actual_vs_predicted.png",
    "rating_model_feature_importance.png",
    "rating_regression_cv_rmse.png",
    "recommendation_tournament_ndcg5.png",
    "top_attractions_by_visits.png",
    "transactions_by_year.png",
    "visit_mode_classification_cv_macro_f1.png",
    "visit_mode_confusion_matrix.png",
    "visit_mode_distribution.png",
    "visit_mode_model_feature_importance.png",
    "visitor_rating_distribution.png",
    "visitors_by_continent.png",
}


def test_notebook_exports_fifteen_charts_to_reports_charts():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join(
        cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    assert 'CHARTS_DIR = REPORTS_DIR / "charts"' in code
    assert "def export_chart(fig, filename):" in code
    for filename in EXPECTED_CHARTS:
        assert filename in code
    assert len(EXPECTED_CHARTS) == 15


def test_all_fifteen_chart_exports_exist_as_png_files():
    assert CHARTS.is_dir()
    for filename in EXPECTED_CHARTS:
        image_path = CHARTS / filename
        assert image_path.is_file(), filename
        assert image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), filename
        assert image_path.stat().st_size > 5_000, filename
