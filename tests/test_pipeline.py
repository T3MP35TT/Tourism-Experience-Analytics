from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tourism_pipeline import (
    prepare_tourism_data,
    build_recommendation_assets,
    recommend_attractions,
    CAT_FEATURES_CLS,
    CAT_FEATURES_REG,
    NUM_FEATURES,
    train_predictive_models,
    evaluate_recommendations,
)
from src.recommender_tournament import evaluate_recommendation_tournament

@pytest.fixture(scope="module")
def prepared_data():
    return prepare_tourism_data(ROOT)

def test_prepare_data_accepts_preloaded_source_tables(prepared_data, monkeypatch):
    from src import tourism_pipeline

    def unexpected_read(_):
        raise AssertionError("Source workbooks should not be read twice when tables are supplied.")

    monkeypatch.setattr(tourism_pipeline, "read_source_tables", unexpected_read)
    result = prepare_tourism_data(ROOT, tables=prepared_data["tables"])
    assert len(result["enriched"]) == len(prepared_data["enriched"])
    assert result["catalogue"].equals(prepared_data["catalogue"])


def test_source_data_joins_and_catalogue(prepared_data):
    result = prepared_data
    data = result["enriched"]
    catalogue = result["catalogue"]
    assert len(data) == 52930
    assert data["UserId"].nunique() == 33530
    assert data["AttractionId"].nunique() == 30
    assert len(catalogue) == 1698
    assert set(data["AttractionId"].astype(str)).issubset(set(catalogue["AttractionId"].astype(str)))
    assert data["Rating"].between(1, 5).all()
    assert data["VisitMonth"].between(1, 12).all()
    assert data["VisitMode"].nunique() == 5

def test_model_feature_contract():
    assert "VisitMode" in CAT_FEATURES_REG
    assert "VisitMode" not in CAT_FEATURES_CLS
    assert "Rating" not in CAT_FEATURES_CLS
    assert set(NUM_FEATURES) == {"VisitYear", "VisitMonth"}

def test_recommender_returns_ranked_catalogue_items(prepared_data):
    result = prepared_data
    data, catalogue = result["enriched"], result["catalogue"]
    assets = build_recommendation_assets(data, catalogue)
    user_id = str(data["UserId"].iloc[0])
    history = data.loc[data["UserId"].astype(str) == user_id, ["AttractionId", "Rating"]]
    recs = recommend_attractions(
        catalogue=catalogue,
        assets=assets,
        history=history,
        top_n=5
    )
    assert len(recs) <= 5
    assert recs["RelevanceScore"].is_monotonic_decreasing
    assert set(recs["AttractionId"].astype(str)).issubset(set(catalogue["AttractionId"].astype(str)))
    assert not set(recs["AttractionId"].astype(str)).intersection(set(history["AttractionId"].astype(str)))


def test_predictive_pipeline_uses_grouped_cross_validation_and_untouched_test(tmp_path):
    # Small deterministic synthetic dataset to smoke-test the complete training flow.
    rows = []
    modes = ["Business", "Couples", "Family", "Friends", "Solo"]
    for user_idx in range(30):
        mode = modes[user_idx % len(modes)]
        for visit_idx in range(4):
            rows.append({
                "UserId": f"U{user_idx:03d}",
                "TransactionId": f"T{user_idx:03d}_{visit_idx}",
                "Rating": float(1 + ((user_idx + visit_idx) % 5)),
                "VisitMode": mode,
                "Continent": ["Asia", "Europe", "Africa"][user_idx % 3],
                "Region": ["North", "South", "West"][user_idx % 3],
                "Country": ["A", "B", "C", "D"][user_idx % 4],
                "VisitYear": 2018 + (visit_idx % 5),
                "VisitMonth": 1 + (visit_idx % 12),
                "AttractionCategory": ["Beach", "Museum", "Park"][visit_idx % 3],
                "AttractionId": str(100 + (visit_idx % 6)),
                "AttractionCityId": str(10 + (user_idx % 4)),
            })
    frame = pd.DataFrame(rows)
    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    result = train_predictive_models(
        frame,
        artifacts,
        reports,
        n_splits=2,
        test_size=0.2,
        random_state=7,
        cv_user_fraction=1.0,
    )
    assert result["metrics"]["split"]["user_overlap"] == 0
    assert result["metrics"]["cross_validation"]["folds"] == 2
    assert result["metrics"]["cross_validation"]["validation_uses_all_development_users"] is True
    assert (result["regression_comparison"]["MAE"] > 0).all()
    assert (result["regression_comparison"]["RMSE"] > 0).all()
    assert result["metrics"]["regression"]["best_model"] in set(result["regression_comparison"]["Model"])
    assert result["metrics"]["classification"]["best_model"] in set(result["classification_comparison"]["Model"])
    assert len(result["regression_comparison"]) >= 8
    assert len(result["classification_comparison"]) >= 8
    assert set(result["regression_comparison"]["CV_Folds"]) == {2}
    assert set(result["classification_comparison"]["CV_Folds"]) == {2}
    assert (artifacts / "rating_regressor.joblib").exists()
    assert (artifacts / "visit_mode_classifier.joblib").exists()
    assert (reports / "model_metrics.json").exists()


def test_recommendation_evaluation_is_folded_and_reports_ranking_metrics(prepared_data):
    result = prepared_data
    metrics = evaluate_recommendations(
        result["enriched"], result["catalogue"],
        sample_users=12, random_state=12, n_splits=2
    )
    assert metrics["folds_count"] == 2
    assert metrics["users_sampled"] == 12
    assert metrics["users_evaluated"] > 0
    for metric in ["MAP@5", "Precision@5", "Recall@5", "NDCG@5", "HitRate@5"]:
        assert metrics[metric] is not None
        assert 0.0 <= metrics[metric] <= 1.0
    assert "rebuilt per fold" in metrics["training_asset_policy"]
    assert metrics["Recall@5"] == metrics["HitRate@5"]


def test_recommendation_tournament_compares_multiple_models(prepared_data, tmp_path):
    metrics = evaluate_recommendation_tournament(
        prepared_data["enriched"], prepared_data["catalogue"],
        tmp_path / "reports", sample_users=12, random_state=12, n_splits=2
    )
    assert metrics["folds"] == 2
    assert metrics["users_sampled"] == 12
    assert len(metrics["comparison"]) == 6
    assert metrics["best_model"] in {"Popularity", "ContentBased", "ItemCF", "SVD", "NMF", "Hybrid"}
    for metric in ["MAP@5", "Precision@5", "Recall@5", "NDCG@5", "HitRate@5"]:
        assert 0.0 <= metrics["comparison"][0][metric] <= 1.0
    assert (tmp_path / "reports" / "recommendation_model_comparison.csv").exists()
