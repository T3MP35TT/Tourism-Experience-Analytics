import pandas as pd

from src.business_insights import build_attraction_business_insights


def sample_data():
    rows = []
    tx = 1
    for attraction_id, name, category, ratings in [
        ("1", "Site A", "Museums", [5, 5, 4, 4, 3, 2]),
        ("2", "Site B", "Museums", [4, 4, 4, 3, 3, 2]),
        ("3", "Site C", "Beaches", [5, 4, 4, 4, 4, 4]),
    ]:
        for i, rating in enumerate(ratings):
            rows.append({
                "TransactionId": str(tx), "UserId": str(i // 2 if attraction_id == "1" else i),
                "AttractionId": attraction_id, "Attraction": name,
                "AttractionCategory": category, "AttractionAddress": "Sample address",
                "Rating": rating, "VisitYear": 2020 + (i % 2), "VisitMonth": (i % 12) + 1,
                "VisitMode": ["Family", "Friends", "Couples"][i % 3],
                "Country": ["India", "Singapore", "UK"][i % 3],
                "Continent": ["Asia", "Asia", "Europe"][i % 3],
            })
            tx += 1
    return pd.DataFrame(rows)


def test_business_summary_has_real_demand_and_satisfaction_metrics():
    data = sample_data()
    result = build_attraction_business_insights(data, "1", year_range=(2020, 2021))
    assert result["transactions"] == 6
    assert result["visitors"] == 3
    assert result["repeat_visitors"] == 3
    assert result["average_rating"] == 23 / 6
    assert result["positive_share"] == 4 / 6
    assert result["low_share"] == 1 / 6


def test_market_and_visit_mode_breakdowns_are_present():
    result = build_attraction_business_insights(sample_data(), "1")
    assert not result["markets"].empty
    assert not result["modes"].empty
    assert round(result["markets"]["InteractionShare"].sum(), 6) == 1.0
    assert round(result["modes"]["InteractionShare"].sum(), 6) == 1.0


def test_filtering_can_return_empty_result_without_fake_numbers():
    result = build_attraction_business_insights(
        sample_data(), "1", year_range=(2022, 2022), continent="Africa"
    )
    assert result["empty"] is True


def test_peer_benchmark_excludes_the_selected_attraction():
    result = build_attraction_business_insights(sample_data(), "1")
    assert result["benchmark_sites"] >= 1
    assert result["benchmark_label"] == "other rated attractions in the selected market"
    assert result["benchmark_rating"] < result["average_rating"]


def test_actions_are_evidence_linked_and_not_financial_claims():
    result = build_attraction_business_insights(sample_data(), "1")
    assert result["actions"]
    assert all(action["evidence"] and action["action"] for action in result["actions"])
