from pathlib import Path
import ast

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"


def _load_profile_builder():
    source = APP.read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {"_most_common_or_unknown", "build_visitor_profiles"}
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    namespace = {"pd": pd, "np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), namespace)
    return namespace["build_visitor_profiles"]


def test_user_analysis_page_is_registered_and_rendered():
    source = APP.read_text(encoding="utf-8")
    ast.parse(source)
    assert '("User Analysis",' in source
    assert 'elif page == "User Analysis":' in source
    assert "render_user_analysis(enriched)" in source
    assert "Visitor segments are recalculated" in source


def test_user_profiles_segment_users_without_showing_identifiers():
    build_profiles = _load_profile_builder()
    rows = []
    # One-time visitor: one transaction.
    rows.append({"UserId": "A", "TransactionId": "A1", "Rating": 5,
                 "AttractionId": "10", "VisitMode": "Family", "Continent": "Asia",
                 "Country": "India", "Region": "South Asia", "Attraction": "Temple"})
    # Repeat visitor: three distinct transactions.
    for idx, rating in enumerate([4, 5, 4], start=1):
        rows.append({"UserId": "B", "TransactionId": f"B{idx}", "Rating": rating,
                     "AttractionId": str(10 + idx), "VisitMode": "Couples", "Continent": "Europe",
                     "Country": "France", "Region": "Western Europe", "Attraction": "Museum"})
    # Frequent visitor: four distinct transactions.
    for idx, rating in enumerate([3, 4, 4, 5], start=1):
        rows.append({"UserId": "C", "TransactionId": f"C{idx}", "Rating": rating,
                     "AttractionId": str(20 + idx), "VisitMode": "Friends", "Continent": "Asia",
                     "Country": "Japan", "Region": "East Asia", "Attraction": "Park"})

    profiles = build_profiles(pd.DataFrame(rows))
    assert len(profiles) == 3
    assert profiles.set_index("UserId")["VisitorSegment"].to_dict() == {
        "A": "One-time visitor",
        "B": "Repeat visitor",
        "C": "Frequent visitor",
    }
    assert profiles.set_index("UserId").loc["C", "Visits"] == 4
    assert profiles["DistinctAttractions"].min() >= 1

    # The page may use IDs internally for grouping, but it must not request or
    # display an individual ID from the person using the application.
    source = APP.read_text(encoding="utf-8")
    assert 'st.text_input("Historical User ID' not in source
    assert "Historical User ID (optional)" not in source


def test_recommendations_use_aggregate_visitor_cohorts_not_manual_user_ids():
    source = APP.read_text(encoding="utf-8")
    tree = ast.parse(source)
    recommendation_fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "recommendation_history"
    )
    argument_names = [arg.arg for arg in recommendation_fn.args.args]
    assert "user_id" not in argument_names
    assert argument_names == ["assets", "continent", "country", "visit_mode"]
    assert "aggregate historical preferences from comparable visitor groups" in source


def test_user_analysis_contains_requested_cohort_insights_and_no_personal_id_display():
    source = APP.read_text(encoding="utf-8")
    for expected in [
        "Unique visitors",
        "Returning visitors",
        "Visitor frequency segments",
        "Top visitor-origin countries",
        "Preferred visit mode by visitor segment",
        "Rating and exploration by segment",
        "Most explored attractions",
        "Segment performance summary",
        "does not ask for, display or export individual User IDs",
    ]:
        assert expected in source
