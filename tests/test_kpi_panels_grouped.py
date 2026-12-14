from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def source_of(name: str) -> str:
    node = next(
        item for item in TREE.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name
    )
    return ast.get_source_segment(SOURCE, node)


def test_kpi_helper_keeps_each_label_value_and_note_in_one_tile():
    helper = source_of("render_kpi_panel")
    assert "kpi-panel" in helper
    assert "kpi-panel-heading" in helper
    assert "kpi-panel-label" in helper
    assert "kpi-panel-value" in helper
    assert "kpi-panel-note" in helper
    assert "escape(str(title))" in helper
    assert "escape(str(label))" in helper
    assert "escape(str(value))" in helper


def test_kpis_render_as_separate_cards_not_one_long_parent_rectangle():
    assert ".kpi-panel-grid" in SOURCE
    assert "gap:.85rem" in SOURCE
    assert "min-height:126px" in SOURCE
    assert "border-top:3px solid #39c6b4" in SOURCE
    assert ".kpi-panel-item:hover" in SOURCE
    # Parent is a layout wrapper only; each .kpi-panel-item owns its own card border.
    parent_css = SOURCE.split(".kpi-panel {", 1)[1].split("}", 1)[0]
    assert "border:" not in parent_css
    assert "background:" not in parent_css


def test_kpi_cards_have_responsive_two_column_and_mobile_layouts():
    assert "@media (max-width: 1050px)" in SOURCE
    assert "grid-template-columns:repeat(2,minmax(0,1fr))" in SOURCE
    assert "@media (max-width: 560px)" in SOURCE
    assert "grid-template-columns:1fr" in SOURCE


def test_executive_overview_kpis_keep_their_business_context():
    body = source_of("render_executive_overview")
    assert '"Key performance indicators"' in body
    assert "render_kpi_panel(" in body
    for label in ("Transactions", "Unique visitors", "Average visitor rating", "Rated attraction coverage"):
        assert label in body


def test_all_major_page_kpi_groups_use_the_shared_card_helper():
    required_titles = [
        "Visitor population at a glance",
        "Attraction performance indicators",
        "Current filter snapshot",
        "Visit-mode model performance",
        "Attraction discovery coverage",
        "Training run overview",
        "Holdout and recommendation evaluation",
        "Rating prediction · final test metrics",
        "Visit-mode prediction · final test metrics",
        "Attraction recommendation · offline evaluation",
        "Data quality · dataset coverage",
    ]
    for title in required_titles:
        assert title in SOURCE, title
    assert SOURCE.count("render_kpi_panel(") >= 12


def test_app_compiles():
    compile(SOURCE, str(APP), "exec")
