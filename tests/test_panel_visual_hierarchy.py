from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def function_source(name: str) -> str:
    node = next(
        item for item in TREE.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    return ast.get_source_segment(SOURCE, node)


def test_plotly_canvas_does_not_draw_a_second_card_inside_its_panel():
    assert '[data-testid="stPlotlyChart"]' in SOURCE
    assert 'border:0 !important' in SOURCE
    assert 'background:transparent !important' in SOURCE


def test_section_headings_are_typography_not_nested_rectangles():
    css = SOURCE.split(".section-head {", 1)[1].split(".chart-panel-heading {", 1)[0]
    assert "background:transparent" in css
    assert "border:0" in css
    assert ".stMarkdown h3" in css
    assert ".stMarkdown h4" in css


def test_metrics_inside_parent_evidence_panel_do_not_create_nested_metric_cards():
    assert 'div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetric"]' in SOURCE
    assert 'border:0 !important' in SOURCE
    assert 'box-shadow:none !important' in SOURCE


def test_data_quality_metrics_are_grouped_with_their_explanation():
    body = function_source("render_executive_overview")
    start = body.index("Data quality and representativeness")
    end = body.index("Model readiness — what can and cannot be claimed")
    quality_block = body[start:end]
    assert "with st.container(border=True)" in quality_block
    assert "q1.metric" in quality_block and "st.caption(" in quality_block


def test_each_model_readiness_summary_has_its_own_parent_panel():
    body = function_source("render_executive_overview")
    start = body.index("Model readiness — what can and cannot be claimed")
    end = body.index("Management takeaway")
    readiness_block = body[start:end]
    assert readiness_block.count("with st.container(border=True)") >= 3
    assert "Rating estimate" in readiness_block
    assert "Visit-mode classifier" in readiness_block
    assert "Attraction recommender" in readiness_block


def test_every_chart_still_uses_the_shared_panel_renderer():
    render = function_source("render_plotly")
    assert "with st.container(border=True)" in render
    assert "chart-panel-heading" in render
    assert "chart-panel-caption" in render
    assert "st.plotly_chart(fig" in render
