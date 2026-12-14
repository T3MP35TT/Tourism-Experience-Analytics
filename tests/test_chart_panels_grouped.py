from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def find_function(name):
    return next(
        node for node in TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_plotly_title_chart_and_caption_share_one_bordered_container():
    node = find_function("render_plotly")
    source = ast.get_source_segment(SOURCE, node)
    assert "with st.container(border=True)" in source
    assert "chart-panel-heading" in source
    assert "st.plotly_chart(fig" in source
    assert "chart-panel-caption" in source
    assert "fig.update_layout(title=None)" in source


def test_table_titles_and_tables_share_one_bordered_container():
    node = find_function("render_table_panel")
    source = ast.get_source_segment(SOURCE, node)
    assert "with st.container(border=True)" in source
    assert "chart-panel-heading" in source
    assert "st.dataframe(data" in source


def test_no_pages_render_plotly_charts_outside_the_shared_renderer():
    calls = []
    for node in ast.walk(TREE):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "st" and node.func.attr == "plotly_chart":
                calls.append(node)
    assert len(calls) == 2
    assert all(find_function("render_plotly").lineno <= call.lineno <= find_function("render_plotly").end_lineno for call in calls)


def test_shared_chart_panel_styles_are_present():
    assert ".chart-panel-heading" in SOURCE
    assert ".chart-panel-caption" in SOURCE
