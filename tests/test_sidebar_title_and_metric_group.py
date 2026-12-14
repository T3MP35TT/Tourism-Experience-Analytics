from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def function_source(name: str) -> str:
    node = next(item for item in TREE.body if isinstance(item, ast.FunctionDef) and item.name == name)
    return ast.get_source_segment(SOURCE, node)


def test_sidebar_brand_is_pulled_up_without_removing_navigation():
    assert 'padding-top: .30rem !important' in SOURCE
    assert '.brand-lockup { padding: .12rem' in SOURCE
    sidebar = function_source("render_sidebar")
    assert 'with st.sidebar' in sidebar
    assert 'sidebar_nav_' in sidebar
    for page in ("Home", "Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"):
        assert page in sidebar


def test_main_page_title_has_more_top_clearance():
    assert 'padding-top: 2.1rem' in SOURCE
    assert 'padding:1.55rem 1.65rem 1.3rem; margin:.35rem 0 1.35rem;' in SOURCE
    assert '.page-header-title' in SOURCE


def test_executive_overview_uses_the_shared_kpi_panel_helper():
    body = function_source("render_executive_overview")
    assert '"Key performance indicators"' in body
    assert "render_kpi_panel(" in body
    for metric in ("Transactions", "Unique visitors", "Average visitor rating", "Rated attraction coverage"):
        assert metric in body


def test_app_compiles():
    compile(SOURCE, str(APP), "exec")
