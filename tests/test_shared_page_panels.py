from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def function_source(name: str) -> str:
    node = next(
        item for item in TREE.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name
    )
    return ast.get_source_segment(SOURCE, node)


def test_non_home_page_header_uses_shared_framed_rectangle():
    header = function_source("render_page_header")
    assert "page-header-shell" in header
    assert "page-header-kicker" in header
    assert "page-header-title" in header
    assert "page-header-subtitle" in header
    assert "escape(str(title))" in header
    assert "escape(str(subtitle))" in header


def test_shared_header_styles_include_home_consistent_gradient_and_border():
    assert ".page-header-shell" in SOURCE
    assert "border-radius:19px" in SOURCE
    assert "linear-gradient(125deg,#14263d" in SOURCE
    assert ".page-header-title" in SOURCE
    assert ".page-header-kicker" in SOURCE


def test_section_headings_and_charts_have_consistent_panel_treatment():
    assert ".section-head" in SOURCE
    assert ".stMarkdown h3" in SOURCE
    assert ".stMarkdown h4" in SOURCE
    assert '[data-testid="stPlotlyChart"]' in SOURCE
    assert '[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stPlotlyChart"]' in SOURCE
    assert ".chart-panel-heading" in SOURCE
    assert ".chart-panel-caption" in SOURCE


def test_all_analytical_page_headers_use_shared_renderer():
    # These functions/pages must go through render_page_header; Home retains its own hero.
    assert SOURCE.count("render_page_header(") >= 7
    for title in [
        "Executive Overview",
        "User Analysis & Behaviour",
        "Tourism Explorer",
        "Attraction Performance & Business Insights",
        "Visit Mode Assessment",
        "Find the next place worth exploring",
        "ML Training & Results",
    ]:
        assert title in SOURCE


def test_home_hero_and_sidebar_are_retained():
    home = function_source("render_home")
    sidebar = function_source("render_sidebar")
    assert "home-hero" in home
    assert "home-workspace-card" in home
    assert "with st.sidebar" in sidebar
    assert "sidebar_nav_" in sidebar
    for page in ("Home", "Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"):
        assert page in sidebar


def test_app_compiles():
    compile(SOURCE, str(APP), "exec")
