from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")


def test_original_sidebar_is_the_persistent_navigation():
    sidebar = SOURCE.split("def render_sidebar", 1)[1].split("def render_page_header", 1)[0]
    assert "with st.sidebar" in sidebar
    assert "sidebar_nav_" in sidebar
    assert "st.button(" in sidebar
    for page in [
        "Home", "Executive Overview", "User Analysis", "Tourism Explorer",
        "Attraction Performance", "Visit Mode Prediction",
        "Attraction Recommendations", "ML Training & Results",
    ]:
        assert f'("{page}"' in sidebar


def test_no_additional_top_navigation_strip_is_added():
    assert "def render_top_navigation" not in SOURCE
    assert "render_top_navigation()" not in SOURCE


def test_standard_page_header_remains_a_standalone_title_panel():
    header = SOURCE.split("def render_page_header", 1)[1].split("def render_plotly", 1)[0]
    assert "page-header-shell" in header
    assert "page-header-title" in header


def test_source_compiles():
    ast.parse(SOURCE)
