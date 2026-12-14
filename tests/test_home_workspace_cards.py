from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _function(name):
    return next(n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def test_sidebar_navigation_is_preserved():
    sidebar = ast.get_source_segment(SOURCE, _function("render_sidebar"))
    assert "with st.sidebar" in sidebar
    assert "st.button(" in sidebar
    for page in ["Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"]:
        assert page in sidebar


def test_no_horizontal_nav_strip_is_rendered():
    header = ast.get_source_segment(SOURCE, _function("render_page_header"))
    assert "render_top_navigation" not in header
    assert "render_top_navigation()" not in SOURCE


def test_home_hero_contains_description_and_all_four_topics():
    home = ast.get_source_segment(SOURCE, _function("render_home"))
    assert 'class="home-hero"' in home
    assert "This project studies how people travel" in home
    for topic in ["Descriptive tourism analytics", "Rating regression", "Visit-mode classification", "Attraction recommendation"]:
        assert topic in home


def test_home_workspace_cards_cover_all_other_pages():
    home = ast.get_source_segment(SOURCE, _function("render_home"))
    for page in ["Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"]:
        assert f'("{page}"' in home
    assert "on_click=set_page" in home


def test_cards_have_hover_lift_and_full_surface_click_target():
    assert "translateY(-6px)" in SOURCE
    assert "]:hover .home-workspace-card" in SOURCE
    assert "position:absolute !important; inset:0 !important" in SOURCE
    assert "opacity:0 !important" in SOURCE
