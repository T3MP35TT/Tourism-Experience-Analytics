from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _function(name):
    return next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)


def test_sidebar_navigation_is_preserved():
    sidebar = ast.get_source_segment(SOURCE, _function("render_sidebar"))
    assert "with st.sidebar" in sidebar
    assert "st.button(" in sidebar
    for page in ["Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"]:
        assert page in sidebar


def test_home_cards_use_single_in_app_click_target_per_visual_card():
    home = ast.get_source_segment(SOURCE, _function("render_home"))
    assert "home-workspace-card" in home
    assert "home_workspace_overlay_{card_index}" in home
    assert "on_click=set_page" in home
    assert "args=(page_name,)" in home
    assert "?workspace=" not in home
    assert "target=\"_blank\"" not in home


def test_cards_have_lift_hover_and_focus_styles():
    assert "]:hover .home-workspace-card" in SOURCE
    assert "translateY(-6px) scale(1.012)" in SOURCE
    assert "opacity:0 !important" in SOURCE
    assert "box-shadow:0 18px 36px" in SOURCE


def test_card_navigation_routes_to_valid_app_pages():
    home = ast.get_source_segment(SOURCE, _function("render_home"))
    for page in ["Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"]:
        assert f'("{page}"' in home


def test_main_keeps_sidebar_as_persistent_navigation():
    main = ast.get_source_segment(SOURCE, _function("main"))
    assert "render_sidebar()" in main
    assert "consume_workspace_navigation" not in main
