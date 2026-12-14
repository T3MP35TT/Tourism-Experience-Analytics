from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def home_source():
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "render_home")
    return ast.get_source_segment(SOURCE, node)


def test_home_cards_use_native_streamlit_overlay_for_in_app_navigation():
    home = home_source()
    assert "home_workspace_overlay_{card_index}" in home
    assert "on_click=set_page" in home
    assert "args=(page_name,)" in home
    assert "st.session_state['active_page']" not in home


def test_home_cards_do_not_navigate_through_browser_urls():
    assert "?workspace=" not in SOURCE
    assert 'target="_blank"' not in SOURCE
    assert "window.location" not in SOURCE


def test_entire_card_label_is_rendered_separately_from_overlay():
    home = home_source()
    assert "home-workspace-card-top" in home
    assert "home-workspace-title" in home
    assert "home-workspace-copy" in home
    assert "home-workspace-footer" in home


def test_hover_effect_targets_full_card_surface():
    assert "st-key-home_workspace_card_" in SOURCE
    assert "]:hover .home-workspace-card" in SOURCE
    assert "translateY(-6px) scale(1.012)" in SOURCE
    assert "opacity:0 !important" in SOURCE


def test_app_compiles():
    compile(SOURCE, str(APP), "exec")
