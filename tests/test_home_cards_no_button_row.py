from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)

def function_source(name):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(SOURCE, node)

def test_workspace_cards_keep_separate_visual_hierarchy():
    source = function_source("render_home")
    for part in ("home-workspace-kicker", "home-workspace-title", "home-workspace-copy", "home-workspace-footer"):
        assert part in source

def test_no_visible_open_page_button_label():
    source = function_source("render_home")
    assert 'st.button(\n                        " ",' in source
    assert 'f"Open {title}"' not in source

def test_button_is_a_transparent_full_card_hit_target():
    assert '[data-testid="stElementContainer"]:has([data-testid="stButton"])' in SOURCE
    assert 'inset:0 !important; z-index:30' in SOURCE
    assert 'opacity:0 !important' in SOURCE
    assert 'height:100% !important; min-height:196px !important' in SOURCE

def test_in_app_navigation_callback_is_preserved():
    source = function_source("render_home")
    assert 'on_click=set_page' in source
    assert 'args=(page_name,)' in source
    assert '?workspace=' not in source
    assert '_blank' not in source

def test_hover_lift_and_focus_state_are_preserved():
    assert 'translateY(-6px) scale(1.012)' in SOURCE
    assert ':focus-visible) .home-workspace-card' in SOURCE

def test_sidebar_navigation_is_unchanged():
    source = function_source("render_sidebar")
    assert 'with st.sidebar' in source
    for name in ("Home", "Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"):
        assert name in source

def test_app_compiles():
    compile(SOURCE, str(APP), "exec")
