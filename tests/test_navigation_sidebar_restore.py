from pathlib import Path
import ast

SOURCE = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")

def test_sidebar_navigation_is_restored():
    sidebar = SOURCE.split("def render_sidebar", 1)[1].split("def render_page_header", 1)[0]
    assert "with st.sidebar" in sidebar
    assert "sidebar_nav_" in sidebar
    for page in ["Home", "Executive Overview", "User Analysis", "Tourism Explorer", "Attraction Performance", "Visit Mode Prediction", "Attraction Recommendations", "ML Training & Results"]:
        assert f'("{page}"' in sidebar

def test_sidebar_remains_the_persistent_navigation():
    assert "def render_top_navigation" not in SOURCE
    assert "sidebar_nav_" in SOURCE

def test_sidebar_expanded_by_default():
    assert 'initial_sidebar_state="expanded"' in SOURCE

def test_source_compiles():
    ast.parse(SOURCE)
