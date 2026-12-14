from pathlib import Path
import ast


def _home_function_source():
    source_path = Path(__file__).resolve().parents[1] / 'app.py'
    source = source_path.read_text(encoding='utf-8')
    module = ast.parse(source)
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'render_home')
    return ast.get_source_segment(source, function)


def test_home_landing_page_is_project_information_not_a_chart_dashboard():
    source = _home_function_source()
    assert 'render_plotly(' not in source
    assert 'plotly_chart(' not in source
    assert 'px.bar(' not in source
    assert 'px.line(' not in source
    assert 'st.metric(' not in source


def test_home_landing_page_explains_project_and_structure():
    source = _home_function_source()
    for required in [
        'Project brief',
        'What the project delivers',
        'End-to-end project workflow',
        'Dataset and analytical scope',
        'Machine-learning workbench',
        'Project structure',
        'Technology stack',
        'Explore the workspace',
        'not a live booking or revenue system',
    ]:
        assert required in source


def test_home_navigation_includes_user_analysis_and_main_workspaces():
    source = _home_function_source()
    for page in [
        'Executive Overview', 'User Analysis', 'Tourism Explorer',
        'Attraction Performance', 'Attraction Recommendations',
        'Visit Mode Prediction', 'ML Training & Results'
    ]:
        assert page in source
