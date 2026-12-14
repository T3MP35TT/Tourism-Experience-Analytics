"""Regression tests for render_table_panel's optional Streamlit dataframe height."""
from contextlib import nullcontext
from html import escape
from pathlib import Path
import ast

APP = Path(__file__).resolve().parents[1] / "app.py"
SOURCE = APP.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _load_render_table_panel(fake_st):
    node = next(
        item for item in TREE.body
        if isinstance(item, ast.FunctionDef) and item.name == "render_table_panel"
    )
    isolated = ast.Module(body=[node], type_ignores=[])
    namespace = {"st": fake_st, "escape": escape}
    exec(compile(isolated, str(APP), "exec"), namespace)
    return namespace["render_table_panel"]


class FakeStreamlit:
    def __init__(self):
        self.dataframe_calls = []

    def container(self, **kwargs):
        return nullcontext()

    def markdown(self, *args, **kwargs):
        pass

    def dataframe(self, data, **kwargs):
        self.dataframe_calls.append((data, kwargs))


def test_default_table_panel_omits_height_argument():
    fake = FakeStreamlit()
    render_table_panel = _load_render_table_panel(fake)
    data = object()

    render_table_panel("Test table", data)

    assert len(fake.dataframe_calls) == 1
    received_data, kwargs = fake.dataframe_calls[0]
    assert received_data is data
    assert kwargs == {"width": "stretch", "hide_index": True}
    assert "height" not in kwargs


def test_explicit_table_panel_height_is_forwarded():
    fake = FakeStreamlit()
    render_table_panel = _load_render_table_panel(fake)
    data = object()

    render_table_panel("Test table", data, height=360, hide_index=False)

    received_data, kwargs = fake.dataframe_calls[0]
    assert received_data is data
    assert kwargs == {"width": "stretch", "hide_index": False, "height": 360}
