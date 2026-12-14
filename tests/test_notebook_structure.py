from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "Tourism_Experience_Analytics_Advanced_Model_Tournament.ipynb"


def test_notebook_follows_real_world_analyst_workflow():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    headings = [cell.source.strip() for cell in notebook.cells if cell.cell_type == "markdown"]
    required = [
        "## 1. Business understanding",
        "## 3. Data understanding and source inspection",
        "## 4. Data cleaning and preparation",
        "## 5. Export cleaned datasets",
        "## 6. Feature engineering",
        "## 7. Exploratory data analysis",
        "## 8. Predictive machine learning",
        "## 9. Attraction recommendation system",
        "## 11. Conclusion and business recommendations",
    ]
    positions = [next(i for i, text in enumerate(headings) if text.startswith(item)) for item in required]
    assert positions == sorted(positions)


def test_notebook_code_cells_are_short_and_focused():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    assert max(len(cell.source.splitlines()) for cell in code_cells) <= 20


def test_notebook_exports_fifteen_charts_to_reports_charts():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    exports = [line for line in source.splitlines() if "export_chart(fig, \"" in line]
    assert len(exports) == 15
    assert 'CHARTS_DIR = REPORTS_DIR / "charts"' in source
