"""Run the Python code blocks of the README and user guide, so the docs cannot drift from the code.

Blocks of one page run in order in a shared namespace, as a reader would run them.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = [
    "README.md",
    "docs/index.md",
    "docs/quickstart.md",
    "docs/guide/encoders.md",
    "docs/guide/colour.md",
    "docs/guide/operations.md",
    "docs/guide/qnn.md",
    "docs/guide/layers.md",
    "docs/guide/resources.md",
]


@pytest.mark.skipif(not (ROOT / "docs").is_dir(), reason="docs folder not available")
@pytest.mark.parametrize("page", PAGES)
def test_page_snippets_run(page):
    source = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", source, re.S)
    assert blocks, f"no Python blocks found in {page}"
    namespace = {}
    for block in blocks:
        exec(compile(block, str(ROOT / page), "exec"), namespace)


NOTEBOOKS = ["examples/encoder_gallery.ipynb"]


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_notebook_code_runs(notebook, monkeypatch):
    """Run the notebook's code cells in order (plots go to a non-interactive backend)."""
    import json

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    path = ROOT / notebook
    if not path.is_file():
        pytest.skip("examples folder not available")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    namespace = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
