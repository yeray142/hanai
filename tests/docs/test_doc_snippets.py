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


TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("*.ipynb"))
LEVELS = {"beginner", "intermediate", "advanced"}


def _cells(path):
    import json

    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("notebook", TUTORIALS, ids=lambda p: p.stem)
def test_tutorial_runs(notebook):
    """Run the tutorial's code cells in order (plots go to a non-interactive backend).

    Cells tagged ``remove-cell`` (the Colab install cell) are skipped.
    """
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace = {}
    try:
        for cell in _cells(notebook)["cells"]:
            if cell["cell_type"] != "code" or "remove-cell" in cell.get("metadata", {}).get("tags", []):
                continue
            exec(compile("".join(cell["source"]), str(notebook), "exec"), namespace)
    finally:
        plt.close("all")


@pytest.mark.parametrize("notebook", TUTORIALS, ids=lambda p: p.stem)
def test_tutorial_is_ready_for_the_gallery(notebook):
    """Gallery metadata is complete, there is a title, and the outputs are saved."""
    nb = _cells(notebook)
    meta = nb["metadata"].get("hanai", {})
    assert meta.get("description"), "add a 'description' to the notebook's 'hanai' metadata"
    assert meta.get("level") in LEVELS, f"'level' must be one of {sorted(LEVELS)}"
    assert isinstance(meta.get("tags", []), list)
    first = "".join(nb["cells"][0]["source"])
    assert nb["cells"][0]["cell_type"] == "markdown" and first.startswith("# "), (
        "the first cell must be Markdown starting with a '# Title'"
    )
    code = [c for c in nb["cells"] if c["cell_type"] == "code" and "remove-cell" not in c.get("metadata", {}).get("tags", [])]
    assert all(c.get("execution_count") for c in code), (
        "run the notebook top to bottom and save it with its outputs (see docs/tutorials/contributing.md)"
    )
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, "the saved notebook contains an error output"


def test_tutorials_found():
    if not (ROOT / "docs").is_dir():
        pytest.skip("docs folder not available")
    assert len(TUTORIALS) >= 1
