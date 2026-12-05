"""Run the Python code blocks of the README and user guide, so the docs cannot drift from the code.

Blocks of one page run in order in a shared namespace, as a reader would run them.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = [
    "README.md",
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
