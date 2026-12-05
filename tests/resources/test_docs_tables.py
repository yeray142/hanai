"""Keep the encoder comparison tables in docs/guide/resources.md in sync with the code.

To regenerate the tables after adding or changing an encoder, run::

    python tests/resources/test_docs_tables.py --write

and add new encoders to ``DOC_ENCODERS`` below.
"""

import re
import sys
from pathlib import Path

import pytest

from hanai.encoders import AmplitudeEncoder, AngleEncoder, FRQIEncoder, NEQREncoder
from hanai.resources import compare_encoders, resource_table

PAGE = Path(__file__).resolve().parents[2] / "docs" / "guide" / "resources.md"

# Encoders in the docs tables, by display name. Every grey-scale encoder belongs here.
DOC_ENCODERS = {
	"FRQIEncoder()": FRQIEncoder(),
	"NEQREncoder(8)": NEQREncoder(8),
	"NEQREncoder(2)": NEQREncoder(2),
	"AmplitudeEncoder()": AmplitudeEncoder(),
	"AngleEncoder()": AngleEncoder(),
}
SIZES = {"4x4": (4, 4), "8x8": (8, 8)}


def _pattern(label):
	return re.compile(
		rf"(<!-- resource-table:{label} -->\n)(.*?)(<!-- /resource-table:{label} -->)", re.S
	)


def render(label):
	return resource_table(compare_encoders(DOC_ENCODERS, SIZES[label]))


def write():
	text = PAGE.read_text(encoding="utf-8")
	for label in SIZES:
		text = _pattern(label).sub(lambda m: m.group(1) + render(label) + m.group(3), text)
	PAGE.write_text(text, encoding="utf-8")


@pytest.mark.skipif(not PAGE.is_file(), reason="docs folder not available")
@pytest.mark.parametrize("label", list(SIZES))
def test_docs_table_matches_code(label):
	match = _pattern(label).search(PAGE.read_text(encoding="utf-8"))
	assert match, f"markers for the {label} table are missing from {PAGE.name}"
	assert match.group(2) == render(label), (
		f"The {label} table in docs/guide/resources.md is out of date: "
		"run `python tests/resources/test_docs_tables.py --write`."
	)


if __name__ == "__main__":
	if "--write" in sys.argv:
		write()
		print(f"Updated {PAGE}")
	else:
		for label in SIZES:
			print(f"{label}:\n{render(label)}")
