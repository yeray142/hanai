"""Keep the encoder comparison tables in docs/guide/resources.md in sync with the code.

To regenerate the tables after adding or changing an encoder, run::

    python tests/resources/test_docs_tables.py --write

and add new encoders to ``GREY_ENCODERS``, ``ODD_SIZE_ENCODERS`` or ``COLOUR_ENCODERS`` below.

Rows of low-rank encoders (``rank=`` in the name) are compared with a 5% tolerance on
their counts. Their general-unitary isometries are decomposed numerically (quantum
Shannon decomposition), and which near-zero rotations get pruned depends on the NumPy
and SciPy build: the same code gives e.g. depth 282 on one CI runner and 291 on another.
Every other row, and the qubit column, must match exactly.
"""

import re
import sys
from pathlib import Path

import pytest

from hanai.encoders import (
	AmplitudeEncoder,
	AngleEncoder,
	BRQIEncoder,
	FRQIEncoder,
	GQIREncoder,
	MCQIEncoder,
	NCQIEncoder,
	NEQREncoder,
	QSMCEncoder,
	QUALPIEncoder,
	QubitLatticeEncoder,
	RealKetEncoder,
)
from hanai.resources import compare_encoders, resource_table

PAGE = Path(__file__).resolve().parents[2] / "docs" / "guide" / "resources.md"

# Encoders in the docs tables, by display name. Every grey-scale encoder belongs in
# GREY_ENCODERS and every colour (channel-first) encoder in COLOUR_ENCODERS.
GREY_ENCODERS = {
	"FRQIEncoder()": FRQIEncoder(),
	"NEQREncoder(8)": NEQREncoder(8),
	"NEQREncoder(2)": NEQREncoder(2),
	"BRQIEncoder(8)": BRQIEncoder(8),
	"BRQIEncoder(2)": BRQIEncoder(2),
	"GQIREncoder(8)": GQIREncoder(8),
	"GQIREncoder(2)": GQIREncoder(2),
	"QUALPIEncoder(8)": QUALPIEncoder(8),
	"AmplitudeEncoder()": AmplitudeEncoder(),
	"RealKetEncoder()": RealKetEncoder(),
	"AngleEncoder()": AngleEncoder(),
	"QubitLatticeEncoder()": QubitLatticeEncoder(),
}
# Image sizes that are not powers of two, where GQIR's per-axis registers differ from NEQR.
ODD_SIZE_ENCODERS = {
	"FRQIEncoder()": FRQIEncoder(),
	"NEQREncoder(8)": NEQREncoder(8),
	"GQIREncoder(8)": GQIREncoder(8),
	"AmplitudeEncoder()": AmplitudeEncoder(),
}
COLOUR_ENCODERS = {
	"MCQIEncoder()": MCQIEncoder(),
	"NCQIEncoder(8)": NCQIEncoder(8),
	"NCQIEncoder(2)": NCQIEncoder(2),
	"QSMCEncoder()": QSMCEncoder(),
}
# Low-rank (Schmidt-compressed) encoders next to their exact versions.
LOW_RANK_ENCODERS = {
	"FRQIEncoder()": FRQIEncoder(),
	"FRQIEncoder(rank=1)": FRQIEncoder(rank=1),
	"FRQIEncoder(rank=2)": FRQIEncoder(rank=2),
	"FRQIEncoder(rank=4)": FRQIEncoder(rank=4),
	"NEQREncoder(2)": NEQREncoder(2),
	"NEQREncoder(2, rank=2)": NEQREncoder(2, rank=2),
	"NEQREncoder(2, rank=4)": NEQREncoder(2, rank=4),
	"AmplitudeEncoder()": AmplitudeEncoder(),
	"AmplitudeEncoder(rank=2)": AmplitudeEncoder(rank=2),
}
# Table label -> (encoders, image shape). 8x8 RGB is left out: it takes about a minute.
TABLES = {
	"4x4": (GREY_ENCODERS, (4, 4)),
	"8x8": (GREY_ENCODERS, (8, 8)),
	"5x3": (ODD_SIZE_ENCODERS, (5, 3)),
	"rgb-4x4": (COLOUR_ENCODERS, (3, 4, 4)),
	"low-rank-8x8": (LOW_RANK_ENCODERS, (8, 8)),
}


def _pattern(label):
	return re.compile(
		rf"(<!-- resource-table:{label} -->\n)(.*?)(<!-- /resource-table:{label} -->)", re.S
	)


def render(label):
	encoders, shape = TABLES[label]
	return resource_table(compare_encoders(encoders, shape))


def write():
	text = PAGE.read_text(encoding="utf-8")
	for label in TABLES:
		text = _pattern(label).sub(lambda m: m.group(1) + render(label) + m.group(3), text)
	PAGE.write_text(text, encoding="utf-8")


@pytest.mark.skipif(not PAGE.is_file(), reason="docs folder not available")
@pytest.mark.parametrize("label", list(TABLES))
def test_docs_table_matches_code(label):
	match = _pattern(label).search(PAGE.read_text(encoding="utf-8"))
	assert match, f"markers for the {label} table are missing from {PAGE.name}"
	documented, current = match.group(2), render(label)
	hint = (
		f"The {label} table in docs/guide/resources.md is out of date: "
		"run `python tests/resources/test_docs_tables.py --write`."
	)
	doc_rows, code_rows = _rows(documented), _rows(current)
	assert [r[0] for r in doc_rows] == [r[0] for r in code_rows], hint
	for doc_row, code_row in zip(doc_rows, code_rows):
		if "rank=" not in doc_row[0]:
			assert doc_row == code_row, f"{hint}\n{doc_row}\n{code_row}"
			continue
		assert doc_row[1] == code_row[1], hint  # qubits are exact
		for doc_cell, code_cell in zip(doc_row[2:], code_row[2:]):
			assert abs(int(doc_cell) - int(code_cell)) <= LOW_RANK_TOLERANCE * int(doc_cell), (
				f"{hint}\n{doc_row}\n{code_row}"
			)


#: Relative tolerance on the counts of low-rank rows (see the module docstring).
LOW_RANK_TOLERANCE = 0.05


def _rows(table: str) -> list:
	"""The table's body rows as lists of stripped cells (header and rule skipped)."""
	lines = [line for line in table.splitlines() if line.startswith("|")]
	return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


if __name__ == "__main__":
	if "--write" in sys.argv:
		write()
		print(f"Updated {PAGE}")
	else:
		for label in TABLES:
			print(f"{label}:\n{render(label)}")
