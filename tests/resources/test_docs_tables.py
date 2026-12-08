"""Keep the encoder comparison tables in docs/guide/resources.md in sync with the code.

To regenerate the tables after adding or changing an encoder, run::

    python tests/resources/test_docs_tables.py --write

and add new encoders to ``GREY_ENCODERS``, ``ODD_SIZE_ENCODERS`` or ``COLOUR_ENCODERS`` below.
"""

import re
import sys
from pathlib import Path

import pytest

from hanai.encoders import (
	AmplitudeEncoder,
	AngleEncoder,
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
	assert match.group(2) == render(label), (
		f"The {label} table in docs/guide/resources.md is out of date: "
		"run `python tests/resources/test_docs_tables.py --write`."
	)


if __name__ == "__main__":
	if "--write" in sys.argv:
		write()
		print(f"Updated {PAGE}")
	else:
		for label in TABLES:
			print(f"{label}:\n{render(label)}")
