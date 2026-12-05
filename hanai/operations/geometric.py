"""Geometric transformations of quantum images through position-qubit permutations.

All operations act only on the position registers, so they work for any encoding that
stores pixel coordinates in computational basis states (FRQI, NEQR, amplitude encoding).
Use :func:`hanai.operations.frqi_position_registers` or
:func:`hanai.operations.neqr_position_registers` to obtain ``row_wires`` and ``col_wires``.

Every transformation is a permutation of basis states built from X and SWAP gates only,
so its depth is O(n) for a 2^n x 2^n image, with no ancillas and no multi-controlled gates.
"""

from typing import Sequence

import pennylane as qml


def _check_square(row_wires: Sequence, col_wires: Sequence):
	if len(row_wires) != len(col_wires):
		raise ValueError(
			"This operation needs a square image: row and column registers must have "
			f"the same size, got {len(row_wires)} and {len(col_wires)}."
		)


def flip_horizontal(col_wires: Sequence):
	"""Mirror the image left-right: pixel column ``x`` maps to ``2^n - 1 - x``."""
	for wire in col_wires:
		qml.PauliX(wires=wire)


def flip_vertical(row_wires: Sequence):
	"""Mirror the image top-bottom: pixel row ``y`` maps to ``2^n - 1 - y``."""
	for wire in row_wires:
		qml.PauliX(wires=wire)


def transpose(row_wires: Sequence, col_wires: Sequence):
	"""Transpose the image (reflect across the main diagonal) by swapping the registers."""
	_check_square(row_wires, col_wires)
	for r, c in zip(row_wires, col_wires):
		qml.SWAP(wires=[r, c])


def rotate_180(row_wires: Sequence, col_wires: Sequence):
	"""Rotate the image by 180 degrees."""
	flip_vertical(row_wires)
	flip_horizontal(col_wires)


def rotate_90(row_wires: Sequence, col_wires: Sequence, clockwise: bool = False):
	"""Rotate the image by 90 degrees (counter-clockwise by default).

	Counter-clockwise: ``out[i, j] = in[j, N-1-i]``, i.e. ``|r>|c> -> |N-1-c>|c'=r>``,
	built as a horizontal flip followed by a transpose. Clockwise uses a vertical flip.
	"""
	_check_square(row_wires, col_wires)
	if clockwise:
		flip_vertical(row_wires)
	else:
		flip_horizontal(col_wires)
	transpose(row_wires, col_wires)


def rotate(row_wires: Sequence, col_wires: Sequence, quarter_turns: int):
	"""Rotate counter-clockwise by ``quarter_turns * 90`` degrees (negative values turn clockwise)."""
	k = quarter_turns % 4
	if k == 1:
		rotate_90(row_wires, col_wires)
	elif k == 2:
		rotate_180(row_wires, col_wires)
	elif k == 3:
		rotate_90(row_wires, col_wires, clockwise=True)
