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
	"""Mirror the image left-right: pixel column ``x`` maps to ``2^n - 1 - x``.

	One ``X`` gate per column qubit, the same as ``np.fliplr`` on the image.

	Args:
		col_wires: The column register (most significant bit first).
	"""
	for wire in col_wires:
		qml.PauliX(wires=wire)


def flip_vertical(row_wires: Sequence):
	"""Mirror the image top-bottom: pixel row ``y`` maps to ``2^n - 1 - y``.

	One ``X`` gate per row qubit, the same as ``np.flipud`` on the image.

	Args:
		row_wires: The row register (most significant bit first).
	"""
	for wire in row_wires:
		qml.PauliX(wires=wire)


def transpose(row_wires: Sequence, col_wires: Sequence):
	"""Transpose the image (reflect across the main diagonal) by swapping the registers.

	One ``SWAP`` per pair of row and column qubits, the same as ``np.transpose``.

	Args:
		row_wires: The row register (most significant bit first).
		col_wires: The column register (most significant bit first), the same size as
			``row_wires``.

	Raises:
		ValueError: If the registers differ in size (the image is not square).
	"""
	_check_square(row_wires, col_wires)
	for r, c in zip(row_wires, col_wires):
		qml.SWAP(wires=[r, c])


def rotate_180(row_wires: Sequence, col_wires: Sequence):
	"""Rotate the image by 180 degrees: :func:`flip_vertical` then :func:`flip_horizontal`.

	The same as ``np.rot90(image, 2)``. Works on rectangular images too.

	Args:
		row_wires: The row register (most significant bit first).
		col_wires: The column register (most significant bit first), the same size as
			``row_wires``.
	"""
	flip_vertical(row_wires)
	flip_horizontal(col_wires)


def rotate_90(row_wires: Sequence, col_wires: Sequence, clockwise: bool = False):
	"""Rotate the image by 90 degrees (counter-clockwise by default).

	Counter-clockwise, ``out[i, j] = in[j, N-1-i]`` (the same as ``np.rot90``), built
	as a horizontal flip followed by a transpose. Clockwise uses a vertical flip
	instead (``np.rot90(image, -1)``).

	Args:
		row_wires: The row register (most significant bit first).
		col_wires: The column register (most significant bit first), the same size as
			``row_wires``.
		clockwise: Rotate clockwise instead.

	Raises:
		ValueError: If the registers differ in size (the image is not square).

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import FRQIEncoder, state_to_image
		>>> from hanai.operations import frqi_position_registers, rotate_90
		>>> image = np.array([[0.0, 0.25], [0.5, 1.0]])
		>>> encoder = FRQIEncoder()
		>>> wires = list(range(encoder.num_wires(image.shape)))
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(image, wires)
		...     rotate_90(*frqi_position_registers(wires))
		...     return qml.state()
		>>> np.allclose(state_to_image(encoder, circuit(), image.shape), np.rot90(image))
		True
	"""
	_check_square(row_wires, col_wires)
	if clockwise:
		flip_vertical(row_wires)
	else:
		flip_horizontal(col_wires)
	transpose(row_wires, col_wires)


def rotate(row_wires: Sequence, col_wires: Sequence, quarter_turns: int):
	"""Rotate counter-clockwise by ``quarter_turns * 90`` degrees.

	The same as ``np.rot90(image, quarter_turns)``; negative values turn clockwise and
	multiples of 4 add no gates.

	Args:
		row_wires: The row register (most significant bit first).
		col_wires: The column register (most significant bit first), the same size as
			``row_wires``.
		quarter_turns: Number of counter-clockwise quarter turns.

	Raises:
		ValueError: If an odd number of turns is asked for on a non-square image.
	"""
	k = quarter_turns % 4
	if k == 1:
		rotate_90(row_wires, col_wires)
	elif k == 2:
		rotate_180(row_wires, col_wires)
	elif k == 3:
		rotate_90(row_wires, col_wires, clockwise=True)
