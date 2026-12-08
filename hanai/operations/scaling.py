"""Scaling quantum images by powers of two with nearest-neighbour interpolation.

Position registers are big-endian, so the low-order qubits of each register pick a
pixel inside a block of neighbours. Scaling up appends fresh low-order qubits in
``|+>``: every old pixel is copied into a ``2^k x 2^k`` block (nearest-neighbour
up-sampling, as in Jiang and Wang, 2015, and Le et al., 2011). Scaling down keeps one
pixel per block by post-selecting the low-order qubits.

Both act only on position qubits, so they work for every encoding that stores the
position in basis states: FRQI, NEQR, GQIR, QUALPI and amplitude (QPIE) encodings.
"""

from typing import Sequence, Tuple

import pennylane as qml


def scale_up(new_row_wires: Sequence = (), new_col_wires: Sequence = ()):
	"""Enlarge the image ``2^a`` times vertically and ``2^b`` times horizontally.

	Pass ``a`` fresh row wires and ``b`` fresh column wires, all in ``|0>``. Each gets
	one Hadamard, which makes it a new least significant bit of its axis, so every pixel
	``(y, x)`` becomes the block ``(2^a y + i, 2^b x + j)``: nearest-neighbour
	interpolation, the same as ``np.kron(image, np.ones((2**a, 2**b)))``.

	The enlarged image's position registers are the old register followed by its new
	wires. Read it back with an encoder for the bigger shape on the wires in that order:
	for FRQI ``[colour, *rows, *new_rows, *cols, *new_cols]``, for NEQR and GQIR the
	intensity register first. The state stays normalised, so FRQI and amplitude
	encodings decode exactly, with no post-selection and ``a + b`` gates.

	Args:
		new_row_wires: Fresh wires that become the new low-order row bits.
		new_col_wires: Fresh wires that become the new low-order column bits.

	Raises:
		ValueError: If no wires are given.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import FRQIEncoder
		>>> from hanai.operations import scale_up
		>>> image = np.array([[0.0, 0.5], [0.75, 1.0]])
		>>> encoder = FRQIEncoder()
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(image, [0, 1, 3])  # colour, row bit, column bit
		...     scale_up([2], [4])  # new low-order row and column bits
		...     return encoder.measure(range(5))
		>>> np.allclose(encoder.decode(circuit(), (4, 4)), np.kron(image, np.ones((2, 2))))
		True
	"""
	wires = [*new_row_wires, *new_col_wires]
	if not wires:
		raise ValueError("scale_up needs at least one new row or column wire.")
	for wire in wires:
		qml.Hadamard(wires=wire)


def _low_bits(register: Sequence, factor: int, name: str) -> Tuple[list, list]:
	register = list(register)
	if factor < 1 or factor & (factor - 1):
		raise ValueError(f"{name} factors must be powers of two, got {factor}.")
	k = factor.bit_length() - 1
	if k > len(register):
		raise ValueError(
			f"Cannot scale a {2 ** len(register)}-pixel axis down by {factor}."
		)
	return register[: len(register) - k], register[len(register) - k:]


def scale_down(
	row_wires: Sequence,
	col_wires: Sequence,
	rows: int = 2,
	cols: int = 2,
	offset: Tuple[int, int] = (0, 0),
) -> Tuple[list, list]:
	"""Shrink the image ``rows`` times vertically and ``cols`` times horizontally.

	Nearest-neighbour down-sampling: of every ``rows x cols`` block, keep the pixel at
	``offset`` within the block, the same as ``image[oy::rows, ox::cols]``. The
	low-order qubits of each register are measured with post-selection on the offset's
	bits, so the remaining state is exactly the smaller image on the high-order wires
	(the measured wires stay in the offset's basis state).

	Post-selection keeps a fraction ``1 / (rows * cols)`` of the shots for FRQI, NEQR,
	GQIR and QUALPI (for amplitude encodings it is the kept pixels' share of the
	image's energy). On a simulator PennyLane renormalises the result, so return
	probabilities (``encoder.measure`` on the kept wires); ``qml.state()`` is not
	available after post-selection.

	Args:
		row_wires: The big-endian row register.
		col_wires: The big-endian column register.
		rows: Vertical factor, a power of two (1 keeps every row).
		cols: Horizontal factor, a power of two (1 keeps every column).
		offset: ``(oy, ox)``, which pixel of each block to keep.

	Returns:
		``(kept_row_wires, kept_col_wires)``: the position registers of the smaller
		image.

	Raises:
		ValueError: If a factor is not a power of two, is larger than the axis, or the
			offset lies outside the block.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import FRQIEncoder
		>>> from hanai.operations import frqi_position_registers, scale_down
		>>> image = np.arange(16).reshape(4, 4) / 15
		>>> encoder = FRQIEncoder()
		>>> wires = list(range(5))
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(image, wires)
		...     kept_rows, kept_cols = scale_down(*frqi_position_registers(wires))
		...     return encoder.measure([wires[0], *kept_rows, *kept_cols])
		>>> np.allclose(encoder.decode(circuit(), (2, 2)), image[::2, ::2])
		True
	"""
	kept_rows, low_rows = _low_bits(row_wires, int(rows), "scale_down")
	kept_cols, low_cols = _low_bits(col_wires, int(cols), "scale_down")
	oy, ox = (int(v) for v in offset)
	if not (0 <= oy < rows and 0 <= ox < cols):
		raise ValueError(f"offset {offset} lies outside the {rows} x {cols} block.")
	for wires, value in ((low_rows, oy), (low_cols, ox)):
		for i, wire in enumerate(wires):
			qml.measure(wire, postselect=(value >> (len(wires) - 1 - i)) & 1)
	return kept_rows, kept_cols
