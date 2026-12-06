"""Cyclic translation of quantum images by modular addition on the position registers.

Shifting an image by ``(rows, cols)`` maps the basis state ``|r>|c>`` to
``|r + rows mod 2^m>|c + cols mod 2^n>``, so pixels that leave one edge come back on the
opposite edge, exactly like :func:`numpy.roll`. Each register gets one in-place
:class:`pennylane.Adder` (a QFT-based adder, Draper 2000), which needs no work wires.
It works for any encoding that stores pixel coordinates in computational basis states
(FRQI, NEQR, GQIR, amplitude encoding), and the image does not need to be square.
"""

from typing import Sequence

import pennylane as qml


def _shift(wires: Sequence, amount: int):
	wires = list(wires)
	if not wires:
		raise ValueError("translate needs a non-empty position register to shift.")
	k = int(amount) % (2 ** len(wires))
	if k:
		qml.Adder(k, x_wires=wires)


def translate(row_wires: Sequence, col_wires: Sequence, rows: int = 0, cols: int = 0):
	"""Shift the image cyclically by ``rows`` down and ``cols`` right, like ``np.roll``.

	The result matches ``np.roll(image, (rows, cols), axis=(0, 1))``: negative values shift
	up or left, and pixels wrap around the edges. Shifts are taken modulo the image size,
	so a shift by a whole image is the identity and adds no gates.

	Args:
		row_wires: the big-endian row register, from a ``*_position_registers`` helper.
		col_wires: the big-endian column register.
		rows: rows to shift down (negative shifts up).
		cols: columns to shift right (negative shifts left).
	"""
	_shift(row_wires, rows)
	_shift(col_wires, cols)
