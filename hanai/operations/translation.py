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


def _mark_below(wires: Sequence, bound: int, flag):
	"""Flip ``flag`` for every basis state ``|r>`` of ``wires`` with ``r < bound``.

	The set ``{r < bound}`` splits into one block per set bit of ``bound`` (equal higher
	bits, a 0 at that bit, anything below), so it needs at most ``len(wires)``
	multi-controlled ``X`` gates, each with fewer controls than the register has qubits.
	"""
	wires = list(wires)
	n = len(wires)
	if bound >= 2 ** n:
		qml.PauliX(wires=flag)
		return
	for i in range(n):
		bit = (bound >> (n - 1 - i)) & 1
		if bit:
			prefix = [(bound >> (n - 1 - j)) & 1 for j in range(i)]
			qml.MultiControlledX(wires=[*wires[: i + 1], flag], control_values=[*prefix, 0])


def _mark_wrapped(wires: Sequence, amount: int, flag):
	"""Flip ``flag`` on the positions that a cyclic shift by ``amount`` filled by wrapping."""
	size = 2 ** len(wires)
	if abs(amount) >= size:
		qml.PauliX(wires=flag)
	elif amount > 0:
		_mark_below(wires, amount, flag)  # rows 0 .. amount-1 came from the far edge
	else:
		_mark_below(wires, size + amount, flag)  # rows size-|amount| .. size-1 wrapped
		qml.PauliX(wires=flag)


def _shift_with_fill(axes, pixel_wires: Sequence, work_wires: Sequence, name: str):
	"""Shift each ``(register, amount)`` in ``axes`` and blank the pixels that wrapped.

	Every moving axis marks its wrapped positions in a flag wire; then the pixel
	register is swapped into a garbage register wherever any flag is set. The garbage
	register starts in ``|0...0>``, so those pixels become black (intensity 0, or the
	FRQI colour qubit in ``|0>``), and the old content ends up in the work wires.
	"""
	pixel_wires = list(pixel_wires)
	work_wires = list(work_wires)
	moving = [(list(w), int(a)) for w, a in axes if int(a) != 0]
	for w, _ in axes:
		if not list(w):
			raise ValueError(f"{name} needs non-empty position registers.")
	if not pixel_wires:
		raise ValueError(
			f"{name} needs the colour or intensity wires (pixel_wires) to blank the pixels "
			"that leave the image; amplitude encodings cannot be filled with black unitarily."
		)
	needed = len(pixel_wires) + len(axes)
	if len(work_wires) != needed:
		raise ValueError(
			f"{name} needs {needed} work wires in |0> (one flag per axis plus one per pixel "
			f"wire), got {len(work_wires)}."
		)
	overlap = set(work_wires) & (set(pixel_wires) | {w for r, _ in axes for w in r})
	if overlap:
		raise ValueError(f"work_wires must be fresh wires, but {sorted(overlap)} are image wires.")
	if not moving:
		return

	flags = work_wires[: len(moving)]
	garbage = work_wires[len(axes):]
	for (register, amount), flag in zip(moving, flags):
		k = amount % (2 ** len(register))
		if k:
			qml.Adder(k, x_wires=register)
		_mark_wrapped(register, amount, flag)

	# Swap wherever any flag is set: swap everywhere, then swap back where all are 0.
	for p, g in zip(pixel_wires, garbage):
		qml.SWAP(wires=[p, g])
		qml.ctrl(qml.SWAP(wires=[p, g]), control=flags, control_values=[0] * len(flags))


def translate_full(
	row_wires: Sequence,
	col_wires: Sequence,
	pixel_wires: Sequence,
	work_wires: Sequence,
	rows: int = 0,
	cols: int = 0,
):
	"""Shift the image by ``rows`` down and ``cols`` right, filling the gap with black.

	The non-cyclic ("full") translation of Wang et al. (2015): pixels that leave the
	image are dropped and the uncovered rows and columns become 0, like ``np.roll``
	followed by zeroing the wrapped band (``scipy.ndimage.shift`` with ``order=0`` and
	``cval=0``). Shifts of the whole image size or more leave a black image.

	The circuit is :func:`translate` followed by a clean-up: one flag wire per moving
	axis marks the positions that wrapped round (at most ``log2 N`` multi-controlled
	``X`` gates per axis, from a binary comparison with the shift), and the pixel wires
	are swapped into fresh garbage wires there. The image is then the reduced state of
	the encoder's wires: measure them as usual (``encoder.measure(wires)``) and the
	work wires are traced out, so ``encoder.decode`` returns the shifted image.

	Works for encodings with explicit colour or intensity qubits: FRQI (the colour
	qubit), NEQR, GQIR and QUALPI (the intensity register), and the colour encoders
	(every wire that is not a position wire). Amplitude encodings have no pixel wires
	to blank, so use :func:`translate` for them.

	Args:
		row_wires: the big-endian row register.
		col_wires: the big-endian column register.
		pixel_wires: the colour or intensity wires.
		work_wires: ``len(pixel_wires) + 2`` fresh wires in ``|0>``: two flags (row,
			column), then one garbage wire per pixel wire.
		rows: rows to shift down (negative shifts up).
		cols: columns to shift right (negative shifts left).

	Raises:
		ValueError: If a register is empty, there are no pixel wires, the number of
			work wires is wrong, or work wires overlap the image wires.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import NEQREncoder
		>>> from hanai.operations import neqr_position_registers, translate_full
		>>> image = np.array([[0.0, 1/3], [2/3, 1.0]])
		>>> encoder = NEQREncoder(intensity_bits=2)
		>>> wires = list(range(encoder.num_wires(image.shape)))
		>>> work = list(range(len(wires), len(wires) + 4))
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(image, wires)
		...     translate_full(*neqr_position_registers(wires, 2), wires[:2], work, cols=1)
		...     return encoder.measure(wires)
		>>> np.round(encoder.decode(circuit(), image.shape), 3)
		array([[0.   , 0.   ],
		       [0.   , 0.667]])
	"""
	_shift_with_fill(
		[(row_wires, rows), (col_wires, cols)], pixel_wires, work_wires, "translate_full"
	)
