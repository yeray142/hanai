"""Fully quantum edge detection on NEQR images (Sun, arXiv:2604.23535, 2026).

The NEQR intensity register holds each pixel value exactly, so edges can be found with
reversible arithmetic instead of amplitude interference (compare :func:`qhed`). For every
direction the circuit

1. loads the neighbour's intensity ``I(p + e)`` into a second register: a cyclic shift of
   the position register, the NEQR loading oracle, and the inverse shift;
2. computes the exact difference ``I(p + e) - I(p)`` in place with a two's-complement
   Cuccaro ripple-carry subtractor, keeping its sign in a separate qubit;
3. thresholds the result in place with the Quantum Partitioning Algorithm (QPA): an
   ancilla in ``|+>`` takes a phase flip from one multi-controlled ``Z`` per block of
   values ``>= T``, and a Hadamard turns the phase into a bit;
4. uncomputes the difference and the neighbour register so they can be reused.

The paper places every edge on the darker pixel of the pair (its direction-aware shift).
Here that is done by testing each pixel against both of its neighbours along an axis: a
pixel is an edge when one of them is brighter by at least ``T`` grey levels. This gives
the same edge set as the paper's shifted copy, without moving the position register or
duplicating pixels, so the flags of both axes can be ORed into one output qubit on the
same pixel. Taking the signed difference (``s = 0`` and ``|d| >= T``) also makes the
paper's absolute-value step unnecessary, and the difference fits in the ``q`` qubits of
the neighbour register plus one sign qubit.
"""

from typing import Any, Optional, Sequence

import numpy as np
import pennylane as qml

from .edge_detection import decrement

_DIRECTIONS = ("horizontal", "vertical", "both")


def _bits(value: int, width: int) -> list:
	return [(value >> (width - 1 - i)) & 1 for i in range(width)]


def _levels(image: Any, intensity_bits: int) -> np.ndarray:
	"""Grey levels ``round(x * (2^q - 1))`` of ``image``, exactly as NEQR stores them."""
	if hasattr(image, "detach"):
		image = image.detach().cpu().numpy()
	return np.rint(np.asarray(image, dtype=np.float64) * (2 ** intensity_bits - 1)).astype(int)


def _load(levels: np.ndarray, position_wires: Sequence, target_wires: Sequence):
	"""NEQR loading oracle ``|k>|t> -> |k>|t XOR I_k>`` (no Hadamards on the position)."""
	n, q = len(position_wires), len(target_wires)
	for k, value in enumerate(levels.ravel()):
		ctrl = _bits(k, n)
		for b, bit in enumerate(_bits(int(value), q)):
			if bit:
				qml.MultiControlledX(wires=[*position_wires, target_wires[b]], control_values=ctrl)


def _increment(wires: Sequence):
	qml.adjoint(decrement)(wires)


def _maj(c, b, a):
	qml.CNOT(wires=[a, b])
	qml.CNOT(wires=[a, c])
	qml.Toffoli(wires=[c, b, a])


def _uma(c, b, a):
	qml.Toffoli(wires=[c, b, a])
	qml.CNOT(wires=[a, c])
	qml.CNOT(wires=[c, b])


def _cuccaro_add(a_wires: Sequence, b_wires: Sequence, carry, carry_out):
	"""Cuccaro ripple-carry adder: ``b <- a + b + carry mod 2^q``, ``carry_out ^= overflow``.

	Registers are most significant bit first; ``a`` and ``carry`` are restored.
	"""
	a, b = list(a_wires)[::-1], list(b_wires)[::-1]  # least significant bit first
	n = len(a)
	_maj(carry, b[0], a[0])
	for i in range(1, n):
		_maj(a[i - 1], b[i], a[i])
	qml.CNOT(wires=[a[-1], carry_out])
	for i in range(n - 1, 0, -1):
		_uma(a[i - 1], b[i], a[i])
	_uma(carry, b[0], a[0])


def _subtract(a_wires: Sequence, b_wires: Sequence, carry, nonnegative):
	"""``b <- b - a mod 2^q`` and ``nonnegative ^= [b >= a]``, in two's complement.

	``b - a = b + NOT(a) + 1``: flip ``a``, add it with the carry-in set to 1, and the
	adder's carry-out is 1 exactly when there is no borrow. ``a`` and ``carry`` (in ``|0>``)
	are restored.
	"""
	for w in a_wires:
		qml.PauliX(wires=w)
	qml.PauliX(wires=carry)
	_cuccaro_add(a_wires, b_wires, carry, nonnegative)
	qml.PauliX(wires=carry)
	for w in a_wires:
		qml.PauliX(wires=w)


def quantum_partition(
	value_wires: Sequence,
	threshold: int,
	output,
	control_wires: Sequence = (),
	control_values: Optional[Sequence[int]] = None,
):
	"""Quantum Partitioning Algorithm: flip ``output`` when the register value is ``>= threshold``.

	The thresholding step of Sun (arXiv:2604.23535). ``output`` is put in ``|+>``; the Fast
	Threshold Phase Oracle flips the phase of every value ``s >= T`` with one
	multi-controlled ``Z`` per block of such values (a block for each 0 bit of ``T``: equal
	higher bits, a 1 there, anything below, plus ``s = T`` itself), each with at most
	``len(value_wires)`` controls; a final Hadamard maps the phase to the bit. No threshold
	register or comparator is needed, and ``value_wires`` are left unchanged.

	Args:
		value_wires: The register to compare, most significant bit first.
		threshold: The classical threshold ``T``, a non-negative integer. ``T = 0`` flips
			``output`` always, ``T >= 2^len(value_wires)`` never.
		output: The wire to flip (any basis state; it is XORed with the result).
		control_wires: Extra wires that must hold ``control_values`` for the flip.
		control_values: Values of ``control_wires``; all 1 by default.

	Raises:
		ValueError: If ``threshold`` is negative or the control values do not match the
			control wires.

	Example:
		>>> import pennylane as qml
		>>> from hanai.operations import quantum_partition
		>>> @qml.qnode(qml.device("default.qubit", wires=4))
		... def at_least_5(value):
		...     qml.BasisState(value, wires=[0, 1, 2])
		...     quantum_partition([0, 1, 2], 5, output=3)
		...     return qml.probs(wires=3)
		>>> [int(at_least_5([int(b) for b in f"{v:03b}"])[1].round()) for v in range(8)]
		[0, 0, 0, 0, 0, 1, 1, 1]
	"""
	value_wires, control_wires = list(value_wires), list(control_wires)
	threshold = int(threshold)
	if threshold < 0:
		raise ValueError(f"threshold must be non-negative, got {threshold}")
	control_values = [1] * len(control_wires) if control_values is None else list(control_values)
	if len(control_values) != len(control_wires):
		raise ValueError("control_values must have one entry per control wire.")
	q = len(value_wires)
	if threshold >= 2 ** q:
		return

	blocks = []  # (number of leading value bits fixed, their values)
	if threshold == 0:
		blocks.append((0, []))
	else:
		t = _bits(threshold, q)
		blocks += [(i + 1, [*t[:i], 1]) for i in range(q) if t[i] == 0]
		blocks.append((q, t))

	qml.Hadamard(wires=output)
	for length, values in blocks:
		controls = [*control_wires, *value_wires[:length]]
		if controls:
			qml.ctrl(qml.PauliZ(wires=output), control=controls, control_values=[*control_values, *values])
		else:
			qml.PauliZ(wires=output)
	qml.Hadamard(wires=output)


def neqr_edge_num_work_wires(intensity_bits: int, direction: str = "both", wrap: bool = False) -> int:
	"""Number of work wires :func:`neqr_edge_detector` needs.

	``q`` for the neighbour intensity, one carry, one sign, one flag per tested neighbour
	(two per axis), one output, and one boundary qubit unless ``wrap=True``.

	Args:
		intensity_bits: The NEQR intensity register size ``q``.
		direction: ``"horizontal"``, ``"vertical"`` or ``"both"``.
		wrap: Whether the detector compares across the image border.

	Returns:
		``q + 3 + 2 * axes + (0 if wrap else 1)``.

	Example:
		>>> from hanai.operations import neqr_edge_num_work_wires
		>>> neqr_edge_num_work_wires(4)
		12
	"""
	if direction not in _DIRECTIONS:
		raise ValueError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
	axes = 2 if direction == "both" else 1
	return intensity_bits + 3 + 2 * axes + (0 if wrap else 1)


def neqr_edge_detector(
	image: Any,
	intensity_wires: Sequence,
	row_wires: Sequence,
	col_wires: Sequence,
	work_wires: Sequence,
	threshold_level: int,
	direction: str = "both",
	wrap: bool = False,
):
	"""Mark the edge pixels of an NEQR image in an output qubit (Sun, arXiv:2604.23535).

	Apply it after :class:`~hanai.encoders.NEQREncoder` has loaded ``image``. Each pixel
	``p`` is compared with its two neighbours along each chosen axis: with cyclic shifts,
	the NEQR oracle, an exact subtractor and :func:`quantum_partition`, a flag is set when
	``I(neighbour) - I(p) >= threshold_level`` grey levels, so edges sit on the darker side
	of every intensity step. The flags are ORed into the output qubit; the neighbour,
	difference and sign registers are uncomputed back to ``|0>``. Measuring the output
	together with the position register gives the edge map: every position seen with
	``output = 1`` is an edge pixel.

	The image is needed again because the neighbour intensities are loaded with the same
	oracle as the encoding; quantise it the same way (pass the same array and use
	``len(intensity_wires)`` as the encoder's ``intensity_bits``).

	Work wire layout (``q = len(intensity_wires)``): ``work_wires[:q]`` neighbour
	intensity, then carry, sign, the flags (two per axis), the output, and, unless
	``wrap``, a boundary qubit. :func:`neqr_edge_num_work_wires` gives the count.

	Args:
		image: The ``(2^a, 2^b)`` image the NEQR state holds, values in ``[0, 1]``.
		intensity_wires: The encoder's intensity register, most significant bit first.
		row_wires: Its row register (``a`` wires); see
			:func:`~hanai.operations.neqr_position_registers`.
		col_wires: Its column register (``b`` wires).
		work_wires: Fresh wires in ``|0>``, as many as :func:`neqr_edge_num_work_wires`.
		threshold_level: Minimum difference in grey levels, ``1 <= T <= 2^q - 1``.
		direction: ``"horizontal"`` (neighbours left and right: vertical edges),
			``"vertical"`` (above and below) or ``"both"``.
		wrap: Compare the first and last pixel of each line as neighbours (cyclic image).
			By default the boundary qubit switches those comparisons off.

	Returns:
		The output wire.

	Raises:
		ValueError: If the direction, threshold or wire counts are invalid.
	"""
	intensity, rows, cols, work = list(intensity_wires), list(row_wires), list(col_wires), list(work_wires)
	q = len(intensity)
	if direction not in _DIRECTIONS:
		raise ValueError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
	if not 1 <= int(threshold_level) <= 2 ** q - 1:
		raise ValueError(f"threshold_level must be between 1 and {2 ** q - 1}, got {threshold_level}")
	needed = neqr_edge_num_work_wires(q, direction, wrap)
	if len(work) != needed:
		raise ValueError(f"neqr_edge_detector needs {needed} work wires, got {len(work)}")
	levels = _levels(image, q)
	if levels.size != 2 ** (len(rows) + len(cols)):
		raise ValueError("image size does not match the row and column registers.")

	neighbour, carry, sign = work[:q], work[q], work[q + 1]
	n_flags = 4 if direction == "both" else 2
	flags = work[q + 2: q + 2 + n_flags]
	output = work[q + 2 + n_flags]
	boundary = None if wrap else work[q + 3 + n_flags]
	position = [*rows, *cols]

	axes = {"horizontal": [cols], "vertical": [rows], "both": [cols, rows]}[direction]
	comparisons = [(axis, step) for axis in axes for step in (+1, -1)]

	def shift(axis, step):
		(_increment if step > 0 else decrement)(axis)

	def mark_boundary(axis, step):
		# boundary = 1 except on the last (step +1) or first (step -1) pixel of the line.
		qml.PauliX(wires=boundary)
		qml.MultiControlledX(wires=[*axis, boundary], control_values=[1 if step > 0 else 0] * len(axis))

	def compute_difference(axis, step):
		shift(axis, step)
		_load(levels, position, neighbour)  # neighbour = I(p + step)
		shift(axis, -step)
		_subtract(intensity, neighbour, carry, sign)  # neighbour = I(p+step) - I(p), sign = [>= 0]

	for flag, (axis, step) in zip(flags, comparisons):
		compute_difference(axis, step)
		controls = [sign] if wrap else [sign, boundary]
		if not wrap:
			mark_boundary(axis, step)
		quantum_partition(neighbour, threshold_level, flag, control_wires=controls)
		if not wrap:
			qml.adjoint(mark_boundary)(axis, step)
		qml.adjoint(compute_difference)(axis, step)

	# output = OR(flags) = NOT AND(NOT flags)
	qml.MultiControlledX(wires=[*flags, output], control_values=[0] * len(flags))
	qml.PauliX(wires=output)
	return output


def neqr_edge_detection(
	image: Any,
	threshold: float,
	intensity_bits: int = 4,
	direction: str = "both",
	wrap: bool = False,
	device: Optional[str] = None,
) -> np.ndarray:
	"""Detect edges with the fully quantum NEQR algorithm and return a binary edge map.

	Encodes ``image`` with :class:`~hanai.encoders.NEQREncoder`, applies
	:func:`neqr_edge_detector`, simulates the circuit exactly and reads the positions whose
	output qubit is ``|1>``. A pixel is an edge when a neighbour along a chosen axis is
	brighter by at least ``threshold`` (a fraction of full scale), measured on the ``2^q``
	grey levels NEQR stores; edges lie on the darker side of each step, as in the paper.

	The circuit needs ``a + b + q + neqr_edge_num_work_wires(q, direction, wrap)`` qubits
	for a ``(2^a, 2^b)`` image (20 for 4x4 with ``q = 4``), so keep images and ``q`` small
	on a statevector simulator.

	Args:
		image: ``(2^a, 2^b)`` array or tensor with values in ``[0, 1]``, both sides ``>= 2``.
		threshold: Minimum intensity difference in ``(0, 1]``. It is rounded up to whole
			grey levels: an edge needs ``I_neighbour - I_p >= threshold * (2^q - 1)``.
		intensity_bits: NEQR intensity qubits ``q``. Defaults to 4 (16 grey levels).
		direction: ``"horizontal"`` (vertical edges), ``"vertical"`` (horizontal edges) or
			``"both"``.
		wrap: Treat the image as cyclic, comparing the first and last pixel of each line.
		device: PennyLane device name. Defaults to ``"default.qubit"``.

	Returns:
		Boolean array of the image's shape, ``True`` on edge pixels.

	Raises:
		ValueError: If the image is not 2D with power-of-two sides ``>= 2`` or the threshold
			is outside ``(0, 1]``.

	Example:
		>>> import numpy as np
		>>> from hanai.operations import neqr_edge_detection
		>>> image = np.array([[0.0, 0.0, 1.0, 1.0]] * 2)
		>>> neqr_edge_detection(image, threshold=0.5, intensity_bits=2).astype(int)
		array([[0, 1, 0, 0],
		       [0, 1, 0, 0]])
	"""
	from hanai.encoders import NEQREncoder

	shape = tuple(image.shape)
	if len(shape) != 2 or any(s < 2 or s & (s - 1) for s in shape):
		raise ValueError(f"image must be 2D with power-of-two sides >= 2, got {shape}")
	if not 0 < threshold <= 1:
		raise ValueError(f"threshold must be in (0, 1], got {threshold}")
	level = int(np.ceil(threshold * (2 ** intensity_bits - 1) - 1e-9))

	a, b = (int(np.log2(s)) for s in shape)
	encoder = NEQREncoder(intensity_bits)
	wires = list(range(encoder.num_wires(shape)))
	intensity, rows, cols = wires[:intensity_bits], wires[intensity_bits:intensity_bits + a], wires[intensity_bits + a:]
	n_work = neqr_edge_num_work_wires(intensity_bits, direction, wrap)
	work = list(range(len(wires), len(wires) + n_work))

	@qml.qnode(qml.device(device or "default.qubit", wires=len(wires) + n_work))
	def circuit():
		encoder(image, wires)
		out = neqr_edge_detector(image, intensity, rows, cols, work, level, direction, wrap)
		return qml.probs(wires=[out, *rows, *cols])

	probs = np.asarray(circuit()).reshape(2, *shape)
	return probs[1] > 0.5 / (shape[0] * shape[1])
