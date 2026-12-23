"""Reversible two-bit median network from Lü and Wu (arXiv:2612.14749, Listing 2)."""

from collections.abc import Sequence

import numpy as np
import pennylane as qml

from .neqr_edge_detection import _load


def _compare_exchange(x, y, scratch, flag):
	"""Flag x > y, restore the XOR scratch and swap iff the flag was set."""
	qml.MultiControlledX([x[0], y[0], flag], control_values=[1, 0])
	qml.CNOT([x[0], scratch])
	qml.CNOT([y[0], scratch])
	qml.MultiControlledX([scratch, x[1], y[1], flag], control_values=[0, 1, 0])
	qml.CNOT([x[0], scratch])
	qml.CNOT([y[0], scratch])
	for left, right in zip(x, y):
		qml.CSWAP([flag, left, right])


def quantum_median3(a: Sequence, b: Sequence, c: Sequence, work_wires: Sequence):
	"""Sort three unsigned two-bit registers in place, leaving their median in b.

	The scratch returns to zero. The flags retain the swap history, including
	on superpositions. To clear them, XOR the result into a fresh output and
	apply the adjoint of the network.

	Args:
		a: First register, most significant bit first.
		b: Second register in the same order.
		c: Third register in the same order.
		work_wires: Four clean wires, scratch followed by three flags.

	Returns:
		The two median wires as a tuple.

	Raises:
		ValueError: For incorrect widths or overlapping wires.
	"""
	if [len(reg) for reg in (a, b, c, work_wires)] != [2, 2, 2, 4]:
		raise ValueError("expected three two-bit registers and four work wires")
	if len(set([*a, *b, *c, *work_wires])) != 10:
		raise ValueError("all ten wires must be distinct")
	scratch, ab, bc, final = work_wires
	_compare_exchange(a, b, scratch, ab)
	_compare_exchange(b, c, scratch, bc)
	_compare_exchange(a, b, scratch, final)
	return tuple(b)


def _window(image, axis):
	"""Share the exact same preparation between simulation and cost accounting."""
	if hasattr(image, "detach"):
		image = image.detach().cpu().numpy()
	pixels = np.asarray(image, dtype=float)
	if pixels.ndim != 2 or any(s < 2 or s & (s - 1) for s in pixels.shape):
		raise ValueError("expected a 2D image with power-of-two sides >= 2")
	if not np.all((0 <= pixels) & (pixels <= 1)):
		raise ValueError("pixels must be finite and in [0, 1]")
	if axis not in (0, 1):
		raise ValueError("axis must be 0 or 1")
	levels = np.rint(3 * pixels).astype(int)
	position = list(range(10, 10 + (pixels.size.bit_length() - 1)))

	def prepare():
		for wire in position:
			qml.Hadamard(wire)
		# Compile three NEQR truth tables over the same address. Rolling the
		# classical tables avoids extra shift gates without hiding oracle costs.
		for offset, register in zip((1, 0, -1), _REGISTERS):
			_load(np.roll(levels, offset, axis), position, register)

	return prepare, position, pixels.shape


_REGISTERS = ((0, 1), (2, 3), (4, 5))
_WORK = (6, 7, 8, 9)


def neqr_median_filter(image, axis: int = 1, *, device: str = "default.qubit") -> np.ndarray:
	"""Simulate a three-pixel cyclic median filter on a two-bit NEQR image.

	The simulator reads exact joint probabilities of position and median.
	The state has 1024 amplitudes per pixel, so use small images.

	Args:
		image: Grey image in [0, 1] with power-of-two sides of at least two.
			Pixels are rounded to the nearest of four levels before filtering.
		axis: Slide vertically (0) or horizontally (1), wrapping at the edges.
		device: PennyLane simulator with analytic probability support.

	Returns:
		A float array in [0, 1] of the same shape as the input.

	Example:
		>>> from hanai.operations import neqr_median_filter
		>>> neqr_median_filter([[0, 1, 0, 0], [1, 1, 0, 1]])
		array([[0., 0., 0., 0.],
		       [1., 1., 1., 1.]])
	"""
	prepare, position, shape = _window(image, axis)

	@qml.qnode(qml.device(device, wires=10 + len(position)))
	def circuit():
		prepare()
		median = quantum_median3(*_REGISTERS, _WORK)
		return qml.probs(wires=[*median, *position])

	return np.asarray(circuit()).reshape(4, *shape).argmax(axis=0) / 3
