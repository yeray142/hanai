"""Comparison and exact binary pattern search on analytic simulators.

The swap test follows H. Buhrman et al., Phys. Rev. Lett. 87, 167902 (2001).
F. Yan et al., IJICA 5(4), 199 (2013) motivate parallel comparison. Here
shared addresses select corresponding pixels for controlled swaps.

Search adapts L. K. Grover, Phys. Rev. Lett. 79, 325 (1997), N. Jiang,
Y. Dang and J. Wang, Quantum Inf. Process. 15(9), 3543–3572 (2016) and
Y. Dang et al., Quantum Inf. Process. 16, 269 (2017). R. Schützhold,
Phys. Rev. A 67, 062311 (2003) is background on Fourier matching only.
"""

from collections.abc import Sequence

import numpy as np
import pennylane as qml

from ._analysis import _check_bits, _image, _position, _uniform
from .neqr_edge_detection import _levels, _load


def swap_test(left_wires: Sequence, right_wires: Sequence, ancilla):
	"""Queue a swap test on two equally sized registers.

	For independent pure states, the ancilla Z expectation is their squared
	overlap. The registers can be disturbed by the test.

	Args:
		left_wires: First nonempty register.
		right_wires: Second disjoint register in the same order.
		ancilla: Separate wire initialised to zero.

	Returns:
		The ancilla wire.

	Example:
		>>> import pennylane as qml
		>>> from hanai.operations import swap_test
		>>> @qml.qnode(qml.device("default.qubit", wires=3))
		... def compare():
		...     qml.Hadamard(0)
		...     swap_test([0], [1], 2)
		...     return qml.expval(qml.Z(2))
		>>> round(float(compare()), 6)
		0.5
	"""
	if not len(left_wires) or len(left_wires) != len(right_wires):
		raise ValueError("Expected equally sized non-empty registers.")
	if len(set([*left_wires, *right_wires, ancilla])) != 2 * len(left_wires) + 1:
		raise ValueError("All wires must be distinct.")
	qml.Hadamard(ancilla)
	for left, right in zip(left_wires, right_wires):
		qml.CSWAP([ancilla, left, right])
	qml.Hadamard(ancilla)
	return ancilla


def image_similarity(image, other, intensity_bits=8, *, device="default.qubit") -> float:
	"""Return the fraction of pixels with equal NEQR grey levels.

	At a shared address, the swap test compares two basis states. Averaging
	the ancilla Z over addresses gives the fraction directly. Jointly
	relabelled occupied levels reduce the width of both registers without
	changing equality. Blocks of at most 16 pixels bound simulator memory.
	Unused addresses contribute zero to the final count.

	Args:
		image: Non-empty 2D image in [0, 1].
		other: Second image of the same shape and range.
		intensity_bits: Quantisation precision, 1 to 16.
		device: PennyLane simulator with analytic expectations.

	Returns:
		Fraction in [0, 1]. A perfect match gives 1.

	Example:
		>>> from hanai.operations import image_similarity
		>>> image_similarity([[0, 1], [1, 0]], [[0, 0], [1, 0]])
		0.75
	"""
	_check_bits(intensity_bits)
	a, b = _image(image), _image(other)
	if a.shape != b.shape:
		raise ValueError("Images must have the same shape.")
	pairs = _levels(np.stack([a, b]), intensity_bits).reshape(2, -1)
	mismatches = sum(_unequal(pairs[:, i:i + 16], device) for i in range(0, a.size, 16))
	return (a.size - mismatches) / a.size


def _unequal(pairs, device):
	values, codes = np.unique(pairs, return_inverse=True)
	left, right = codes.reshape(2, -1)
	q = max(1, (values.size - 1).bit_length())
	first, second = range(q), range(q, 2 * q)
	ancilla = 2 * q
	position = _position(left.size, ancilla + 1)

	@qml.qnode(qml.device(device, wires=position[-1] + 1))
	def circuit():
		_uniform(position)
		_load(left, position, first)
		_load(right, position, second)
		swap_test(first, second, ancilla)
		return qml.expval(qml.PauliZ(ancilla))

	capacity = 2 ** len(position)
	return round((1 - float(circuit())) * capacity)


def _mismatches(tables, position, counter, scratch):
	"""Increment a reversible counter once per differing pattern bit."""
	for table in tables:
		_load(table, position, [scratch])
		for i, target in enumerate(counter):
			qml.MultiControlledX([scratch, *counter[i + 1:], target])
		_load(table, position, [scratch])


def _grover(tables, position, counter, scratch, extra, rounds):
	address = [*extra, *position]
	_uniform(address)
	for _ in range(rounds):
		_mismatches(tables, position, counter, scratch)
		qml.FlipSign(0, wires=[*extra, *counter])
		qml.adjoint(_mismatches)(tables, position, counter, scratch)
		qml.GroverOperator(wires=address)


def grover_pattern_search(image, pattern, *, wrap=False, device="default.qubit") -> list[tuple[int, int]]:
	"""Find all exact binary matches using Grover amplitude amplification.

	Each pattern bit has a shifted pixel lookup table. A reversible counter
	accumulates disagreements. An analytic pass estimates the number of zero
	counts exactly to choose the rounds. Two extra address bits restrict marking
	to at most a quarter of the space, so even dense matches rise above uniform
	probability. Reading the full distribution is simulator-only. Lookup table
	construction and readout scale with image size.

	Args:
		image: Non-empty binary 2D image.
		pattern: Binary 2D patch no larger than the image.
		wrap: Allow the patch to continue across either border cyclically.
			By default only fully contained windows count.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		All matching top-left (row, column) pairs in row-major order, including
		overlapping matches. An empty list means no match.

	Example:
		>>> from hanai.operations import grover_pattern_search
		>>> grover_pattern_search([[1, 0, 1]], [[1]])
		[(0, 0), (0, 2)]
		>>> grover_pattern_search([[1, 0, 1]], [[1, 1]])
		[]
	"""
	pixels = _image(image, binary=True)
	patch = _image(pattern, binary=True)
	if any(p > s for p, s in zip(patch.shape, pixels.shape)):
		raise ValueError("The pattern must fit inside the image.")
	h, w = pixels.shape if wrap else tuple(s - p + 1 for s, p in zip(pixels.shape, patch.shape))
	position = _position(h * w, 0)
	capacity = 2 ** len(position)
	counter = list(range(len(position), len(position) + patch.size.bit_length()))
	scratch = counter[-1] + 1
	tables = []
	for (y, x), bit in np.ndenumerate(patch):
		shifted = np.roll(pixels, (-y, -x), axis=(0, 1))[:h, :w]
		table = np.ones(capacity, dtype=int)  # Padding must disagree.
		table[:h * w] = (shifted != bit).ravel()
		tables.append(table)

	@qml.qnode(qml.device(device, wires=scratch + 1))
	def count():
		_uniform(position)
		_mismatches(tables, position, counter, scratch)
		return qml.probs(wires=counter)

	matches = round(float(count()[0]) * capacity)
	if not matches:
		return []
	extra = [scratch + 1, scratch + 2]
	space = 4 * capacity
	angle = np.arcsin(np.sqrt(matches / space))
	rounds = int(np.floor(np.pi / (4 * angle)))

	@qml.qnode(qml.device(device, wires=scratch + 3))
	def search():
		_grover(tables, position, counter, scratch, extra, rounds)
		return qml.probs(wires=[*extra, *position])

	indices = np.flatnonzero(np.asarray(search())[:h * w] > 1 / space)
	return [divmod(int(i), w) for i in indices]
