"""Local contrast features inspired by Y. Zhang et al., Quantum Inf. Process.
14(5), 1573–1588 (2015), DOI 10.1007/s11128-014-0842-7.

This adaptation uses strict extrema of signed, quantised differences.
"""

import numpy as np
import pennylane as qml

from ._analysis import _check_bits, _image, _position, _uniform
from .neqr_edge_detection import _levels, _load, _subtract


def _gradient(centre, neighbour, q, device):
	"""Decode signed centre minus neighbour using the no-borrow flag."""
	a, b = list(range(q)), list(range(q, 2 * q))
	carry, sign = 2 * q, 2 * q + 1
	position = _position(centre.size, sign + 1)

	@qml.qnode(qml.device(device, wires=position[-1] + 1))
	def circuit():
		_uniform(position)
		_load(neighbour, position, a)
		_load(centre, position, b)
		_subtract(a, b, carry, sign)
		return qml.probs(wires=[sign, *b, *position])

	probs = np.asarray(circuit()).reshape(2 ** (q + 1), -1)
	delta = probs[:, :centre.size].argmax(axis=0) - 2 ** q
	return delta.reshape(centre.shape)


def neqr_feature_points(image, threshold=0.0, intensity_bits=3, *, connectivity=4,
						wrap=True, device="default.qubit") -> np.ndarray:
	"""Find strict local maxima and minima with a minimum contrast.

	Each neighbour gets a separate NEQR subtraction circuit. A classical
	reduction tests if all differences have the same nonzero sign and each
	magnitude reaches the threshold. Ties exclude a point. Use small images.
	The simulator needs two intensity registers, two work wires and the
	position register for each run. Blocks limit each run to 20 wires.

	Args:
		image: Non-empty 2D grey image in [0, 1].
		threshold: Minimum absolute difference in [0, 1] after quantisation.
		intensity_bits: Bits per grey level, 1 to 8.
		connectivity: Four axial neighbours or eight including diagonals.
		wrap: Use cyclic borders. False excludes the outermost rows and columns.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Boolean mask of the input shape.

	Example:
		>>> from hanai.operations import neqr_feature_points
		>>> image = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
		>>> neqr_feature_points(image, wrap=False).astype(int).tolist()
		[[0, 0, 0], [0, 1, 0], [0, 0, 0]]
	"""
	_check_bits(intensity_bits)
	if intensity_bits > 8:
		raise ValueError("The two-register simulator supports at most 8 intensity bits.")
	if connectivity not in (4, 8):
		raise ValueError("connectivity must be 4 or 8.")
	if not 0 <= threshold <= 1:
		raise ValueError("threshold must be in [0, 1].")
	levels = _levels(_image(image), intensity_bits)
	limit = max(1, np.searchsorted(np.arange(2 ** intensity_bits) / (2 ** intensity_bits - 1), threshold))
	offsets = [(0, 1), (0, -1), (1, 0), (-1, 0)]
	if connectivity == 8:
		offsets.extend([(1, 1), (-1, 1), (1, -1), (-1, -1)])
	maxima = np.ones_like(levels, dtype=bool)
	minima = maxima.copy()
	block = 2 ** (18 - 2 * intensity_bits)
	for offset in offsets:
		neighbour = np.roll(levels, offset, axis=(0, 1))
		diff = np.empty(levels.size, dtype=int)
		for start in range(0, levels.size, block):
			section = slice(start, start + block)
			diff[section] = _gradient(levels.ravel()[section], neighbour.ravel()[section], intensity_bits, device)
		diff = diff.reshape(levels.shape)
		maxima &= diff >= limit
		minima &= diff <= -limit
	result = maxima | minima
	if not wrap:
		result[[0, -1], :] = False
		result[:, [0, -1]] = False
	return result
