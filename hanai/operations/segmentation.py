"""NEQR thresholding and histogram segmentation.

Inspired by S. Caraiman and V. I. Manta, Theor. Comput. Sci. 529, 46–60
(2014), DOI 10.1016/j.tcs.2013.08.005. Hanai uses the measured NEQR
intensity histogram, classical Otsu selection and quantum partition gates.
"""

import numpy as np
import pennylane as qml

from ._analysis import _check_bits, _image, _position, _read_flags, _uniform
from .neqr_edge_detection import _levels, _load, quantum_partition


def _partition(levels, q, cutoff, device):
	position = _position(levels.size, q + 1)

	@qml.qnode(qml.device(device, wires=position[-1] + 1))
	def circuit():
		_uniform(position)
		_load(levels, position, range(q))
		quantum_partition(range(q), cutoff, q)
		return qml.probs(wires=[q, *position])

	return _read_flags(circuit(), levels.shape)


def _cutoffs(thresholds, q):
	values = np.atleast_1d(np.asarray(thresholds, dtype=float))
	if values.ndim != 1 or not values.size or not np.all((0 <= values) & (values <= 1)):
		raise ValueError("Expected one or more finite thresholds in [0, 1].")
	if np.any(np.diff(values) <= 0):
		raise ValueError("Thresholds must be strictly increasing.")
	# Compare the actual decoded floats, including exactly representable ties.
	return np.searchsorted(np.arange(2 ** q) / (2 ** q - 1), values)


def neqr_threshold(image, threshold, intensity_bits=8, *, device="default.qubit") -> np.ndarray:
	"""Mark quantised pixels greater than or equal to a normalised threshold.

	Args:
		image: Non-empty 2D image in [0, 1].
		threshold: Scalar in [0, 1], compared after rounding the pixels.
		intensity_bits: NEQR precision, 1 to 16. Use small images for simulation.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Boolean mask of the input shape.

	Example:
		>>> from hanai.operations import neqr_threshold
		>>> neqr_threshold([[0, 0.5, 1]], 0.5, 2).tolist()
		[[False, True, True]]
	"""
	_check_bits(intensity_bits)
	if np.ndim(threshold):
		raise ValueError("Expected a scalar threshold.")
	cutoff = _cutoffs(threshold, intensity_bits)[0]
	return _partition(_levels(_image(image), intensity_bits), intensity_bits, cutoff, device)


def _histogram(levels, q, device):
	position = _position(levels.size, q)

	@qml.qnode(qml.device(device, wires=position[-1] + 1))
	def circuit():
		_uniform(position)
		_load(levels, position, range(q))
		return qml.probs(wires=range(q))

	capacity = 2 ** len(position)
	counts = np.rint(np.asarray(circuit()) * capacity).astype(int)
	counts[0] -= capacity - levels.size
	return counts


def _otsu(counts):
	"""First split maximising between-class variance. Empty classes score zero."""
	n = counts.sum()
	left = counts.cumsum()[:-1]
	moment = (counts * np.arange(len(counts), dtype=float)).cumsum()
	denom = left * (n - left)
	score = (n * moment[:-1] - left * moment[-1]) ** 2
	return int(np.argmax(np.divide(score, denom, out=np.zeros_like(score), where=denom > 0))) + 1


def histogram_segmentation(image, thresholds=None, intensity_bits=8, *, device="default.qubit") -> np.ndarray:
	"""Label pixels using a measured histogram or fixed grey-level boundaries.

	By default the first optimal Otsu split of the NEQR histogram separates
	two classes. A constant image receives label zero. Explicit thresholds
	skip histogram estimation. One quantum comparison per boundary contributes
	to the final label, summed classically like NumPy's digitize.

	Args:
		image: Non-empty 2D image in [0, 1].
		thresholds: Scalar or strictly increasing boundaries in [0, 1], or
			None for automatic selection. Equality enters the upper class.
		intensity_bits: NEQR precision, 1 to 16.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Integer label array of the input shape, starting at zero.

	Example:
		>>> from hanai.operations import histogram_segmentation
		>>> histogram_segmentation([[0, 0.1, 0.9, 1]]).tolist()
		[[0, 0, 1, 1]]
		>>> histogram_segmentation([[0, 0.5, 1]], [0.2, 0.8]).tolist()
		[[0, 1, 2]]
	"""
	_check_bits(intensity_bits)
	levels = _levels(_image(image), intensity_bits)
	if thresholds is None:
		counts = _histogram(levels, intensity_bits, device)
		if np.count_nonzero(counts) == 1:
			return np.zeros_like(levels)
		cutoffs = [_otsu(counts)]
	else:
		cutoffs = _cutoffs(thresholds, intensity_bits)
	labels = np.zeros_like(levels)
	for cutoff in cutoffs:
		labels += _partition(levels, intensity_bits, cutoff, device)
	return labels
