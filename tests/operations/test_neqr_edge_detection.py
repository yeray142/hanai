"""Fully quantum NEQR edge detection (Sun, arXiv:2604.23535) against a NumPy reference."""

import itertools

import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.encoders import NEQREncoder
from hanai.operations import (
	neqr_edge_detection,
	neqr_edge_detector,
	neqr_edge_num_work_wires,
	neqr_position_registers,
	quantum_partition,
)
from hanai.operations.neqr_edge_detection import _subtract


def reference(image, threshold, q, direction="both", wrap=False):
	"""Edge on p when a neighbour along a chosen axis is brighter by >= T grey levels."""
	levels = np.rint(np.asarray(image) * (2 ** q - 1)).astype(int)
	level = int(np.ceil(threshold * (2 ** q - 1) - 1e-9))
	axes = {"horizontal": [1], "vertical": [0], "both": [1, 0]}[direction]
	edges = np.zeros(levels.shape, dtype=bool)
	for axis in axes:
		for step in (1, -1):
			neighbour = np.roll(levels, -step, axis=axis)  # neighbour[p] = levels[p + step]
			hit = neighbour - levels >= level
			if not wrap:
				index = [slice(None)] * 2
				index[axis] = -1 if step > 0 else 0
				hit[tuple(index)] = False
			edges |= hit
	return edges


def _basis(value, width):
	return [int(b) for b in format(value, f"0{width}b")]


@pytest.mark.parametrize("q", [1, 2, 3])
def test_subtract_is_exact(q):
	"""b <- b - a mod 2^q and sign = [b >= a] for every pair, with a and carry restored."""
	a_w, b_w = list(range(q)), list(range(q, 2 * q))
	carry, sign = 2 * q, 2 * q + 1
	dev = qml.device("default.qubit", wires=2 * q + 2)

	@qml.qnode(dev)
	def circuit(a, b):
		qml.BasisState(np.array(_basis(a, q) + _basis(b, q) + [0, 0]), wires=range(2 * q + 2))
		_subtract(a_w, b_w, carry, sign)
		return qml.probs(wires=range(2 * q + 2))

	for a, b in itertools.product(range(2 ** q), repeat=2):
		out = int(np.argmax(circuit(a, b)))
		bits = _basis(out, 2 * q + 2)
		got_a = int("".join(map(str, bits[:q])), 2)
		got_b = int("".join(map(str, bits[q:2 * q])), 2)
		assert (got_a, got_b, bits[-2], bits[-1]) == (a, (b - a) % 2 ** q, 0, int(b >= a))


@pytest.mark.parametrize("threshold", [0, 1, 4, 5, 6, 7, 8])
def test_quantum_partition_threshold(threshold):
	dev = qml.device("default.qubit", wires=4)

	@qml.qnode(dev)
	def circuit(v):
		qml.BasisState(np.array(_basis(v, 3)), wires=[0, 1, 2])
		quantum_partition([0, 1, 2], threshold, output=3)
		return qml.probs(wires=[0, 1, 2, 3])

	for v in range(8):
		probs = circuit(v)
		assert np.isclose(probs[2 * v + int(v >= threshold)], 1.0)  # value unchanged, bit set


def test_quantum_partition_controls():
	dev = qml.device("default.qubit", wires=4)

	@qml.qnode(dev)
	def circuit(ctrl):
		qml.BasisState(np.array([1, 1, ctrl]), wires=[0, 1, 2])
		quantum_partition([0, 1], 2, output=3, control_wires=[2], control_values=[0])
		return qml.probs(wires=3)

	assert np.isclose(circuit(0)[1], 1.0) and np.isclose(circuit(1)[0], 1.0)


def test_quantum_partition_rejects_bad_arguments():
	with pytest.raises(ValueError, match="non-negative"):
		quantum_partition([0], -1, output=1)
	with pytest.raises(ValueError, match="one entry"):
		quantum_partition([0], 1, output=1, control_wires=[2], control_values=[1, 0])


STEP = np.array([[0.0, 0.0, 1.0, 1.0]] * 4)
SQUARE = np.zeros((4, 4))
SQUARE[1:3, 1:3] = 1.0
RNG = np.random.default_rng(7)
RANDOM = RNG.integers(0, 4, size=(4, 4)) / 3.0


@pytest.mark.parametrize(
	"image,threshold,q,direction,wrap",
	[
		(STEP, 0.5, 2, "horizontal", False),
		(STEP, 0.5, 2, "horizontal", True),
		(STEP.T, 0.5, 2, "vertical", False),
		(SQUARE, 1.0, 1, "both", False),
		(SQUARE, 1.0, 1, "both", True),
		(RANDOM, 0.34, 2, "both", False),
		(RANDOM, 0.67, 2, "horizontal", True),
		(RANDOM[:2], 0.3, 2, "vertical", False),  # non-square 2 x 4
	],
)
def test_matches_numpy(image, threshold, q, direction, wrap):
	got = neqr_edge_detection(image, threshold, intensity_bits=q, direction=direction, wrap=wrap)
	assert got.dtype == bool
	assert np.array_equal(got, reference(image, threshold, q, direction, wrap))


def test_edges_on_darker_side_and_torch_input():
	image = torch.tensor([[1.0, 1.0, 0.0, 0.0]] * 2)
	edges = neqr_edge_detection(image, 0.5, intensity_bits=2, direction="horizontal")
	assert np.array_equal(edges, [[False, False, True, False]] * 2)


def test_work_wires_are_uncomputed():
	"""Only the flags and the output may be left non-zero; the image is unchanged."""
	q, image = 2, RANDOM
	encoder = NEQREncoder(q)
	wires = list(range(encoder.num_wires(image.shape)))
	rows, cols = neqr_position_registers(wires, q)
	work = list(range(len(wires), len(wires) + neqr_edge_num_work_wires(q)))

	@qml.qnode(qml.device("default.qubit", wires=len(wires) + len(work)))
	def circuit():
		encoder(image, wires)
		neqr_edge_detector(image, wires[:q], rows, cols, work, 1)
		return qml.probs(wires=[*wires, *work[:q + 2], work[-1]])

	probs = np.asarray(circuit()).reshape(2 ** len(wires), -1)
	assert np.allclose(probs[:, 1:], 0.0)  # neighbour, carry, sign and boundary back to |0>

	@qml.qnode(qml.device("default.qubit", wires=len(wires)))
	def encoded():
		encoder(image, wires)
		return qml.probs(wires=wires)

	assert np.allclose(probs[:, 0], encoded())


def test_work_wire_count():
	assert neqr_edge_num_work_wires(4) == 12
	assert neqr_edge_num_work_wires(4, "horizontal", wrap=True) == 9
	with pytest.raises(ValueError, match="direction"):
		neqr_edge_num_work_wires(4, "diagonal")


def test_rejects_bad_arguments():
	with pytest.raises(ValueError, match="power-of-two"):
		neqr_edge_detection(np.zeros((3, 4)), 0.5)
	with pytest.raises(ValueError, match="threshold"):
		neqr_edge_detection(np.zeros((2, 2)), 0.0)
	wires = list(range(6))
	with pytest.raises(ValueError, match="direction"):
		neqr_edge_detector(np.zeros((2, 2)), wires[:2], [2], [3], [], 1, direction="diagonal")
	with pytest.raises(ValueError, match="threshold_level"):
		neqr_edge_detector(np.zeros((2, 2)), wires[:2], [2], [3], [], 4)
	with pytest.raises(ValueError, match="work wires"):
		neqr_edge_detector(np.zeros((2, 2)), wires[:2], [2], [3], [4, 5], 1)
	with pytest.raises(ValueError, match="image size"):
		neqr_edge_detector(np.zeros((4, 4)), wires[:2], [2], [3], list(range(4, 14)), 1)
