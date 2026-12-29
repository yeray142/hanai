"""Independent overlaps and sliding-window searches including dense hits."""

import numpy as np
import pennylane as qml
import pytest

from hanai.operations import grover_pattern_search, image_similarity, swap_test
from hanai.operations.matching import _grover
from hanai.resources import circuit_resources


def test_swap_test_complex_overlap():
	wires = ["a", "b", "c", "d", "anc"]
	rng = np.random.default_rng(30)
	left, right = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
	left /= np.linalg.norm(left)
	right /= np.linalg.norm(right)

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		qml.StatePrep(left, wires=wires[:2])
		qml.StatePrep(right, wires=wires[2:4])
		assert swap_test(wires[:2], wires[2:4], "anc") == "anc"
		return qml.expval(qml.PauliZ("anc"))

	assert circuit() == pytest.approx(abs(np.vdot(left, right)) ** 2)
	counts = circuit_resources(swap_test, [0, 1], [2, 3], 4)
	assert counts.num_wires == 5 and counts.two_qubit_gates > 0


@pytest.mark.parametrize("left,right,ancilla", [([], [], 0), ([0], [1, 2], 3), ([0], [0], 1), ([0], [1], 0)])
def test_swap_invalid(left, right, ancilla):
	with pytest.raises(ValueError):
		swap_test(left, right, ancilla)


@pytest.mark.parametrize("shape,q", [((1, 1), 8), ((2, 3), 1), ((4, 4), 3), ((5, 7), 8)])
def test_shared_address_swap(shape, q):
	rng = np.random.default_rng(44)
	a, b = rng.random((2, *shape))
	b.flat[::3] = a.flat[::3]
	scale = 2 ** q - 1
	expected = np.mean(np.rint(a * scale) == np.rint(b * scale))
	assert image_similarity(a, b, q) == expected
	assert image_similarity(a, a, q) == 1
	assert image_similarity(np.ones(shape), np.zeros(shape), q) == 0


@pytest.mark.parametrize("image,pattern", [
	([[1]], [[1]]),
	([[0, 0, 0, 0]], [[1]]),
	([[1, 1, 1, 1]], [[1, 1]]),
	([[1, 0, 1, 1], [0, 1, 0, 1]], [[1, 0], [0, 1]]),
	([[0, 0, 1], [0, 0, 0], [1, 0, 0]], [[1, 0], [0, 1]]),
	(np.eye(4), np.eye(2)),
	(np.ones((4, 4)), np.ones((2, 2))),
	(np.zeros((2, 3)), np.ones((2, 3))),
	(np.random.default_rng(34).integers(2, size=(4, 4)), [[1, 1, 0], [0, 0, 1]]),
])
@pytest.mark.parametrize("wrap", [False, True])
def test_all_matches(image, pattern, wrap):
	data, pattern = np.asarray(image), np.asarray(pattern)
	h, w = pattern.shape
	if wrap:
		data = np.pad(data, [(0, h - 1), (0, w - 1)], mode="wrap")
	windows = np.lib.stride_tricks.sliding_window_view(data, pattern.shape)
	hits = np.all(windows == pattern, axis=(-1, -2))
	expected = [tuple(row) for row in np.argwhere(hits).tolist()]
	assert grover_pattern_search(image, pattern, wrap=wrap) == expected


def test_grover_amplifies_and_cleans_workspace():
	args = ([np.array([1, 0])], [0], [1], 2, [3, 4], 2)

	@qml.qnode(qml.device("default.qubit", wires=5))
	def search():
		_grover(*args)
		return qml.probs(wires=[3, 4, 0]), qml.probs(wires=[1, 2])

	output, work = search()
	np.testing.assert_allclose(work, [1, 0, 0, 0], atol=1e-12)
	assert output[1] == pytest.approx(np.sin(5 * np.arcsin(1 / np.sqrt(8))) ** 2)
	counts = circuit_resources(_grover, *args)
	assert counts.num_wires == 5 and counts.two_qubit_gates > 0


def test_invalid_images():
	with pytest.raises(ValueError, match="shape"):
		image_similarity([[1]], [[0, 1]])
	with pytest.raises(ValueError, match="fit"):
		grover_pattern_search([[0]], [[1, 1]])
	with pytest.raises(ValueError, match="binary"):
		grover_pattern_search([[1]], [[0.1]])
