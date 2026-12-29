"""Exercise reversible neighbourhood gates and periodic boundary conditions."""

import itertools

import numpy as np
import pennylane as qml
import pytest

from hanai.operations import binary_dilate, binary_erode, neqr_dilation, neqr_erosion
from hanai.resources import circuit_resources


@pytest.mark.parametrize("gate,reduce", [(binary_erode, all), (binary_dilate, any)])
def test_truth_table(gate, reduce):
	wires = ["a", "b", "c", "out"]

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit(bits):
		qml.BasisState(np.array(bits), wires=wires)
		assert gate(wires[:-1], wires[-1]) == "out"
		return qml.probs(wires=wires)

	for bits in itertools.product(range(2), repeat=4):
		expected = int("".join(map(str, bits)), 2) ^ reduce(bits[:-1])
		np.testing.assert_allclose(circuit(bits), np.eye(16)[expected], atol=1e-12)
	counts = circuit_resources(gate, wires[:-1], "out")
	assert counts.num_wires == 4 and counts.two_qubit_gates > 0
	for inputs in ([], [0, 0], [0, 1]):
		with pytest.raises(ValueError):
			gate(inputs, 1)


@pytest.mark.parametrize("op,reduce,sign", [(neqr_erosion, all, 1), (neqr_dilation, any, -1)])
@pytest.mark.parametrize("shape,structure", [
	((4, 4), None), ((8, 8), None), ((3, 5), [[1, 0, 0]]), ((2, 3), [[1]]),
	((2, 2), np.ones((3, 5))), ((3, 4), [[1, 0, 1], [1, 0, 0], [0, 0, 0]]),
])
def test_periodic(op, reduce, sign, shape, structure):
	pixels = np.random.default_rng(13).integers(2, size=shape)
	mask = np.array(structure) if structure is not None else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
	deltas = sign * (np.argwhere(mask) - np.array(mask.shape) // 2)
	expected = np.zeros(shape, dtype=bool)
	for address in np.ndindex(shape):
		expected[address] = reduce(pixels[tuple((address + d) % shape)] for d in deltas)
	actual = op(pixels, structure)
	assert actual.dtype == bool
	np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("structure", [[[1, 0]], [[0]], [[0.5]], [1], []])
def test_bad_structure(structure):
	with pytest.raises(ValueError):
		neqr_erosion([[1]], structure)


def test_must_be_binary():
	with pytest.raises(ValueError, match="binary"):
		neqr_dilation([[0.7]])
