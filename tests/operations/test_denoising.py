"""Section 6 of Lü and Wu, plus whole-image and accounting checks."""

from itertools import product

import numpy as np
import pennylane as qml
import pytest

from hanai.encoders import NEQREncoder
from hanai.operations import neqr_median_filter, quantum_median3
from hanai.operations.denoising import _compare_exchange
from hanai.resources import median_resources, solver_costs

REGS = [(0, 1), (2, 3), (4, 5), (6, 7, 8, 9)]


@pytest.mark.parametrize("bits", [4, 8])
def test_neqr_fidelity_and_readout(bits):
	image = np.arange(16).reshape(4, 4) / 15
	encoder = NEQREncoder(bits)
	wires = range(bits + 4)

	@qml.qnode(qml.device("default.qubit", wires=wires, seed=2024))
	def circuit(sample=False):
		encoder(image, wires)
		return qml.sample(wires=wires) if sample else qml.state()

	assert abs(np.vdot(encoder.target_state(image), circuit())) ** 2 == pytest.approx(1)
	samples = qml.set_shots(circuit, shots=8192)(True)
	address = samples[:, bits:] @ (2 ** np.arange(3, -1, -1))
	assert len(np.unique(address)) == 16
	values = samples[:, :bits] @ (2 ** np.arange(bits - 1, -1, -1))
	np.testing.assert_allclose(values / (2**bits - 1), image.ravel()[address])


def test_compare_exchange():
	@qml.qnode(qml.device("default.qubit", wires=6))
	def compare(x, y):
		qml.BasisState(np.array([x >> 1, x & 1, y >> 1, y & 1]), wires=range(4))
		_compare_exchange(*REGS[:2], 4, 5)
		return qml.probs()

	for x, y in product(range(4), repeat=2):
		assert compare(x, y)[16 * min(x, y) + 4 * max(x, y) + (x > y)] == pytest.approx(1)


def test_sort_and_scratch():
	@qml.qnode(qml.device("default.qubit", wires=10))
	def sort(triple):
		qml.BasisState(np.array([(v >> i) & 1 for v in triple for i in (1, 0)]), wires=range(6))
		assert quantum_median3(*REGS) == (2, 3)
		return qml.probs(wires=range(7))

	for triple in product(range(4), repeat=3):
		assert sort(triple)[2 * np.ravel_multi_index(sorted(triple), (4, 4, 4))] == pytest.approx(1)


def test_superposition_and_inverse():
	@qml.qnode(qml.device("default.qubit", wires=10))
	def run(invert):
		for wire in range(6):
			qml.Hadamard(wire)
		median = quantum_median3(*REGS)
		if invert:
			qml.adjoint(quantum_median3)(*REGS)
			for wire in range(6):
				qml.Hadamard(wire)
			return qml.probs()
		return qml.probs(wires=median)

	np.testing.assert_allclose(run(False), np.array([10, 22, 22, 10]) / 64)
	assert run(True)[0] == pytest.approx(1)


@pytest.mark.parametrize("axis", [0, 1])
def test_filter(axis):
	image = np.random.default_rng(42).random((4, 8))
	levels = np.rint(3 * image)
	expected = np.median([np.roll(levels, i, axis) for i in (-1, 0, 1)], axis=0)
	np.testing.assert_allclose(neqr_median_filter(image, axis), expected / 3)


def test_costs():
	image = [[0, 1], [1, 1]]
	cost = median_resources(image, decompose=False)
	assert (cost.network.num_wires, cost.network.num_gates, cost.network.depth) == (10, 24, 22)
	assert cost.preparation.num_gates == 2 + 3 * 3 * 2
	assert cost.pixels == 4 and cost.num_wires == 12
	assert 4 * 0.75**cost.shots <= 0.01 < 4 * 0.75**(cost.shots - 1)
	assert cost.total_gates == 44 * cost.shots
	assert cost.measured_bits == 4 * cost.shots
	assert median_resources(image).network.multi_qubit_gates == 0
	assert median_resources(image, failure=0.001).shots > cost.shots


def test_solver_models():
	assert solver_costs(16, 4, 0.25, 3) == dict(
		cg=64, hhl_without_sparsity=64, hhl_improved=192, hhl_original=2304)
	for n in (4096, 16384):
		cost = solver_costs(n)
		assert (cost["cg"] > cost["hhl_improved"]) == (n == 16384)


def test_invalid_inputs():
	for image in (np.ones(4), np.ones((3, 4)), np.full((2, 2), np.nan), np.full((2, 2), 1.1)):
		with pytest.raises(ValueError):
			neqr_median_filter(image)
	with pytest.raises(ValueError):
		quantum_median3(*REGS[:3], [6])
	with pytest.raises(ValueError):
		quantum_median3(*REGS[:3], [0, 7, 8, 9])
	for kwargs in (dict(axis=2), dict(failure=1), dict(failure=0)):
		with pytest.raises(ValueError):
			median_resources(np.ones((2, 2)), **kwargs)
	for args in [(1,), (2, 0), (2, np.inf), (2, 1, 0), (2, 1, 1), (2, 1, 0.2, 0)]:
		with pytest.raises(ValueError):
			solver_costs(*args)
