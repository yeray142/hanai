"""BRQI value-plane-position ordering, padding and round trips."""

import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.encoders import BRQIEncoder, brqi_embedding, state_to_image
from hanai.resources import circuit_resources, encoder_resources


@pytest.mark.parametrize("shape,q", [((1, 1), 1), ((1, 1), 3), ((2, 3), 1), ((3, 5), 5),
									 ((2, 4), 8), ((4, 4), 3), ((8, 8), 8)])
def test_bitplanes(shape, q):
	encoder = BRQIEncoder(q)
	assert encoder.q == q and not encoder.differentiable and not encoder.supports_batching
	n = int(np.ceil(np.log2(np.prod(shape))))
	p = int(np.ceil(np.log2(q)))
	assert encoder.num_wires(shape) == 1 + p + n
	levels = np.random.default_rng(42).integers(2 ** q, size=shape)
	levels.flat[0] = 2 ** q - 1
	image = levels / (2 ** q - 1)
	wires = [f"w{i}" for i in reversed(range(n + p + 1))]

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		brqi_embedding(image, wires, q)
		return qml.state()

	state = circuit()
	expected = np.zeros((2, 2 ** p, 2 ** n))
	planes = np.zeros((2 ** p, 2 ** n), dtype=int)
	for k, level in enumerate(levels.flat):
		planes[:q, k] = list(format(level, f"0{q}b"))
	y, x = np.indices(planes.shape)
	expected[planes, y, x] = 1 / np.sqrt(planes.size)
	np.testing.assert_allclose(state, expected.ravel(), atol=1e-12)
	np.testing.assert_array_equal(state_to_image(encoder, state, shape, wires), image)


def test_torch_rounding_and_resources():
	encoder = BRQIEncoder(2)
	pixels = torch.tensor([[0.5, 1.0, 0.0, 0.25]], requires_grad=True)
	wires = range(4)

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(pixels, wires)
		return encoder.measure(wires)

	np.testing.assert_allclose(encoder.decode(circuit(), pixels.shape), [[2 / 3, 1, 0, 1 / 3]])
	raw = circuit_resources(encoder, pixels, wires, decompose=False)
	assert raw.gate_counts == {"Hadamard": 3, "MultiControlledX": 4}
	assert encoder_resources(encoder, pixels).two_qubit_gates > 0
	assert BRQIEncoder().num_wires((8, 8)) == 10


@pytest.mark.parametrize("q", [0, -1, 1.5, True, 54])
def test_bad_precision(q):
	with pytest.raises(ValueError, match="intensity_bits"):
		BRQIEncoder(q)


def test_validation():
	encoder = BRQIEncoder()
	with pytest.raises(ValueError, match="finite"):
		encoder([[np.nan]], range(4))
	with pytest.raises(NotImplementedError):
		encoder([[0], [1]], range(4), batched=True)
	with pytest.raises(ValueError, match="wires"):
		encoder([[1]], range(3))
	with pytest.raises(ValueError, match="normalized"):
		encoder([[2]], range(4))
	with pytest.raises(ValueError):
		encoder.decode([1.0], (2, 2))
