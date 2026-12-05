import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.operations import decrement, qhed, frqi_edge_detection


@pytest.mark.parametrize("m", [1, 2, 3])
def test_decrement_is_cyclic_minus_one(m):
	wires = list(range(m))
	dev = qml.device("default.qubit", wires=wires)

	@qml.qnode(dev)
	def circuit(k):
		qml.BasisState(np.array([int(b) for b in format(k, f"0{m}b")]), wires=wires)
		decrement(wires)
		return qml.probs(wires=wires)

	for k in range(2 ** m):
		assert np.argmax(circuit(k)) == (k - 1) % 2 ** m


def test_qhed_on_amplitude_encoding():
	"""On the ancilla=1 branch the amplitudes are (c_k - c_{k+1}) / 2, cyclically."""
	rng = np.random.default_rng(0)
	c = rng.random(8)
	c /= np.linalg.norm(c)
	wires = [0, 1, 2]
	dev = qml.device("default.qubit", wires=4)

	@qml.qnode(dev)
	def circuit():
		qml.AmplitudeEmbedding(c, wires=wires)
		qhed(wires, ancilla=3)
		return qml.state()

	state = np.asarray(circuit())
	expected = (c - np.roll(c, -1)) / 2
	assert np.allclose(state[1::2], expected, atol=1e-10)


def _classical_edges(img, direction):
	img = np.sin(np.pi * img.numpy() / 2)  # FRQI colour-qubit amplitude
	h = np.zeros_like(img)
	v = np.zeros_like(img)
	h[:, :-1] = np.abs(img[:, :-1] - img[:, 1:])
	v[:-1, :] = np.abs(img[:-1, :] - img[1:, :])
	return {"horizontal": h, "vertical": v, "both": np.maximum(h, v)}[direction]


@pytest.mark.parametrize("direction", ["horizontal", "vertical", "both"])
def test_frqi_edge_detection_matches_classical(direction):
	torch.manual_seed(0)
	img = torch.rand(4, 4, dtype=torch.float64)
	assert np.allclose(frqi_edge_detection(img, direction), _classical_edges(img, direction), atol=1e-8)


def test_frqi_edge_detection_square():
	img = torch.zeros(8, 8, dtype=torch.float64)
	img[2:6, 2:6] = 1.0
	edges = frqi_edge_detection(img)
	assert np.allclose(edges, _classical_edges(img, "both"), atol=1e-8)
	assert edges[3, 1] == pytest.approx(1.0) and edges[3, 5] == pytest.approx(1.0)
	assert edges[0, 0] == pytest.approx(0.0, abs=1e-8)


def test_wrap_keeps_cyclic_difference():
	img = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
	assert np.allclose(frqi_edge_detection(img, "horizontal", wrap=True), [[1, 1], [1, 1]], atol=1e-8)


def test_invalid_inputs():
	with pytest.raises(ValueError):
		frqi_edge_detection(torch.zeros(4, 4), direction="diagonal")
	with pytest.raises(ValueError):
		frqi_edge_detection(torch.zeros(3, 3))
	with pytest.raises(ValueError):
		frqi_edge_detection(torch.zeros(2, 4))
