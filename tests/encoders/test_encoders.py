"""Shared-interface and round-trip tests for every image encoder."""

import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.encoders import (
	AmplitudeEncoder,
	AngleEncoder,
	FRQIEncoder,
	ImageEncoder,
	NEQREncoder,
	amplitude_embedding,
	angle_embedding,
	frqi_embedding,
	neqr_embedding,
)

ENCODERS = {
	"angle": AngleEncoder(),
	"angle_x": AngleEncoder("X"),
	"amplitude": AmplitudeEncoder(),
	"frqi": FRQIEncoder(),
	"neqr": NEQREncoder(),
	"neqr4": NEQREncoder(intensity_bits=4),
}
DIFFERENTIABLE = [k for k, e in ENCODERS.items() if e.differentiable]

# Shapes small enough that angle encoding (one wire per pixel) stays cheap.
SHAPES = [(2, 2), (3, 2), (1, 4), (2, 1, 2)]


def random_image(shape, seed=0):
	rng = np.random.default_rng(seed)
	return rng.uniform(0.05, 1.0, size=shape)


def run(encoder, image, shots=None):
	n = encoder.num_wires(tuple(qml.math.shape(image)))
	wires = list(range(n))
	dev = qml.device("default.qubit", wires=n)

	@qml.qnode(dev)
	def circuit(x):
		encoder(x, wires)
		return encoder.measure(wires)

	if shots is not None:
		circuit = qml.set_shots(circuit, shots=shots)
	return circuit(image)


def expected(encoder, image):
	"""What an exact decode should return for each encoder."""
	if isinstance(encoder, NEQREncoder):
		levels = 2 ** encoder.q - 1
		return np.rint(image * levels) / levels
	return image


def decode(encoder, result, image):
	if isinstance(encoder, AmplitudeEncoder):
		return encoder.decode(result, image.shape, norm=np.linalg.norm(image))
	return encoder.decode(result, image.shape)


@pytest.mark.parametrize("name", ENCODERS)
def test_is_image_encoder(name):
	assert isinstance(ENCODERS[name], ImageEncoder)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", ENCODERS)
def test_exact_round_trip(name, shape):
	encoder = ENCODERS[name]
	image = random_image(shape)
	restored = decode(encoder, run(encoder, image), image)
	assert restored.shape == image.shape
	np.testing.assert_allclose(restored, expected(encoder, image), atol=1e-6)


@pytest.mark.parametrize("name", ENCODERS)
def test_round_trip_with_torch_input(name):
	encoder = ENCODERS[name]
	image = random_image((2, 2), seed=1)
	restored = decode(encoder, run(encoder, torch.tensor(image)), image)
	np.testing.assert_allclose(restored, expected(encoder, image), atol=1e-6)


@pytest.mark.parametrize("name", ["frqi", "neqr", "amplitude", "angle"])
def test_shot_based_round_trip(name):
	encoder = ENCODERS[name]
	image = random_image((4, 4), seed=2)
	restored = decode(encoder, run(encoder, image, shots=40_000), image)
	np.testing.assert_allclose(restored, expected(encoder, image), atol=0.08)


def test_neqr_extremes_are_exact():
	image = np.array([[0.0, 1.0], [1.0, 0.0]])
	np.testing.assert_array_equal(NEQREncoder().decode(run(NEQREncoder(), image), image.shape), image)


@pytest.mark.parametrize("name", DIFFERENTIABLE)
def test_gradients_reach_pixels(name):
	encoder = ENCODERS[name]
	image = torch.tensor(random_image((2, 2), seed=3), requires_grad=True)
	n = encoder.num_wires(tuple(image.shape))
	dev = qml.device("default.qubit", wires=n)

	@qml.qnode(dev, interface="torch", diff_method="backprop")
	def circuit(x):
		encoder(x, range(n))
		return qml.probs(wires=range(n))

	weights = torch.arange(2 ** n, dtype=torch.float64)
	(circuit(image) * weights).sum().backward()
	assert image.grad is not None
	assert torch.isfinite(image.grad).all()
	assert image.grad.abs().sum() > 0


@pytest.mark.parametrize("name", ENCODERS)
def test_wrong_wire_count(name):
	encoder = ENCODERS[name]
	image = random_image((2, 2))
	n = encoder.num_wires(image.shape)
	with pytest.raises(ValueError, match=f"Need {n} wires, but got {n - 1}"):
		encoder(image, list(range(n - 1)))


@pytest.mark.parametrize("name", ENCODERS)
def test_rejects_out_of_range_pixels(name):
	encoder = ENCODERS[name]
	image = np.array([[0.1, 1.2], [0.3, -0.1]])
	with pytest.raises(ValueError, match="normalized between 0 and 1"):
		encoder(image, list(range(encoder.num_wires(image.shape))))


def test_rejects_unsupported_type():
	with pytest.raises(TypeError):
		FRQIEncoder()("not an image", [0, 1, 2])


def test_amplitude_rejects_black_image():
	with pytest.raises(ValueError, match="non-zero"):
		AmplitudeEncoder()(np.zeros((2, 2)), [0, 1])


def test_amplitude_decode_without_norm_is_unit_vector():
	image = random_image((2, 2))
	restored = AmplitudeEncoder().decode(run(AmplitudeEncoder(), image), image.shape)
	np.testing.assert_allclose(restored, image / np.linalg.norm(image), atol=1e-6)


def test_wire_counts():
	assert FRQIEncoder().num_wires((8, 8)) == 1 + 6
	assert NEQREncoder().num_wires((8, 8)) == 8 + 6
	assert NEQREncoder(4).num_wires((3, 3)) == 4 + 4
	assert AmplitudeEncoder().num_wires((8, 8)) == 6
	assert AngleEncoder().num_wires((2, 3)) == 6
	assert FRQIEncoder().num_wires((1,)) == 2


def test_neqr_uses_given_wire_labels():
	"""Regression: controls used to be raw integers instead of wires[...]."""
	image = random_image((2, 2), seed=4)
	encoder = NEQREncoder()
	labels = [f"w{i}" for i in range(encoder.num_wires(image.shape))]
	tape = qml.tape.make_qscript(encoder)(image, labels)
	assert set(tape.wires.labels) <= set(labels)

	dev = qml.device("default.qubit", wires=labels)

	@qml.qnode(dev)
	def circuit():
		encoder(image, labels)
		return qml.probs(wires=labels)

	np.testing.assert_allclose(encoder.decode(circuit(), image.shape), expected(encoder, image), atol=1e-6)


def test_neqr_offset_wires():
	"""Encoding on wires that do not start at 0 must still round-trip."""
	image = random_image((2, 2), seed=5)
	encoder = NEQREncoder()
	wires = list(range(3, 3 + encoder.num_wires(image.shape)))
	dev = qml.device("default.qubit", wires=list(range(wires[-1] + 1)))

	@qml.qnode(dev)
	def circuit():
		encoder(image, wires)
		return qml.probs(wires=wires)

	np.testing.assert_allclose(encoder.decode(circuit(), image.shape), expected(encoder, image), atol=1e-6)


def test_frqi_gate_count():
	"""H on each position qubit plus one controlled RY per pixel, no stray X gates."""
	image = random_image((2, 2))
	tape = qml.tape.make_qscript(FRQIEncoder())(image, [0, 1, 2])
	names = [op.name for op in tape.operations]
	assert names.count("Hadamard") == 2
	assert len(names) == 2 + 4


@pytest.mark.parametrize(
	"fn, encoder",
	[
		(frqi_embedding, FRQIEncoder()),
		(neqr_embedding, NEQREncoder()),
		(angle_embedding, AngleEncoder()),
		(amplitude_embedding, AmplitudeEncoder()),
	],
)
def test_functional_shortcuts_match_classes(fn, encoder):
	image = random_image((2, 2), seed=6)
	wires = list(range(encoder.num_wires(image.shape)))
	a = qml.tape.make_qscript(fn)(image, wires)
	b = qml.tape.make_qscript(encoder)(image, wires)
	assert [op.name for op in a.operations] == [op.name for op in b.operations]
