"""Round-trip and layout tests for the colour encoders: MCQI, NCQI and QSMC/QSNC."""

import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.encoders import (
	FRQIEncoder,
	ImageEncoder,
	MCQIEncoder,
	NCQIEncoder,
	QSMCEncoder,
	mcqi_embedding,
	ncqi_embedding,
	qsmc_embedding,
)

ENCODERS = {
	"mcqi": MCQIEncoder(),
	"ncqi2": NCQIEncoder(intensity_bits=2),
	"ncqi3": NCQIEncoder(intensity_bits=3),
	"qsmc": QSMCEncoder(),
}
DIFFERENTIABLE = [k for k, e in ENCODERS.items() if e.differentiable]

# Channel-first colour images: RGB, RGBA, two channels, a one-channel image and a
# non-power-of-two size, at the roadmap's 4x4 and 8x8 test sizes.
SHAPES = [(3, 4, 4), (4, 4, 4), (2, 2, 3), (1, 4, 4), (3, 3, 5), (3, 8, 8)]


def random_image(shape, seed=0):
	return np.random.default_rng(seed).uniform(0.05, 1.0, size=shape)


def run(encoder, image, shots=None):
	n = encoder.num_wires(tuple(qml.math.shape(image)))
	wires = list(range(n))

	@qml.qnode(qml.device("default.qubit", wires=n))
	def circuit(x):
		encoder(x, wires)
		return encoder.measure(wires)

	if shots is not None:
		circuit = qml.set_shots(circuit, shots=shots)
	return circuit(image)


def expected(encoder, image):
	if isinstance(encoder, NCQIEncoder):
		levels = 2 ** encoder.q - 1
		return np.rint(image * levels) / levels
	return image


@pytest.mark.parametrize("name", ENCODERS)
def test_is_image_encoder(name):
	assert isinstance(ENCODERS[name], ImageEncoder)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("name", ENCODERS)
def test_exact_round_trip(name, shape):
	encoder = ENCODERS[name]
	image = random_image(shape)
	restored = encoder.decode(run(encoder, image), image.shape)
	assert restored.shape == image.shape
	np.testing.assert_allclose(restored, expected(encoder, image), atol=1e-6)


@pytest.mark.parametrize("name", ENCODERS)
def test_round_trip_with_torch_input(name):
	encoder = ENCODERS[name]
	image = random_image((3, 2, 2), seed=1)
	restored = encoder.decode(run(encoder, torch.tensor(image)), image.shape)
	np.testing.assert_allclose(restored, expected(encoder, image), atol=1e-6)


@pytest.mark.parametrize("name", ENCODERS)
def test_shot_based_round_trip(name):
	encoder = ENCODERS[name]
	image = random_image((3, 4, 4), seed=2)
	restored = encoder.decode(run(encoder, image, shots=60_000), image.shape)
	np.testing.assert_allclose(restored, expected(encoder, image), atol=0.1)


@pytest.mark.parametrize("name", DIFFERENTIABLE)
def test_gradients_reach_pixels(name):
	encoder = ENCODERS[name]
	image = torch.tensor(random_image((3, 2, 2), seed=3), requires_grad=True)
	n = encoder.num_wires(tuple(image.shape))

	@qml.qnode(qml.device("default.qubit", wires=n), interface="torch", diff_method="backprop")
	def circuit(x):
		encoder(x, range(n))
		return qml.probs(wires=range(n))

	(circuit(image) * torch.arange(2 ** n, dtype=torch.float64)).sum().backward()
	assert torch.isfinite(image.grad).all()
	assert (image.grad != 0).all(), "every pixel should influence the state"


def test_ncqi_is_not_differentiable():
	assert NCQIEncoder.differentiable is False


def test_wire_counts():
	# MCQI: colour qubit + 2 channel qubits (RGB or RGBa) + 2m position qubits.
	assert MCQIEncoder().num_wires((3, 8, 8)) == 1 + 2 + 6
	assert MCQIEncoder().num_wires((4, 8, 8)) == 1 + 2 + 6
	assert MCQIEncoder().num_wires((1, 8, 8)) == FRQIEncoder().num_wires((8, 8))
	assert MCQIEncoder().num_wires((5, 3, 3)) == 1 + 3 + 4
	# NCQI: 3q colour qubits + 2m position qubits.
	assert NCQIEncoder().num_wires((3, 8, 8)) == 24 + 6
	assert NCQIEncoder(2).num_wires((3, 4, 4)) == 6 + 4
	# QSMC/QSNC: colour + coordinate qubit + 2m position qubits.
	assert QSMCEncoder().num_wires((8, 8)) == 2 + 6
	assert QSMCEncoder().num_wires((3, 4, 4)) == 2 + 6


@pytest.mark.parametrize("encoder", [MCQIEncoder(), NCQIEncoder()], ids=["mcqi", "ncqi"])
@pytest.mark.parametrize("shape", [(4,), ()], ids=str)
def test_channel_encoders_need_a_channel_axis(encoder, shape):
	with pytest.raises(ValueError, match="channel-first"):
		encoder.num_wires(shape)


def test_ncqi_rejects_bad_intensity_bits():
	for bad in (0, -1, 2.5):
		with pytest.raises(ValueError, match="positive integer"):
			NCQIEncoder(bad)


@pytest.mark.parametrize("name", ENCODERS)
def test_wrong_wire_count(name):
	encoder = ENCODERS[name]
	image = random_image((3, 2, 2))
	n = encoder.num_wires(image.shape)
	with pytest.raises(ValueError, match=f"Need {n} wires, but got {n - 1}"):
		encoder(image, list(range(n - 1)))


@pytest.mark.parametrize("name", ENCODERS)
def test_rejects_out_of_range_pixels(name):
	encoder = ENCODERS[name]
	image = random_image((3, 2, 2))
	image[0, 0, 0] = 1.5
	with pytest.raises(ValueError, match="normalized between 0 and 1"):
		encoder(image, list(range(encoder.num_wires(image.shape))))


def test_mcqi_one_channel_matches_frqi():
	image = random_image((2, 2), seed=4)
	mcqi = run(MCQIEncoder(), image[None])
	frqi = run(FRQIEncoder(), image)
	np.testing.assert_allclose(mcqi, frqi, atol=1e-10)


def test_mcqi_layout_channel_register_selects_channel():
	"""Fixing the channel register to j must leave channel j as an FRQI image."""
	image = random_image((3, 2, 2), seed=5)
	probs = np.asarray(run(MCQIEncoder(), image)).reshape(2, 4, 4)  # [colour, channel, pos]
	for j in range(3):
		theta = np.pi / 2 * image[j].ravel()
		np.testing.assert_allclose(probs[0, j], np.cos(theta) ** 2 / 16, atol=1e-10)
		np.testing.assert_allclose(probs[1, j], np.sin(theta) ** 2 / 16, atol=1e-10)
	# RGB leaves the alpha slot at angle 0.
	np.testing.assert_allclose(probs[0, 3], 1 / 16, atol=1e-10)
	np.testing.assert_allclose(probs[1, 3], 0, atol=1e-10)


def test_ncqi_layout_red_bits_come_first():
	"""Pure red, green and blue pixels set only their own channel's bits."""
	image = np.zeros((3, 1, 4))
	image[0, 0, 0] = image[1, 0, 1] = image[2, 0, 2] = 1.0  # pixel 3 stays black
	encoder = NCQIEncoder(intensity_bits=2)
	probs = np.asarray(run(encoder, image)).reshape(2 ** 6, 4)
	words = np.argmax(probs, axis=0)
	assert list(words) == [0b110000, 0b001100, 0b000011, 0b000000]


def test_ncqi_extremes_are_exact():
	image = np.array([[[0.0, 1.0]], [[1.0, 0.0]], [[1.0, 1.0]]])
	encoder = NCQIEncoder(intensity_bits=3)
	np.testing.assert_array_equal(encoder.decode(run(encoder, image), image.shape), image)


@pytest.mark.parametrize("shape", [(4, 4), (3, 2, 2), (5,), (1,)], ids=str)
def test_qsmc_decodes_coordinates(shape):
	encoder = QSMCEncoder()
	image = random_image(shape, seed=6)
	coords = encoder.decode_coordinates(run(encoder, image), image.shape)
	assert coords.shape == image.shape
	np.testing.assert_array_equal(coords.ravel(), np.arange(image.size))


def test_qsmc_coordinate_angles_span_quarter_turn():
	angles = QSMCEncoder.coordinate_angles(16)
	assert angles[0] == 0 and np.isclose(angles[-1], np.pi / 2)
	assert np.all(np.diff(angles) > 0)
	assert QSMCEncoder.coordinate_angles(1).tolist() == [0.0]


def test_qsmc_colour_marginal_matches_frqi():
	"""Tracing out the coordinate qubit leaves exactly the FRQI state's statistics."""
	image = random_image((2, 4), seed=7)
	n = QSMCEncoder().num_wires(image.shape)

	@qml.qnode(qml.device("default.qubit", wires=n))
	def colour_and_position(x):
		QSMCEncoder()(x, range(n))
		return qml.probs(wires=[0, *range(2, n)])

	np.testing.assert_allclose(colour_and_position(image), run(FRQIEncoder(), image), atol=1e-10)


@pytest.mark.parametrize("name", ENCODERS)
def test_uses_given_wire_labels(name):
	encoder = ENCODERS[name]
	image = random_image((3, 2, 2), seed=8)
	labels = [f"w{i}" for i in range(encoder.num_wires(image.shape))]
	tape = qml.tape.make_qscript(encoder)(image, labels)
	assert set(tape.wires.labels) <= set(labels)


@pytest.mark.parametrize(
	"fn, encoder, kwargs",
	[
		(mcqi_embedding, MCQIEncoder(), {}),
		(ncqi_embedding, NCQIEncoder(2), {"intensity_bits": 2}),
		(qsmc_embedding, QSMCEncoder(), {}),
	],
	ids=["mcqi", "ncqi", "qsmc"],
)
def test_functional_shortcuts_match_classes(fn, encoder, kwargs):
	image = random_image((3, 2, 2), seed=9)
	wires = list(range(encoder.num_wires(image.shape)))
	a = qml.tape.make_qscript(fn)(image, wires, **kwargs)
	b = qml.tape.make_qscript(encoder)(image, wires)
	assert [op.name for op in a.operations] == [op.name for op in b.operations]
