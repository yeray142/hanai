"""Tests for hanai.encoders.state_to_image."""

import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.encoders import (
	AmplitudeEncoder,
	AngleEncoder,
	FRQIEncoder,
	MCQIEncoder,
	NEQREncoder,
	QubitLatticeEncoder,
	RealKetEncoder,
	state_to_image,
)
from hanai.operations import frqi_position_registers, rotate_90

IMAGE = np.random.default_rng(0).uniform(0.05, 1.0, size=(2, 2))


def encoded_state(encoder, image, wires=None):
	wires = list(range(encoder.num_wires(image.shape))) if wires is None else wires

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(image, wires)
		return qml.state()

	return circuit()


@pytest.mark.parametrize(
	"encoder",
	[FRQIEncoder(), AngleEncoder(), QubitLatticeEncoder(), NEQREncoder(2)],
	ids=lambda e: type(e).__name__,
)
def test_round_trip(encoder):
	expected = np.rint(IMAGE * 3) / 3 if isinstance(encoder, NEQREncoder) else IMAGE
	restored = state_to_image(encoder, encoded_state(encoder, IMAGE), IMAGE.shape)
	np.testing.assert_allclose(restored, expected, atol=1e-6)


@pytest.mark.parametrize("encoder", [AmplitudeEncoder(), RealKetEncoder()], ids=lambda e: type(e).__name__)
def test_decode_kwargs_are_passed(encoder):
	state = encoded_state(encoder, IMAGE)
	restored = state_to_image(encoder, state, IMAGE.shape, norm=np.linalg.norm(IMAGE))
	np.testing.assert_allclose(restored, IMAGE, atol=1e-6)


def test_colour_image_and_torch_state():
	image = np.random.default_rng(1).uniform(size=(3, 2, 2))
	state = torch.tensor(encoded_state(MCQIEncoder(), image))
	np.testing.assert_allclose(state_to_image(MCQIEncoder(), state, image.shape), image, atol=1e-6)


def test_custom_wire_labels():
	wires = ["c", "p0", "p1"]
	state = encoded_state(FRQIEncoder(), IMAGE, wires)
	np.testing.assert_allclose(state_to_image(FRQIEncoder(), state, IMAGE.shape, wires=wires), IMAGE, atol=1e-6)


def test_reads_a_processed_state():
	encoder = FRQIEncoder()
	wires = list(range(encoder.num_wires(IMAGE.shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(IMAGE, wires)
		rotate_90(*frqi_position_registers(wires))
		return qml.state()

	rotated = state_to_image(encoder, circuit(), IMAGE.shape)
	np.testing.assert_allclose(rotated, np.rot90(IMAGE), atol=1e-6)


def test_wrong_state_length():
	with pytest.raises(ValueError, match="does not fit 3 wires"):
		state_to_image(FRQIEncoder(), np.ones(4) / 2, (2, 2))
