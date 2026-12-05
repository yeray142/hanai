import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.encoders import frqi_embedding, neqr_embedding
from hanai.operations import (
	flip_horizontal, flip_vertical, transpose, rotate_90, rotate_180, rotate,
	frqi_position_registers, neqr_position_registers,
)

# Distinct, asymmetric 4x4 image so every transformation gives a different state.
IMAGE = torch.arange(16, dtype=torch.float64).reshape(4, 4) / 15.0
# NEQR stores int(p * 255); use exact multiples of 1/255 and a 4x4 image.
NEQR_IMAGE = torch.arange(16, dtype=torch.float64).reshape(4, 4) * 16 / 255.0

CASES = [
	("flip_horizontal", lambda r, c: flip_horizontal(c), lambda a: torch.flip(a, dims=[1])),
	("flip_vertical", lambda r, c: flip_vertical(r), lambda a: torch.flip(a, dims=[0])),
	("transpose", lambda r, c: transpose(r, c), lambda a: a.T.contiguous()),
	("rotate_180", lambda r, c: rotate_180(r, c), lambda a: torch.rot90(a, 2)),
	("rotate_90_ccw", lambda r, c: rotate_90(r, c), lambda a: torch.rot90(a, 1)),
	("rotate_90_cw", lambda r, c: rotate_90(r, c, clockwise=True), lambda a: torch.rot90(a, -1)),
	("rotate_3", lambda r, c: rotate(r, c, 3), lambda a: torch.rot90(a, 3)),
	("rotate_-1", lambda r, c: rotate(r, c, -1), lambda a: torch.rot90(a, -1)),
	("rotate_4", lambda r, c: rotate(r, c, 4), lambda a: a),
]


def _frqi_state(image, op=None):
	wires = list(range(5))
	dev = qml.device("default.qubit", wires=wires)

	@qml.qnode(dev)
	def circuit():
		frqi_embedding(image, wires)
		if op is not None:
			op(*frqi_position_registers(wires))
		return qml.state()

	return np.asarray(circuit())


def _neqr_state(image, op=None):
	wires = list(range(12))
	dev = qml.device("default.qubit", wires=wires)

	@qml.qnode(dev)
	def circuit():
		neqr_embedding(image, wires)
		if op is not None:
			op(*neqr_position_registers(wires))
		return qml.state()

	return np.asarray(circuit())


@pytest.mark.parametrize("name,op,classical", CASES, ids=[c[0] for c in CASES])
def test_frqi_matches_classical(name, op, classical):
	assert np.allclose(_frqi_state(IMAGE, op), _frqi_state(classical(IMAGE)), atol=1e-10)


@pytest.mark.parametrize("name,op,classical", CASES, ids=[c[0] for c in CASES])
def test_neqr_matches_classical(name, op, classical):
	assert np.allclose(_neqr_state(NEQR_IMAGE, op), _neqr_state(classical(NEQR_IMAGE)), atol=1e-10)


def test_operations_are_not_identity():
	base = _frqi_state(IMAGE)
	for name, op, _ in CASES[:-1]:
		assert not np.allclose(_frqi_state(IMAGE, op), base), name


def test_non_square_registers_rejected():
	with pytest.raises(ValueError, match="square"):
		transpose([0, 1], [2])
	with pytest.raises(ValueError, match="square"):
		rotate_90([0], [1, 2])


def test_register_helpers():
	assert frqi_position_registers([0, 1, 2, 3, 4]) == ([1, 2], [3, 4])
	assert neqr_position_registers(list(range(12))) == ([10, 11], [8, 9])
	with pytest.raises(ValueError):
		frqi_position_registers([0, 1, 2, 3])
