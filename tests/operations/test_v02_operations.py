"""Beta v0.2 ("quantum image processing") operations against NumPy reference implementations.

The v0.2 release gate from the roadmap: every operation matches a NumPy reference on small
images. ``CASES`` holds the permutations and pixel operations, compared state by state.
The geometric tools that need extra wires or post-selection (``translate_full``,
``scale_up``, ``scale_down``, ``qualpi_rotate``, ``qualpi_scale``) are compared on the
decoded image in :mod:`tests.operations.test_v02_geometric`, and the colour, transform,
filtering and edge-detection operations in :mod:`tests.operations.test_v02_processing`.
``PLANNED`` lists roadmap operations that are not built yet (none left for v0.2). A planned
name that appears in :mod:`hanai.operations` fails ``test_planned_operation_not_exported_yet``
until it moves into a gate file with its NumPy reference.
"""

import numpy as np
import pennylane as qml
import pytest

import hanai.operations as ops
from hanai.encoders import frqi_embedding, gqir_embedding, neqr_embedding
from hanai.operations import frqi_position_registers, invert, neqr_position_registers, translate

# Asymmetric images so that every operation changes the state.
SQUARE = np.arange(16, dtype=np.float64).reshape(4, 4) / 15.0
# NEQR stores round(p * 255): use exact multiples of 1/255 so the references are exact.
SQUARE_NEQR = np.arange(16, dtype=np.float64).reshape(4, 4) * 17 / 255.0

# (name, operation(row_wires, col_wires, intensity_wires), NumPy reference)
CASES = [
	("translate_right", lambda r, c, i: translate(r, c, cols=1), lambda a: np.roll(a, 1, axis=1)),
	("translate_up_left", lambda r, c, i: translate(r, c, rows=-1, cols=-3),
	 lambda a: np.roll(a, (-1, -3), axis=(0, 1))),
	("translate_wrap", lambda r, c, i: translate(r, c, rows=5, cols=4), lambda a: np.roll(a, 1, axis=0)),
	("invert", lambda r, c, i: invert(i), lambda a: 1.0 - a),
	("invert_then_translate", lambda r, c, i: (invert(i), translate(r, c, rows=2)),
	 lambda a: np.roll(1.0 - a, 2, axis=0)),
]

PLANNED: list = []


def _registers(wires, layout):
	"""(row_wires, col_wires, intensity_wires) for the square 4x4 layouts used here."""
	if layout == "frqi":
		return (*frqi_position_registers(wires), wires[:1])
	return (*neqr_position_registers(wires), wires[:8])


def _state(embedding, wires, image, op=None, layout="frqi"):
	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		embedding(image)
		if op is not None:
			op(*_registers(wires, layout))
		return qml.state()

	return np.asarray(circuit())


@pytest.mark.parametrize("name,op,reference", CASES, ids=[c[0] for c in CASES])
def test_frqi_matches_numpy(name, op, reference):
	wires = list(range(5))
	embed = lambda img: frqi_embedding(img, wires)
	assert np.allclose(_state(embed, wires, SQUARE, op), _state(embed, wires, reference(SQUARE)), atol=1e-8)


@pytest.mark.parametrize("name,op,reference", CASES, ids=[c[0] for c in CASES])
def test_neqr_matches_numpy(name, op, reference):
	wires = list(range(12))
	embed = lambda img: neqr_embedding(img, wires)
	expected = _state(embed, wires, reference(SQUARE_NEQR), layout="neqr")
	assert np.allclose(_state(embed, wires, SQUARE_NEQR, op, layout="neqr"), expected, atol=1e-8)


def test_translate_non_square_gqir():
	"""2 x 4 GQIR image: one row qubit and two column qubits, after 8 intensity qubits."""
	image = np.arange(8, dtype=np.float64).reshape(2, 4) * 30 / 255.0
	wires = list(range(11))
	embed = lambda img: gqir_embedding(img, wires)


	@qml.qnode(qml.device("default.qubit", wires=wires))
	def shifted():
		embed(image)
		translate(wires[8:9], wires[9:], rows=1, cols=-1)
		return qml.state()

	expected = _state(embed, wires, np.roll(image, (1, -1), axis=(0, 1)))
	assert np.allclose(np.asarray(shifted()), expected, atol=1e-8)


def test_zero_shift_adds_no_gates():
	tape = qml.tape.make_qscript(translate)([0, 1], [2, 3], rows=4, cols=0)
	assert len(tape.operations) == 0


def test_translate_rejects_empty_register():
	with pytest.raises(ValueError, match="non-empty"):
		qml.tape.make_qscript(translate)([], [0, 1], rows=1)


def test_invert_accepts_single_wire_and_rejects_none():
	assert len(qml.tape.make_qscript(invert)(0).operations) == 1
	with pytest.raises(ValueError, match="at least one"):
		qml.tape.make_qscript(invert)([])


@pytest.mark.parametrize("name", PLANNED)
def test_planned_operation_not_exported_yet(name):
	if not hasattr(ops, name):
		pytest.skip(f"{name} is planned for v0.2 and not built yet")
	pytest.fail(f"{name} is now exported: move it into CASES with a NumPy reference")


def test_every_v02_operation_is_built():
	"""The v0.2 gate: every roadmap operation is exported, so nothing is left in PLANNED."""
	assert PLANNED == []
	for name in [
		"translate", "translate_full", "scale_up", "scale_down", "qualpi_rotate", "qualpi_scale",
		"invert", "colour_transform", "swap_channels",
		"image_qft", "hadamard_transform", "haar_wavelet", "d4_wavelet",
		"low_pass", "high_pass", "qsobel", "laplacian_edge_detection",
	]:
		assert hasattr(ops, name), name
