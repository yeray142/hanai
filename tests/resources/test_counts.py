"""Tests for hanai.resources."""

import numpy as np
import pennylane as qml
import pytest

from hanai.encoders import AmplitudeEncoder, AngleEncoder, FRQIEncoder, NEQREncoder
from hanai.resources import (
	DEFAULT_GATE_SET,
	ResourceCount,
	circuit_resources,
	compare_encoders,
	encoder_resources,
	resource_table,
)

ENCODERS = [FRQIEncoder(), NEQREncoder(2), AngleEncoder(), AmplitudeEncoder()]


def test_counts_a_hand_written_circuit():
	def qfunc():
		qml.Hadamard(0)
		qml.CNOT([0, 1])
		qml.RZ(0.3, 2)
		qml.Toffoli([0, 1, 2])
		qml.GlobalPhase(0.1)  # ignored: no physical effect

	counts = circuit_resources(qfunc, decompose=False)
	assert counts == ResourceCount(
		num_wires=3, depth=3, num_gates=4, two_qubit_gates=1, multi_qubit_gates=1,
		gate_counts={"Hadamard": 1, "CNOT": 1, "RZ": 1, "Toffoli": 1}, decomposed=False,
	)


def test_depth_counts_parallel_gates_once():
	def qfunc():
		for w in range(4):
			qml.Hadamard(w)
		qml.CNOT([0, 1])
		qml.CNOT([2, 3])

	assert circuit_resources(qfunc).depth == 2


def test_extra_wires_and_empty_circuit():
	counts = circuit_resources(lambda: None, wires=[0, 1, 2])
	assert (counts.num_wires, counts.depth, counts.num_gates) == (3, 0, 0)


def test_kwargs_and_measurements_are_passed_and_ignored():
	def qfunc(theta, wire=0):
		qml.RX(theta, wire)
		return qml.expval(qml.PauliZ(wire))

	counts = circuit_resources(qfunc, 0.5, wire=3)
	assert counts.gate_counts == {"RX": 1}
	assert counts.num_wires == 1


def test_decomposition_reaches_the_gate_set():
	counts = circuit_resources(lambda: qml.Toffoli([0, 1, 2]))
	assert counts.multi_qubit_gates == 0
	assert set(counts.gate_counts) <= DEFAULT_GATE_SET
	assert counts.two_qubit_gates == counts.gate_counts["CNOT"] == 6


def test_custom_gate_set():
	basis = {"CNOT", "Hadamard", "RZ"}
	counts = circuit_resources(lambda: qml.CZ([0, 1]), gate_set=basis)
	assert set(counts.gate_counts) <= basis
	assert counts.gate_counts["CNOT"] >= 1


@pytest.mark.parametrize("encoder", ENCODERS, ids=lambda e: type(e).__name__)
def test_encoder_counts_match_num_wires_and_basis(encoder):
	counts = encoder_resources(encoder, (4, 4))
	assert counts.num_wires == encoder.num_wires((4, 4))
	assert counts.multi_qubit_gates == 0
	assert set(counts.gate_counts) <= DEFAULT_GATE_SET
	assert counts.decomposed


@pytest.mark.parametrize("encoder", ENCODERS, ids=lambda e: type(e).__name__)
def test_decomposed_circuit_prepares_the_same_state(encoder):
	"""The counted (decomposed) circuit is equivalent to the encoder's own circuit."""
	image = np.random.default_rng(1).uniform(0.05, 0.95, size=(2, 2))
	wires = list(range(encoder.num_wires(image.shape)))
	dev = qml.device("default.qubit", wires=wires)

	@qml.qnode(dev)
	def original():
		encoder(image, wires)
		return qml.state()

	decomposed = qml.transforms.decompose(original, gate_set=set(DEFAULT_GATE_SET))
	assert qml.math.fidelity_statevector(original(), decomposed()) == pytest.approx(1.0)


def test_angle_encoder_is_one_layer():
	counts = encoder_resources(AngleEncoder(), np.full((2, 3), 0.5))
	assert counts == ResourceCount(6, 1, 6, 0, 0, {"RY": 6})


def test_neqr_cost_depends_on_pixels():
	black = encoder_resources(NEQREncoder(2), np.zeros((2, 2)), decompose=False)
	white = encoder_resources(NEQREncoder(2), np.ones((2, 2)), decompose=False)
	assert black.gate_counts == {"Hadamard": 2}
	assert white.gate_counts == {"Hadamard": 2, "MultiControlledX": 8}


def test_shape_means_a_reproducible_image_and_lists_work():
	a = encoder_resources(NEQREncoder(4), (2, 2))
	b = encoder_resources(NEQREncoder(4), (2, 2))
	assert a == b
	as_list = encoder_resources(FRQIEncoder(), [[0.1, 0.2], [0.3, 0.4]])
	assert as_list.num_wires == 3


def test_as_dict():
	d = encoder_resources(AngleEncoder(), np.full(2, 0.5)).as_dict()
	assert d == {
		"num_wires": 2, "depth": 1, "num_gates": 2, "two_qubit_gates": 0,
		"multi_qubit_gates": 0, "gate_counts": {"RY": 2}, "decomposed": True,
	}


def test_compare_encoders_with_mapping_and_sequence():
	by_name = compare_encoders({"a": FRQIEncoder(), "b": AmplitudeEncoder()}, (2, 2))
	assert list(by_name) == ["a", "b"]
	by_class = compare_encoders([FRQIEncoder(), AmplitudeEncoder()], (2, 2))
	assert list(by_class) == ["FRQIEncoder", "AmplitudeEncoder"]
	assert by_class["FRQIEncoder"] == by_name["a"]


def test_resource_table_layout():
	results = compare_encoders({"Angle": AngleEncoder()}, (2, 2))
	table = resource_table(results)
	lines = table.splitlines()
	assert lines[0].split("|")[1].strip() == "Encoder"
	assert "3+ qubit gates" not in lines[0]
	assert lines[2].startswith("| `Angle`")
	assert table.endswith("\n")


def test_resource_table_adds_multi_qubit_column():
	results = compare_encoders([FRQIEncoder()], (2, 2), decompose=False)
	table = resource_table(results, first_column="Representation")
	assert "Representation" in table and "3+ qubit gates" in table
