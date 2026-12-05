"""Tests for the v0.1 grayscale representations: GQIR, Real Ket and qubit lattice."""

import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.encoders import (
	AmplitudeEncoder,
	GQIREncoder,
	ImageEncoder,
	NEQREncoder,
	QubitLatticeEncoder,
	RealKetEncoder,
	gqir_embedding,
	qubit_lattice_embedding,
	real_ket_embedding,
)

ENCODERS = {
	"gqir": GQIREncoder(),
	"gqir3": GQIREncoder(intensity_bits=3),
	"real_ket": RealKetEncoder(),
	"lattice": QubitLatticeEncoder(),
	"lattice3": QubitLatticeEncoder(copies=3),
}
DIFFERENTIABLE = [k for k, e in ENCODERS.items() if e.differentiable]

# Non-power-of-two sizes are the point of GQIR; keep pixel counts small for the lattice.
SHAPES = [(2, 2), (3, 2), (1, 4), (2, 3), (2, 1, 2)]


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
	if isinstance(encoder, GQIREncoder):
		levels = 2 ** encoder.q - 1
		return np.rint(image * levels) / levels
	return image


def decode(encoder, result, image):
	if isinstance(encoder, RealKetEncoder):
		return encoder.decode(result, image.shape, norm=np.linalg.norm(image))
	return encoder.decode(result, image.shape)


def state(fn, n):
	@qml.qnode(qml.device("default.qubit", wires=n))
	def circuit():
		fn()
		return qml.state()

	return circuit()


# ------------------------------------------------------------- shared contract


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
	image = random_image((2, 3), seed=1)
	restored = decode(encoder, run(encoder, torch.tensor(image)), image)
	np.testing.assert_allclose(restored, expected(encoder, image), atol=1e-6)


@pytest.mark.parametrize("shape", [(4, 4), (8, 8)])
@pytest.mark.parametrize("name", ["gqir", "real_ket"])
def test_round_trip_on_roadmap_sizes(name, shape):
	"""v0.1 'done when': round trip on 4x4 and 8x8 images (the lattice needs 64 qubits for 8x8)."""
	encoder = ENCODERS[name]
	image = random_image(shape, seed=7)
	np.testing.assert_allclose(decode(encoder, run(encoder, image), image), expected(encoder, image), atol=1e-6)


@pytest.mark.parametrize("name, shape", [("gqir3", (3, 5)), ("real_ket", (4, 4)), ("lattice", (4, 4))])
def test_shot_based_round_trip(name, shape):
	encoder = ENCODERS[name]
	image = random_image(shape, seed=2)
	restored = decode(encoder, run(encoder, image, shots=40_000), image)
	np.testing.assert_allclose(restored, expected(encoder, image), atol=0.08)


@pytest.mark.parametrize("name", DIFFERENTIABLE)
def test_gradients_reach_pixels(name):
	encoder = ENCODERS[name]
	image = torch.tensor(random_image((2, 3), seed=3), requires_grad=True)
	n = encoder.num_wires(tuple(image.shape))

	@qml.qnode(qml.device("default.qubit", wires=n), interface="torch", diff_method="backprop")
	def circuit(x):
		encoder(x, range(n))
		return qml.probs(wires=range(n))

	(circuit(image) * torch.arange(2 ** n, dtype=torch.float64)).sum().backward()
	assert torch.isfinite(image.grad).all()
	assert image.grad.abs().sum() > 0


@pytest.mark.parametrize("name", ENCODERS)
def test_wrong_wire_count(name):
	encoder = ENCODERS[name]
	image = random_image((2, 3))
	n = encoder.num_wires(image.shape)
	with pytest.raises(ValueError, match=f"Need {n} wires, but got {n - 1}"):
		encoder(image, list(range(n - 1)))


@pytest.mark.parametrize("name", ENCODERS)
def test_rejects_out_of_range_pixels(name):
	encoder = ENCODERS[name]
	image = np.array([[0.1, 1.2], [0.3, -0.1]])
	with pytest.raises(ValueError, match="normalized between 0 and 1"):
		encoder(image, list(range(encoder.num_wires(image.shape))))


@pytest.mark.parametrize(
	"fn, encoder",
	[
		(gqir_embedding, GQIREncoder()),
		(real_ket_embedding, RealKetEncoder()),
		(qubit_lattice_embedding, QubitLatticeEncoder()),
	],
)
def test_functional_shortcuts_match_classes(fn, encoder):
	image = random_image((2, 3), seed=6)
	wires = list(range(encoder.num_wires(image.shape)))
	a = qml.tape.make_qscript(fn)(image, wires)
	b = qml.tape.make_qscript(encoder)(image, wires)
	assert [op.name for op in a.operations] == [op.name for op in b.operations]


@pytest.mark.parametrize("cls, arg", [(GQIREncoder, 0), (GQIREncoder, 2.0), (QubitLatticeEncoder, 0)])
def test_rejects_bad_constructor_args(cls, arg):
	with pytest.raises(ValueError):
		cls(arg)


def test_wire_counts():
	assert GQIREncoder().num_wires((3, 5)) == 8 + 2 + 3
	assert GQIREncoder(4).num_wires((8, 8)) == 4 + 6
	assert GQIREncoder(1).num_wires((1, 1)) == 1 + 1 + 1
	assert GQIREncoder(2).num_wires((5,)) == 2 + 3
	assert RealKetEncoder().num_wires((8, 8)) == 6
	assert RealKetEncoder().num_wires((3, 5)) == 2 + 3
	assert QubitLatticeEncoder().num_wires((3, 3)) == 9
	assert QubitLatticeEncoder(copies=4).num_wires((2, 2)) == 16


# --------------------------------------------------------------------- GQIR


def test_gqir_matches_neqr_on_square_power_of_two():
	image = random_image((4, 4), seed=8)
	gqir, neqr = GQIREncoder(3), NEQREncoder(3)
	n = gqir.num_wires(image.shape)
	assert n == neqr.num_wires(image.shape)
	np.testing.assert_allclose(
		state(lambda: gqir(image, range(n)), n), state(lambda: neqr(image, range(n)), n), atol=1e-12
	)


def test_gqir_rows_and_columns_have_own_registers():
	"""Pixel (y, x) of a 3x5 image sits at |y>|x> with 2 row and 3 column qubits."""
	image = np.zeros((3, 5))
	image[1, 2] = 1.0
	encoder = GQIREncoder(intensity_bits=1)
	probs = run(encoder, image).reshape(2, 4, 8)  # [intensity, row, column]
	lit = np.argwhere(probs[1] > 0)
	np.testing.assert_array_equal(lit, [[1, 2]])
	assert probs[1, 1, 2] == pytest.approx(1 / 32)


def test_gqir_registers():
	encoder = GQIREncoder(intensity_bits=2)
	intensity, (rows, cols) = encoder.registers(list("abcdefg"), (3, 5))
	assert intensity == ["a", "b"] and rows == ["c", "d"] and cols == ["e", "f", "g"]
	with pytest.raises(ValueError, match="Need 7 wires"):
		encoder.registers(range(6), (3, 5))


def test_gqir_extremes_are_exact_and_labels_work():
	image = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
	encoder = GQIREncoder()
	labels = [f"w{i}" for i in range(encoder.num_wires(image.shape))]

	@qml.qnode(qml.device("default.qubit", wires=labels))
	def circuit():
		encoder(image, labels)
		return encoder.measure(labels)

	np.testing.assert_array_equal(encoder.decode(circuit(), image.shape), image)


# ----------------------------------------------------------------- Real Ket


def test_real_ket_quadtree_order():
	"""Amplitude of pixel (y, x) of a 4x4 image sits at basis |y1 x1 y0 x0>."""
	image = np.arange(1, 17, dtype=float).reshape(4, 4) / 16
	psi = state(lambda: RealKetEncoder()(image, range(4)), 4).real * np.linalg.norm(image)
	for y in range(4):
		for x in range(4):
			index = ((y >> 1) << 3) | ((x >> 1) << 2) | ((y & 1) << 1) | (x & 1)
			assert psi[index] == pytest.approx(image[y, x])


def test_real_ket_is_a_permuted_amplitude_encoding():
	image = random_image((4, 4), seed=9)
	rk = state(lambda: RealKetEncoder()(image, range(4)), 4)
	amp = state(lambda: AmplitudeEncoder()(image, range(4)), 4)
	np.testing.assert_allclose(np.sort(np.abs(rk)), np.sort(np.abs(amp)), atol=1e-12)


def test_real_ket_wire_bits():
	assert RealKetEncoder().wire_bits((4, 4)) == [(0, 1), (1, 1), (0, 0), (1, 0)]
	assert RealKetEncoder().wire_bits((2, 8)) == [(0, 0), (1, 2), (1, 1), (1, 0)]


def test_real_ket_rejects_black_image_and_decodes_unit_norm():
	with pytest.raises(ValueError, match="non-zero"):
		RealKetEncoder()(np.zeros((2, 2)), [0, 1])
	image = random_image((3, 3), seed=10)
	restored = RealKetEncoder().decode(run(RealKetEncoder(), image), image.shape)
	np.testing.assert_allclose(restored, image / np.linalg.norm(image), atol=1e-6)


# ------------------------------------------------------------ qubit lattice


def test_lattice_layout():
	encoder = QubitLatticeEncoder(copies=2)
	grid = encoder.lattice(range(12), (2, 3))
	assert grid.shape == (2, 2, 3)
	assert grid[0, 1, 2] == 5 and grid[1, 0, 0] == 6
	with pytest.raises(ValueError, match="Need 12 wires"):
		encoder.lattice(range(6), (2, 3))


def test_lattice_is_depth_one_product_state():
	image = random_image((2, 2), seed=11)
	tape = qml.tape.make_qscript(QubitLatticeEncoder(copies=2))(image, range(8))
	assert [op.name for op in tape.operations] == ["RY"] * 8
	assert len({op.wires[0] for op in tape.operations}) == 8


def test_lattice_copies_reduce_shot_noise():
	image = random_image((1, 2), seed=12)
	errors = {}
	for copies in (1, 6):
		encoder = QubitLatticeEncoder(copies)
		n = encoder.num_wires(image.shape)

		@qml.set_shots(shots=200)
		@qml.qnode(qml.device("default.qubit", wires=n, seed=1234))
		def circuit():
			encoder(image, range(n))
			return encoder.measure(range(n))

		errors[copies] = np.mean([np.abs(encoder.decode(circuit(), image.shape) - image).mean() for _ in range(20)])
	assert errors[6] < errors[1]
