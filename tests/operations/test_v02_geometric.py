"""v0.2 geometric tools that need extra wires or post-selection, against NumPy references.

Full translation, scaling and the QUALPI (log-polar) rotation and zoom change the wires
an image lives on, so they are checked on the decoded image (``encoder.measure`` and
``encoder.decode``) rather than state by state.
"""

import numpy as np
import pennylane as qml
import pytest

from hanai.encoders import (
	AmplitudeEncoder, FRQIEncoder, GQIREncoder, NEQREncoder, QUALPIEncoder,
	log_polar_grid, log_polar_sample, log_polar_to_cartesian,
)
from hanai.operations import (
	frqi_position_registers, neqr_position_registers,
	qualpi_rotate, qualpi_scale, scale_down, scale_up, translate_full,
)

SQUARE = np.arange(16, dtype=np.float64).reshape(4, 4) / 15.0
SQUARE_NEQR = np.arange(16, dtype=np.float64).reshape(4, 4) * 17 / 255.0


def _shift_fill(image, rows, cols):
	"""NumPy reference: shift with zero fill (non-cyclic)."""
	out = np.zeros_like(image)
	h, w = image.shape
	for y in range(h):
		for x in range(w):
			ty, tx = y + rows, x + cols
			if 0 <= ty < h and 0 <= tx < w:
				out[ty, tx] = image[y, x]
	return out


def _run(encoder, image, op, measured, extra=0):
	wires = list(range(encoder.num_wires(image.shape)))
	work = list(range(len(wires), len(wires) + extra))

	@qml.qnode(qml.device("default.qubit", wires=wires + work))
	def circuit():
		encoder(image, wires)
		op(wires, work)
		return encoder.measure(measured(wires))

	return circuit()


# ------------------------------------------------------------------ full translation

SHIFTS = [(0, 1), (1, 0), (-1, 2), (2, -3), (3, 3), (-4, 0), (5, 1), (0, 0)]


@pytest.mark.parametrize("rows,cols", SHIFTS)
def test_translate_full_frqi(rows, cols):
	encoder = FRQIEncoder()
	op = lambda w, work: translate_full(*frqi_position_registers(w), w[:1], work, rows=rows, cols=cols)
	result = _run(encoder, SQUARE, op, lambda w: w, extra=3)
	assert np.allclose(encoder.decode(result, (4, 4)), _shift_fill(SQUARE, rows, cols), atol=1e-8)


@pytest.mark.parametrize("rows,cols", SHIFTS[:5])
def test_translate_full_neqr(rows, cols):
	encoder = NEQREncoder(intensity_bits=8)
	op = lambda w, work: translate_full(*neqr_position_registers(w), w[:8], work, rows=rows, cols=cols)
	result = _run(encoder, SQUARE_NEQR, op, lambda w: w, extra=10)
	assert np.allclose(encoder.decode(result, (4, 4)), _shift_fill(SQUARE_NEQR, rows, cols), atol=1e-8)


def test_translate_full_non_square_gqir():
	image = np.arange(8, dtype=np.float64).reshape(2, 4) / 7.0
	encoder = GQIREncoder(intensity_bits=3)

	def op(w, work):
		intensity, (r, c) = encoder.registers(w, image.shape)
		translate_full(r, c, intensity, work, rows=1, cols=-1)

	result = _run(encoder, image, op, lambda w: w, extra=5)
	assert np.allclose(encoder.decode(result, image.shape), _shift_fill(image, 1, -1), atol=1e-8)


def test_translate_full_uses_few_gates():
	"""A shift of 5 on an 8-pixel axis marks the wrapped band with 2 comparisons."""
	tape = qml.tape.make_qscript(translate_full)([0, 1, 2], [3, 4, 5], [6], [7, 8, 9], rows=5)
	names = [op.name for op in tape.operations]
	assert names.count("MultiControlledX") == 2
	assert names.count("Adder") == 1


@pytest.mark.parametrize(
	"kwargs,match",
	[
		(dict(pixel_wires=[], work_wires=[7, 8]), "pixel_wires"),
		(dict(pixel_wires=[6], work_wires=[7, 8]), "3 work wires"),
		(dict(pixel_wires=[6], work_wires=[6, 7, 8]), "fresh"),
	],
)
def test_translate_full_validation(kwargs, match):
	with pytest.raises(ValueError, match=match):
		qml.tape.make_qscript(translate_full)([0, 1], [2, 3], rows=1, **kwargs)


def test_translate_full_zero_shift_adds_no_gates():
	tape = qml.tape.make_qscript(translate_full)([0, 1], [2, 3], [4], [5, 6, 7])
	assert len(tape.operations) == 0


# ------------------------------------------------------------------ scaling


def _upscaled_order(encoder_kind, wires, new_rows, new_cols, n=2):
	"""Wires of the enlarged image: old register then its new low-order wires, per axis."""
	if encoder_kind == "frqi":
		pixel, rest = wires[:1], wires[1:]
	elif encoder_kind == "neqr":
		pixel, rest = wires[:8], wires[8:]
	else:
		pixel, rest = [], wires
	return [*pixel, *rest[:n], *new_rows, *rest[n:], *new_cols]


@pytest.mark.parametrize("kind,encoder,image", [
	("frqi", FRQIEncoder(), SQUARE),
	("neqr", NEQREncoder(8), SQUARE_NEQR),
	("amplitude", AmplitudeEncoder(), SQUARE),
])
@pytest.mark.parametrize("a,b", [(1, 1), (1, 0), (0, 2)])
def test_scale_up(kind, encoder, image, a, b):
	base = encoder.num_wires(image.shape)
	new_rows = list(range(base, base + a))
	new_cols = list(range(base + a, base + a + b))
	op = lambda w, work: scale_up(new_rows, new_cols)
	measured = lambda w: _upscaled_order(kind, w, new_rows, new_cols)
	result = _run(encoder, image, op, measured, extra=a + b)
	shape = (4 * 2 ** a, 4 * 2 ** b)
	expected = np.kron(image, np.ones((2 ** a, 2 ** b)))
	if kind == "amplitude":
		decoded = encoder.decode(result, shape, norm=np.linalg.norm(expected))
	else:
		decoded = encoder.decode(result, shape)
	assert np.allclose(decoded, expected, atol=1e-8)


def test_scale_up_needs_wires():
	with pytest.raises(ValueError, match="at least one"):
		qml.tape.make_qscript(scale_up)()


@pytest.mark.parametrize("kind,encoder,image", [
	("frqi", FRQIEncoder(), SQUARE),
	("neqr", NEQREncoder(8), SQUARE_NEQR),
	("amplitude", AmplitudeEncoder(), SQUARE),
])
@pytest.mark.parametrize("rows,cols,offset", [(2, 2, (0, 0)), (2, 2, (1, 0)), (4, 1, (3, 0)), (1, 2, (0, 1))])
def test_scale_down(kind, encoder, image, rows, cols, offset):
	kept = {}

	def op(w, work):
		if kind == "frqi":
			r, c = frqi_position_registers(w)
		elif kind == "neqr":
			r, c = neqr_position_registers(w)
		else:
			r, c = w[:2], w[2:]
		kept["wires"] = scale_down(r, c, rows=rows, cols=cols, offset=offset)

	def measured(w):
		pixel = w[:1] if kind == "frqi" else w[:8] if kind == "neqr" else []
		return [*pixel, *kept["wires"][0], *kept["wires"][1]]

	result = _run(encoder, image, op, measured)
	expected = image[offset[0]::rows, offset[1]::cols]
	if kind == "amplitude":
		decoded = encoder.decode(result, expected.shape, norm=np.linalg.norm(expected))
	else:
		decoded = encoder.decode(result, expected.shape)
	assert np.allclose(decoded, expected, atol=1e-8)


@pytest.mark.parametrize("kwargs,match", [
	(dict(rows=3), "powers of two"),
	(dict(rows=8), "Cannot scale"),
	(dict(offset=(2, 0)), "outside"),
])
def test_scale_down_validation(kwargs, match):
	with pytest.raises(ValueError, match=match):
		qml.tape.make_qscript(scale_down)([0, 1], [2, 3], **kwargs)


# ------------------------------------------------------------------ QUALPI

LOG_POLAR = np.arange(32, dtype=np.float64).reshape(4, 8) * 8 / 255.0


def _qualpi(op, extra=0, image=LOG_POLAR):
	encoder = QUALPIEncoder()

	def apply(w, work):
		intensity, rho, theta = encoder.registers(w, image.shape)
		op(intensity, rho, theta, work)

	return encoder.decode(_run(encoder, image, apply, lambda w: w, extra=extra), image.shape)


@pytest.mark.parametrize("steps", [1, 3, -2, 8, 11])
def test_qualpi_rotate(steps):
	decoded = _qualpi(lambda i, r, t, work: qualpi_rotate(t, steps))
	assert np.allclose(decoded, np.roll(LOG_POLAR, steps, axis=1), atol=1e-8)


@pytest.mark.parametrize("steps", [1, -1, 3, -4])
def test_qualpi_scale(steps):
	decoded = _qualpi(lambda i, r, t, work: qualpi_scale(r, steps, i, work), extra=9)
	expected = _shift_fill(LOG_POLAR, steps, 0)
	assert np.allclose(decoded, expected, atol=1e-8)


def test_qualpi_round_trip_and_registers():
	encoder = QUALPIEncoder(intensity_bits=3)
	intensity, rho, theta = encoder.registers(range(7), (4, 4))
	assert (intensity, rho, theta) == ([0, 1, 2], [3, 4], [5, 6])
	assert encoder.num_wires((4, 8)) == 8


@pytest.mark.parametrize("shape", [(3, 4), (4, 4, 4), (4, 6)])
def test_qualpi_needs_power_of_two_grid(shape):
	with pytest.raises(ValueError, match="2\\^m radii"):
		QUALPIEncoder().num_wires(shape)


def test_log_polar_rotation_matches_cartesian_rotation():
	"""On an odd-sized image a quarter turn is exactly a quarter of the angle register."""
	rng = np.random.default_rng(0)
	image = rng.uniform(size=(15, 15))
	sample = log_polar_sample(image, radii=4, angles=8, max_radius=7)
	rotated = log_polar_sample(np.rot90(image), radii=4, angles=8, max_radius=7)
	assert np.allclose(rotated, np.roll(sample, 2, axis=1))
	assert np.allclose(log_polar_sample(np.rot90(image, 2), 4, 8, max_radius=7), np.roll(sample, 4, axis=1))


def test_log_polar_grid_is_geometric():
	r, theta = log_polar_grid((16, 16), radii=4, angles=8, min_radius=1, max_radius=8)
	assert np.allclose(r, [1, 2, 4, 8])
	assert np.allclose(theta, np.arange(8) * np.pi / 4)


def test_log_polar_round_trip_on_rings():
	"""An image that only depends on the angle survives sampling and mapping back."""
	y, x = np.mgrid[0:16, 0:16]
	angle = np.mod(np.arctan2(7.5 - y, x - 7.5), 2 * np.pi)
	image = np.floor(angle / (np.pi / 2)) / 3  # four quadrants
	sample = log_polar_sample(image, radii=8, angles=4 * 8, max_radius=8)
	back = log_polar_to_cartesian(sample, image.shape, max_radius=8)
	r = np.hypot(y - 7.5, x - 7.5)
	ring = (r > 2) & (r < 7.5)
	# Away from the centre and the quadrant boundaries the quadrant comes back.
	boundary = np.min(np.abs(np.mod(angle, np.pi / 2) - np.array([[[0]], [[np.pi / 2]]])), axis=0) < 0.25
	assert np.allclose(back[ring & ~boundary], image[ring & ~boundary])
	assert back[0, 0] == 0.0  # corner lies past max_radius


def test_log_polar_validation():
	with pytest.raises(ValueError, match="2-D"):
		log_polar_sample(np.zeros((2, 4, 4)), 2, 4)
	with pytest.raises(ValueError, match="larger"):
		log_polar_grid((8, 8), 4, 4, min_radius=4, max_radius=2)
	with pytest.raises(ValueError, match="positive"):
		log_polar_grid((8, 8), 0, 4)


def test_edge_cases():
	with pytest.raises(ValueError, match="angle register"):
		qml.tape.make_qscript(qualpi_rotate)([], 1)
	assert len(qml.tape.make_qscript(qualpi_rotate)([0, 1], 4).operations) == 0
	with pytest.raises(ValueError, match="non-empty"):
		qml.tape.make_qscript(translate_full)([], [0], [1], [2, 3, 4], rows=1)
	with pytest.raises(ValueError, match="2-D"):
		log_polar_to_cartesian(np.zeros(4), (4, 4))
	with pytest.raises(ValueError, match="positive"):
		log_polar_grid((8, 8), 2, 4, min_radius=0)
	r, _ = log_polar_grid((8, 8), 1, 4)
	assert np.allclose(r, [1.0])
	ring = log_polar_to_cartesian(np.ones((1, 4)), (5, 5))
	assert ring[2, 2] == 1.0 and ring[0, 0] == 0.0


def test_qualpi_embedding_matches_encoder():
	from hanai.encoders import qualpi_embedding

	a = qml.tape.make_qscript(qualpi_embedding)(LOG_POLAR[:2, :4], range(11))
	b = qml.tape.make_qscript(QUALPIEncoder())(LOG_POLAR[:2, :4], range(11))
	assert [op.name for op in a.operations] == [op.name for op in b.operations]
