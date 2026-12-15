"""Beta v0.2 colour, transform, filtering and edge-detection operations against NumPy references.

Part of the v0.2 release gate (see :mod:`tests.operations.test_v02_operations`): every
operation is compared with a NumPy implementation of the same image operation on small
images. Unitary transforms compare the full state; post-selected operations (filters and
convolutions) compare the probabilities of the position register with the normalised
square of the reference image.
"""

import numpy as np
import pennylane as qml
import pytest

from hanai.encoders import FRQIEncoder, MCQIEncoder, NCQIEncoder
from hanai.operations import (
	colour_transform,
	convolve,
	d4_wavelet,
	haar_wavelet,
	hadamard_transform,
	high_pass,
	image_qft,
	laplacian_edge_detection,
	low_pass,
	qsobel,
	swap_channels,
)

RNG = np.random.default_rng(7)
IMAGE_4x4 = RNG.random((4, 4))
IMAGE_8x8 = RNG.random((8, 8))
IMAGE_4x8 = RNG.random((4, 8))


def _amplitude_state(image, op, extra_wires=0):
	"""Final state of an amplitude-encoded image after ``op(row_wires, col_wires)``."""
	m, n = (int(np.log2(s)) for s in image.shape)
	wires = list(range(m + n + extra_wires))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		qml.AmplitudeEmbedding(image.ravel(), wires=wires[: m + n], normalize=True)
		op(wires[:m], wires[m: m + n])
		return qml.state()

	return np.asarray(circuit())


def _amplitude_probs(image, op, work, measured_extra=()):
	m, n = (int(np.log2(s)) for s in image.shape)
	wires = list(range(m + n + work))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		qml.AmplitudeEmbedding(image.ravel(), wires=wires[: m + n], normalize=True)
		op(wires[:m], wires[m: m + n], wires[m + n:])
		return qml.probs(wires=[*[wires[m + n + i] for i in measured_extra], *wires[: m + n]])

	return np.asarray(circuit())


def _unit(a):
	return a / np.linalg.norm(a)


def _squared(a):
	a = np.abs(a) ** 2
	return (a / a.sum()).ravel()


# ---------------------------------------------------------------- NumPy references


def _haar_matrix(n):
	w = np.zeros((n, n))
	for k in range(n // 2):
		w[k, 2 * k] = w[k, 2 * k + 1] = 1 / np.sqrt(2)
		w[n // 2 + k, 2 * k], w[n // 2 + k, 2 * k + 1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
	return w


def _d4_matrix(n):
	s3 = np.sqrt(3)
	c = np.array([1 + s3, 3 + s3, 3 - s3, 1 - s3]) / (4 * np.sqrt(2))
	w = np.zeros((n, n))
	for k in range(n // 2):
		for j in range(4):
			w[k, (2 * k + j) % n] += c[j]
			w[n // 2 + k, (2 * k + j) % n] += (-1) ** j * c[3 - j]
	return w


def _wavelet_reference(image, matrix, levels):
	out = image.astype(float).copy()
	h, w = out.shape
	for _ in range(levels):
		out[:h, :w] = matrix(h) @ out[:h, :w] @ matrix(w).T
		h, w = h // 2, w // 2
	return out


def _hadamard(n):
	h = np.array([[1.0]])
	while h.shape[0] < n:
		h = np.block([[h, h], [h, -h]])
	return h / np.sqrt(n)


def _correlate_wrap(image, kernel):
	kernel = np.asarray(kernel, dtype=float)
	cy, cx = kernel.shape[0] // 2, kernel.shape[1] // 2
	out = np.zeros_like(image, dtype=float)
	for i in range(kernel.shape[0]):
		for j in range(kernel.shape[1]):
			out += kernel[i, j] * np.roll(image, (cy - i, cx - j), axis=(0, 1))
	return out


def _band_mask(shape, cy, cx):
	fy = np.abs(np.fft.fftfreq(shape[0], 1 / shape[0])) <= cy
	fx = np.abs(np.fft.fftfreq(shape[1], 1 / shape[1])) <= cx
	return np.outer(fy, fx)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])


def test_d4_reference_is_orthogonal_and_matches_filter_taps():
	w = _d4_matrix(8)
	assert np.allclose(w @ w.T, np.eye(8))
	assert np.isclose(w[0].sum(), np.sqrt(2))  # smooth filter: DC gain sqrt(2)
	assert np.isclose(w[4].sum(), 0.0)  # detail filter: no DC


# ---------------------------------------------------------------- colour


def _frqi(image, op):
	encoder = FRQIEncoder()
	wires = list(range(encoder.num_wires(image.shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(image, wires)
		op(wires)
		return encoder.measure(wires)

	return encoder.decode(circuit(), image.shape)


@pytest.mark.parametrize("shift", [0.25, -0.2, 0.0])
def test_colour_transform_frqi(shift):
	image = 0.25 + 0.5 * IMAGE_4x4  # stays inside [0, 1] after the shift
	assert np.allclose(_frqi(image, lambda w: colour_transform(w[0], shift)), image + shift, atol=1e-8)


def test_colour_transform_folds_back_past_one():
	image = np.full((2, 2), 0.9)
	assert np.allclose(_frqi(image, lambda w: colour_transform(w[0], 0.2)), 0.9, atol=1e-8)


def test_colour_transform_mcqi_per_channel():
	image = 0.3 + 0.4 * RNG.random((3, 2, 2))
	shifts = [0.2, 0.0, -0.3]
	encoder = MCQIEncoder()
	wires = list(range(encoder.num_wires(image.shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(image, wires)
		colour_transform(wires[0], shifts, channel_wires=wires[1:3])
		return encoder.measure(wires)

	expected = image + np.array(shifts)[:, None, None]
	assert np.allclose(encoder.decode(circuit(), image.shape), expected, atol=1e-8)


def test_colour_transform_is_differentiable():
	dev = qml.device("default.qubit", wires=1)

	@qml.qnode(dev)
	def circuit(s):
		qml.RY(np.pi * 0.2, wires=0)
		colour_transform(0, s)
		return qml.expval(qml.PauliZ(0))

	s = qml.numpy.array(0.1, requires_grad=True)
	assert np.isclose(qml.grad(circuit)(s), -np.pi * np.sin(np.pi * 0.3))


def test_colour_transform_errors():
	with pytest.raises(ValueError, match="channel register"):
		qml.tape.make_qscript(colour_transform)(0, [0.1, 0.2])
	with pytest.raises(ValueError, match="indexes only"):
		qml.tape.make_qscript(colour_transform)(0, [0.1, 0.2, 0.3], channel_wires=[1])


@pytest.mark.parametrize("perm", [[2, 1, 0], [1, 2, 0], [0, 1, 2], [3, 0, 1, 2]])
def test_swap_channels_mcqi(perm):
	image = RNG.random((len(perm), 2, 2))
	encoder = MCQIEncoder()
	wires = list(range(encoder.num_wires(image.shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(image, wires)
		swap_channels(wires[1:3], perm)
		return encoder.measure(wires)

	assert np.allclose(encoder.decode(circuit(), image.shape), image[perm], atol=1e-8)


@pytest.mark.parametrize("perm", [[2, 1, 0], [1, 2, 0], [2, 0, 1]])
def test_swap_channels_ncqi(perm):
	q = 2
	image = RNG.integers(0, 4, size=(3, 2, 2)) / 3
	encoder = NCQIEncoder(q)
	wires = list(range(encoder.num_wires(image.shape)))
	registers = [wires[i * q:(i + 1) * q] for i in range(3)]

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(image, wires)
		swap_channels(registers, perm)
		return encoder.measure(wires)

	assert np.allclose(encoder.decode(circuit(), image.shape), image[perm], atol=1e-8)


def test_swap_channels_errors():
	with pytest.raises(ValueError, match="not a permutation"):
		qml.tape.make_qscript(swap_channels)([0, 1], [0, 0, 1])
	with pytest.raises(ValueError, match="holds 2 channels"):
		qml.tape.make_qscript(swap_channels)([0], [2, 1, 0])
	with pytest.raises(ValueError, match="same number"):
		qml.tape.make_qscript(swap_channels)([[0, 1], [2]], [1, 0])
	assert not qml.tape.make_qscript(swap_channels)([0, 1], [0, 1, 2]).operations


# ---------------------------------------------------------------- transforms


@pytest.mark.parametrize("image", [IMAGE_4x4, IMAGE_4x8], ids=["4x4", "4x8"])
def test_image_qft_matches_fft2(image):
	state = _amplitude_state(image, image_qft).reshape(image.shape)
	assert np.allclose(state, np.fft.fft2(_unit(image), norm="ortho"), atol=1e-8)


def test_image_qft_inverse_round_trip():
	state = _amplitude_state(IMAGE_4x4, lambda r, c: (image_qft(r, c, inverse=True)))
	assert np.allclose(state.reshape(4, 4), np.fft.ifft2(_unit(IMAGE_4x4), norm="ortho"), atol=1e-8)
	back = _amplitude_state(IMAGE_4x4, lambda r, c: (image_qft(r, c), image_qft(r, c, inverse=True)))
	assert np.allclose(back, _unit(IMAGE_4x4).ravel(), atol=1e-8)


def test_image_qft_rows_only():
	state = _amplitude_state(IMAGE_4x4, lambda r, c: image_qft(r, ())).reshape(4, 4)
	assert np.allclose(state, np.fft.fft(_unit(IMAGE_4x4), axis=0, norm="ortho"), atol=1e-8)


@pytest.mark.parametrize("image", [IMAGE_4x4, IMAGE_4x8], ids=["4x4", "4x8"])
def test_hadamard_transform(image):
	h, w = image.shape
	state = _amplitude_state(image, hadamard_transform).reshape(image.shape)
	assert np.allclose(state, _hadamard(h) @ _unit(image) @ _hadamard(w).T, atol=1e-8)


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_haar_wavelet(levels):
	state = _amplitude_state(IMAGE_8x8, lambda r, c: haar_wavelet(r, c, levels)).reshape(8, 8)
	expected = _wavelet_reference(_unit(IMAGE_8x8), _haar_matrix, levels)
	assert np.allclose(state, expected, atol=1e-8)


@pytest.mark.parametrize("levels", [1, 2])
def test_d4_wavelet(levels):
	state = _amplitude_state(IMAGE_8x8, lambda r, c: d4_wavelet(r, c, levels)).reshape(8, 8)
	expected = _wavelet_reference(_unit(IMAGE_8x8), _d4_matrix, levels)
	assert np.allclose(state, expected, atol=1e-8)


def test_wavelets_1d_and_non_square():
	state = _amplitude_state(IMAGE_4x8, lambda r, c: d4_wavelet((), c)).reshape(4, 8)
	assert np.allclose(state, _unit(IMAGE_4x8) @ _d4_matrix(8).T, atol=1e-8)
	state = _amplitude_state(IMAGE_4x8, lambda r, c: haar_wavelet(r, c)).reshape(4, 8)
	assert np.allclose(state, _haar_matrix(4) @ _unit(IMAGE_4x8) @ _haar_matrix(8).T, atol=1e-8)


def test_wavelet_errors():
	with pytest.raises(ValueError, match="at most 1 d4_wavelet"):
		qml.tape.make_qscript(d4_wavelet)([0, 1], [2, 3], levels=2)
	with pytest.raises(ValueError, match="levels >= 1"):
		qml.tape.make_qscript(haar_wavelet)([0], [1], levels=0)
	with pytest.raises(ValueError, match="non-empty"):
		qml.tape.make_qscript(image_qft)([], [])


# ---------------------------------------------------------------- filtering


@pytest.mark.parametrize("image", [IMAGE_4x4, IMAGE_8x8], ids=["4x4", "8x8"])
@pytest.mark.parametrize("cutoff", [0, 1, (1, 2)])
def test_low_pass(image, cutoff):
	cy, cx = (cutoff, cutoff) if np.ndim(cutoff) == 0 else cutoff
	probs = _amplitude_probs(image, lambda r, c, w: low_pass(r, c, cutoff, w), 3)
	ref = np.fft.ifft2(np.fft.fft2(image) * _band_mask(image.shape, cy, cx))
	assert np.allclose(probs, _squared(ref), atol=1e-8)


@pytest.mark.parametrize("cutoff", [0, 1, (0, 2)])
def test_high_pass(cutoff):
	image = IMAGE_8x8
	cy, cx = (cutoff, cutoff) if np.ndim(cutoff) == 0 else cutoff
	probs = _amplitude_probs(image, lambda r, c, w: high_pass(r, c, cutoff, w), 3)
	ref = np.fft.ifft2(np.fft.fft2(image) * (1 - _band_mask(image.shape, cy, cx)))
	assert np.allclose(probs, _squared(ref), atol=1e-8)


def test_filter_errors():
	with pytest.raises(ValueError, match="3 work wires"):
		qml.tape.make_qscript(low_pass)([0], [1], 0, [2, 3])
	with pytest.raises(ValueError, match=">= 0"):
		qml.tape.make_qscript(high_pass)([0], [1], -1, [2, 3, 4])
	with pytest.raises(ValueError, match="non-empty"):
		qml.tape.make_qscript(low_pass)([], [1], 0, [2, 3, 4])


# ---------------------------------------------------------------- convolution and edges


@pytest.mark.parametrize(
	"kernel",
	[
		np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]),
		np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]),
		np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]]),  # one term: a pure shift, no work wires
		np.array([[0, -1, 0], [0, 3, 0], [0, 0, 0]]),
	],
	ids=["cross", "gauss", "shift", "signed"],
)
def test_convolve(kernel):
	terms = int(np.count_nonzero(kernel))
	work = int(np.ceil(np.log2(terms))) if terms > 1 else 0
	probs = _amplitude_probs(IMAGE_4x4, lambda r, c, w: convolve(r, c, kernel, w), work)
	assert np.allclose(probs, _squared(_correlate_wrap(IMAGE_4x4, kernel)), atol=1e-8)


def test_convolve_reference_matches_definition():
	k = np.arange(9).reshape(3, 3)
	ref = _correlate_wrap(IMAGE_4x4, k)
	y, x = 1, 3
	direct = sum(k[i, j] * IMAGE_4x4[(y + i - 1) % 4, (x + j - 1) % 4] for i in range(3) for j in range(3))
	assert np.isclose(ref[y, x], direct)


@pytest.mark.parametrize("image", [IMAGE_4x4, IMAGE_4x8], ids=["4x4", "4x8"])
def test_qsobel(image):
	probs = _amplitude_probs(image, qsobel, 4, measured_extra=(0,)).reshape(2, *image.shape)
	gx, gy = _correlate_wrap(image, SOBEL_X), _correlate_wrap(image, SOBEL_X.T)
	total = np.sum(gx ** 2 + gy ** 2)
	assert np.allclose(probs[0], gx ** 2 / total, atol=1e-8)
	assert np.allclose(probs[1], gy ** 2 / total, atol=1e-8)


def test_qsobel_finds_a_vertical_edge():
	image = np.zeros((8, 8))
	image[:, 3:5] = 1.0  # a vertical bar: edges on both of its sides
	probs = _amplitude_probs(image, qsobel, 4, measured_extra=(0,)).reshape(2, 8, 8)
	magnitude = probs.sum(axis=0)
	assert np.allclose(probs[1], 0.0)  # no horizontal edges
	assert np.allclose(magnitude[:, [0, 1, 6, 7]], 0.0)  # flat background
	assert np.allclose(magnitude[:, 2:6], 1 / 32)  # four edge columns share the energy


@pytest.mark.parametrize("diagonals", [False, True])
def test_laplacian_edge_detection(diagonals):
	kernel = np.ones((3, 3)) if diagonals else np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
	if diagonals:
		kernel[1, 1] = -8
	work = 4 if diagonals else 3
	probs = _amplitude_probs(
		IMAGE_8x8, lambda r, c, w: laplacian_edge_detection(r, c, w, diagonals=diagonals), work
	)
	assert np.allclose(probs, _squared(_correlate_wrap(IMAGE_8x8, kernel)), atol=1e-8)


def test_convolution_errors():
	with pytest.raises(ValueError, match="odd sides"):
		qml.tape.make_qscript(convolve)([0], [1], np.ones((2, 2)), [2, 3])
	with pytest.raises(ValueError, match="no non-zero"):
		qml.tape.make_qscript(convolve)([0], [1], np.zeros((3, 3)), [])
	with pytest.raises(ValueError, match="exactly 2 work wires"):
		qml.tape.make_qscript(convolve)([0], [1], np.ones((1, 3)), [2])
	with pytest.raises(ValueError, match="exactly 4 work wires"):
		qml.tape.make_qscript(qsobel)([0], [1], [2, 3, 4])
	with pytest.raises(ValueError, match="non-empty"):
		qml.tape.make_qscript(laplacian_edge_detection)([0], [], [2, 3, 4])
