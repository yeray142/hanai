"""Validation and address registers shared by the image analysis circuits."""

import numpy as np
import pennylane as qml


def _image(image, *, binary=False):
	if hasattr(image, "detach"):
		image = image.detach().cpu().numpy()
	pixels = np.asarray(image)
	if pixels.ndim != 2 or not pixels.size or pixels.dtype.kind not in "biuf":
		raise ValueError("Expected a non-empty real 2D image.")
	if not np.all((0 <= pixels) & (pixels <= 1)):
		raise ValueError("Pixels must be finite and in [0, 1].")
	if binary and not np.all((pixels == 0) | (pixels == 1)):
		raise ValueError("Expected a binary image with values 0 or 1.")
	return pixels.astype(float, copy=False)


def _check_bits(q):
	if type(q) is not int or not 1 <= q <= 16:
		raise ValueError("intensity_bits must be an integer between 1 and 16.")


def _position(size, start):
	"""Allow arbitrary image sizes by padding the final row-major addresses."""
	return list(range(start, start + max(1, (size - 1).bit_length())))


def _uniform(position):
	for wire in position:
		qml.Hadamard(wire)


def _read_flags(probabilities, shape):
	"""Discard padded addresses and read the most likely flag at each pixel."""
	return np.asarray(probabilities).reshape(2, -1)[:, :np.prod(shape)].argmax(axis=0).astype(bool).reshape(shape)
