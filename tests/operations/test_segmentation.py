"""Histogram, thresholds and label comparisons against NumPy."""

import numpy as np
import pytest
import torch

from hanai.operations import histogram_segmentation, neqr_threshold
from hanai.operations.segmentation import _histogram


@pytest.mark.parametrize("q", [1, 2, 3, 8])
def test_histogram_and_digitize(q):
	image = np.random.default_rng(53).random((3, 5))
	image[0, :3] = [0, 0.5, 1]
	levels = np.rint(image * (2 ** q - 1)).astype(int)
	hist = np.histogram(levels, bins=np.arange(2 ** q + 1))[0]
	np.testing.assert_array_equal(_histogram(levels, q, "default.qubit"), hist)
	decoded = levels / (2 ** q - 1)
	bins = [0, 0.1, 0.5, 0.6, 1]
	labels = histogram_segmentation(image, bins, q)
	np.testing.assert_array_equal(labels, np.digitize(decoded, bins))
	for t in bins:
		actual = neqr_threshold(image, t, q)
		assert actual.dtype == bool
		np.testing.assert_array_equal(actual, decoded >= t)


def test_exact_boundaries():
	x = torch.tensor([[0, 1 / 3, 2 / 3, 1]], requires_grad=True)
	np.testing.assert_array_equal(neqr_threshold(x, 1 / 3, 2), [[0, 1, 1, 1]])
	t = np.nextafter(1 / 3, 1)
	np.testing.assert_array_equal(histogram_segmentation(x, t, 2), [[0, 0, 1, 1]])


@pytest.mark.parametrize("image", [np.full((2, 3), 0.8), np.array([[0.0]]),
								   np.random.default_rng(32).random((5, 3)), np.array([[0, 0.5, 1]])])
def test_auto_minimises_within_class_variance(image):
	pixels = np.rint(image * 7)
	loss = []
	for t in range(1, 8):
		groups = pixels[pixels < t], pixels[pixels >= t]
		loss.append(sum(np.sum((g - g.mean()) ** 2) for g in groups if g.size))
	expected = pixels >= (np.argmin(loss) + 1) if np.ptp(pixels) else np.zeros_like(pixels)
	np.testing.assert_array_equal(histogram_segmentation(image, intensity_bits=3), expected)


@pytest.mark.parametrize("thresholds", [[], -0.1, 1.1, [0.7, 0.4], [0.5, 0.5], np.nan, [[0.2]]])
def test_invalid_thresholds(thresholds):
	with pytest.raises(ValueError):
		histogram_segmentation([[0]], thresholds)


@pytest.mark.parametrize("image", [[], [0, 1], [[-1]], [[2]], [[np.inf]], [[np.nan]], [[1j]]])
def test_invalid_pixels(image):
	with pytest.raises(ValueError):
		neqr_threshold(image, 0.5)


def test_scalar_and_bits():
	with pytest.raises(ValueError, match="scalar"):
		neqr_threshold([[0]], [0.5])
	for q in [0, 3.5, True, 17]:
		with pytest.raises(ValueError, match="intensity_bits"):
			histogram_segmentation([[0]], intensity_bits=q)
