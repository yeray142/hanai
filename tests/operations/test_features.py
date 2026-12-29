"""Independent strict-extremum tests on quantised neighbourhoods."""

import numpy as np
import pytest

from hanai.operations import neqr_feature_points
from hanai.operations.features import _gradient


def test_signed_subtraction_exhaustive():
	left, right = np.indices((8, 8))
	np.testing.assert_array_equal(_gradient(left, right, 3, "default.qubit"), left - right)


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("wrap", [True, False])
@pytest.mark.parametrize("threshold", [0, 1 / 3, 1])
def test_local_extrema(connectivity, wrap, threshold):
	pixels = np.random.default_rng(42).random((4, 5))
	values = np.rint(pixels * 3)
	padded = np.pad(values, 1, mode="wrap")
	expected = np.zeros_like(values, dtype=bool)
	for y, x in np.ndindex(values.shape):
		if not wrap and (y in (0, 3) or x in (0, 4)):
			continue
		window = padded[y:y + 3, x:x + 3].ravel()
		near = window[[1, 3, 5, 7]] if connectivity == 4 else np.delete(window, 4)
		gap = max(values[y, x] - near.max(), near.min() - values[y, x])
		expected[y, x] = gap > 0 and gap / 3 >= threshold
	actual = neqr_feature_points(pixels, threshold, 2, connectivity=connectivity, wrap=wrap)
	np.testing.assert_array_equal(actual, expected)


def test_ties_and_cyclic_borders():
	image = np.zeros((4, 4))
	assert not neqr_feature_points(image).any()
	image[0, 0] = 1
	np.testing.assert_array_equal(neqr_feature_points(image, 1), image)
	assert not neqr_feature_points(image, wrap=False).any()


@pytest.mark.parametrize("options", [dict(threshold=np.nan), dict(threshold=1.1), dict(intensity_bits=9),
									 dict(connectivity=6), dict(intensity_bits=0)])
def test_bad_options(options):
	with pytest.raises(ValueError):
		neqr_feature_points([[0]], **options)
