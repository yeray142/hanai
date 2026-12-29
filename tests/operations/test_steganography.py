"""Compare the steganography circuit with direct row-major bit insertion."""

import numpy as np
import pytest

from hanai.operations import lsb_stego_embed, lsb_stego_extract


@pytest.mark.parametrize("length,offset", [(0, 15), (np.int64(1), np.int64(14)), (15, 0), (7, 3), (9, 6)])
@pytest.mark.parametrize("q", [1, 3, 8])
def test_bit_interval(q, length, offset):
	rng = np.random.default_rng(length)
	cover = rng.random((5, 3)).T
	original = cover.copy()
	payload = rng.integers(2, size=length)
	scale = 2 ** q - 1
	reference = np.rint(cover * scale).astype(int).flatten()
	region = reference[offset:offset + length]
	region[:] = region // 2 * 2 + payload
	stego = lsb_stego_embed(cover, payload, q, offset=offset)
	np.testing.assert_array_equal(stego, reference.reshape(cover.shape) / scale)
	actual = lsb_stego_extract(stego, length, q, offset=offset)
	assert actual.dtype == bool
	np.testing.assert_array_equal(actual, payload)
	np.testing.assert_array_equal(cover, original)


def test_bytes_across_blocks():
	data = bytes([0, 255, 128, 1, 42, 127, 3, 0])
	payload = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
	stego = lsb_stego_embed(np.eye(8), payload)
	assert np.packbits(lsb_stego_extract(stego, len(payload))).tobytes() == data


@pytest.mark.parametrize("payload", [[[1, 0]], [1.1], [np.nan], [1j], [2], -1, "10"])
def test_reject_invalid_payload(payload):
	with pytest.raises(ValueError, match="binary"):
		lsb_stego_embed(np.eye(2), payload)


@pytest.mark.parametrize("length,offset", [(5, 0), (2, 3), (0, 5)])
def test_capacity(length, offset):
	with pytest.raises(ValueError, match="capacity"):
		lsb_stego_embed(np.eye(2), np.zeros(length), offset=offset)
	with pytest.raises(ValueError, match="capacity"):
		lsb_stego_extract(np.eye(2), length, offset=offset)


@pytest.mark.parametrize("length,offset", [(1, -1), (-1, 0), (True, 0), (0, 0.5)])
def test_bad_indices(length, offset):
	with pytest.raises(ValueError, match="non-negative"):
		lsb_stego_extract(np.eye(2), length, offset=offset)
