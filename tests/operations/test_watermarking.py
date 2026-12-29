"""Bit-exact watermark release gate and independent spatial references."""

import numpy as np
import pennylane as qml
import pytest

from hanai.operations import (
	geometric_watermark_embed, geometric_watermark_extract, lsb_watermark_embed, lsb_watermark_extract,
)
from hanai.operations.watermarking import _swap_lsb
from hanai.resources import circuit_resources


@pytest.mark.parametrize("side", [4, 8])
@pytest.mark.parametrize("case", ["zeros", "ones", 0, 1, 13, 37, 82])
@pytest.mark.parametrize("method", ["lsb", "geometric"])
def test_done_when_exact_recovery(side, case, method):
	cover = np.random.default_rng(side).permutation(side ** 2).reshape(side, side) / (side ** 2 - 1)
	before = cover.copy()
	if method == "lsb":
		shape = cover.shape
		embed, extract = lsb_watermark_embed, lsb_watermark_extract
	else:
		shape = (side // 2, side // 2)
		embed, extract = geometric_watermark_embed, geometric_watermark_extract
	if isinstance(case, str):
		mark = np.full(shape, int(case == "ones"))
	else:
		mark = np.random.default_rng(case).integers(2, size=shape)
	expected = mark.copy()
	actual = extract(embed(cover, mark))
	assert actual.dtype == bool
	assert np.array_equal(actual, expected)
	assert np.array_equal(cover, before)
	assert np.array_equal(mark, expected)


@pytest.mark.parametrize("q", [1, 3, 8, 12, 16])
def test_lsb_high_planes_and_restore(q):
	rng = np.random.default_rng(42)
	cover = rng.random((2, 3))
	mark = rng.integers(2, size=cover.shape)
	scale = 2 ** q - 1
	levels = np.rint(cover * scale).astype(int)
	marked, old = lsb_watermark_embed(cover, mark, q, return_lsb=True)
	assert old.dtype == bool
	np.testing.assert_array_equal(old, levels % 2)
	np.testing.assert_array_equal(marked, (levels - levels % 2 + mark) / scale)
	np.testing.assert_array_equal(lsb_watermark_extract(marked, q), mark)
	np.testing.assert_array_equal(lsb_watermark_embed(marked, old, q), levels / scale)


def test_lsb_circuit_state_and_counts():
	cover = np.array([3, 2, 1, 0])
	mark = np.array([0, 0, 1, 1])
	args = (cover, mark, 2, [3, 4])

	@qml.qnode(qml.device("default.qubit", wires=5))
	def circuit():
		_swap_lsb(*args)
		return qml.state()

	# Two intensity bits, one displaced bit, then two address bits.
	expected = np.zeros((4, 2, 4))
	for k in range(4):
		expected[cover[k] // 2 * 2 + mark[k], cover[k] % 2, k] = 0.5
	np.testing.assert_allclose(circuit(), expected.ravel(), atol=1e-12)
	raw = circuit_resources(_swap_lsb, *args, decompose=False)
	assert raw.num_wires == 5 and raw.gate_counts["SWAP"] == 1
	assert circuit_resources(_swap_lsb, *args).two_qubit_gates > 0


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("shape", [(2, 2), (3, 3), (2, 3)])
def test_orient_each_block(axis, shape):
	h, w = shape
	cover = np.random.default_rng(12).random((2 * h, 3 * w)).astype(np.float32)
	mark = np.array([[0, 1, 0], [1, 1, 0]])
	expected = cover.copy()
	for i, j in np.ndindex(mark.shape):
		tile = expected[i*h:(i+1)*h, j*w:(j+1)*w]
		other = np.flip(tile, axis)
		low, high = sorted([tile.copy(), other.copy()], key=lambda a: tuple(a.flat))
		tile[:] = high if mark[i, j] else low
	watermarked = geometric_watermark_embed(cover, mark, shape, axis=axis)
	assert watermarked.dtype == cover.dtype
	np.testing.assert_array_equal(watermarked, expected)
	np.testing.assert_array_equal(geometric_watermark_extract(watermarked, shape, axis=axis), mark)
	np.testing.assert_array_equal(geometric_watermark_embed(watermarked, mark, shape, axis=axis), expected)


def test_first_unequal_pair_can_be_late():
	cover = [[0, 0], [1, 0]]
	marked = geometric_watermark_embed(cover, [[0]])
	np.testing.assert_array_equal(marked, [[0, 0], [0, 1]])
	np.testing.assert_array_equal(geometric_watermark_extract(marked), [[0]])


@pytest.mark.parametrize("bit", [0, 1])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("constant", [True, False])
def test_reject_ambiguous_block_even_for_zero_bit(bit, axis, constant):
	cover = np.arange(16).reshape(4, 4) / 15
	block = np.array([[0, 0], [1, 1]])
	cover[2:, :2] = 0 if constant else (block if axis else block.T)
	with pytest.raises(ValueError, match=r"Block \(1, 0\) is symmetric"):
		geometric_watermark_embed(cover, np.full((2, 2), bit), axis=axis)
	with pytest.raises(ValueError, match="symmetric"):
		geometric_watermark_extract(cover, axis=axis)


@pytest.mark.parametrize("shape", [(1,), 2, (0, 1), (2, True), (2, 3)])
def test_bad_tiling(shape):
	with pytest.raises(ValueError, match="block_shape"):
		geometric_watermark_extract(np.eye(4), shape)


def test_invalid_mark_and_axis():
	cover = [[0, 1], [1, 0]]
	with pytest.raises(ValueError, match="same shape"):
		lsb_watermark_embed(cover, [[0]])
	with pytest.raises(ValueError, match="one bit"):
		geometric_watermark_embed(cover, cover)
	with pytest.raises(ValueError, match="axis"):
		geometric_watermark_extract(cover, axis=2)
	with pytest.raises(ValueError, match="axis"):
		geometric_watermark_extract(cover, axis=1.0)
	with pytest.raises(ValueError, match="binary"):
		lsb_watermark_embed(cover, [[0, 0.5], [1, 0]])
	with pytest.raises(ValueError, match="binary"):
		geometric_watermark_embed(cover, [[0.5]])
	with pytest.raises(ValueError, match="intensity_bits"):
		lsb_watermark_extract(cover, 0)
