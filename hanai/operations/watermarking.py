"""Blind watermarking demonstrations for small grey images.

The LSB adaptation of S. Heidari and M. Naseri, "A Novel LSB Based Quantum
Watermarking", Int. J. Theor. Phys. 55(10), 4205–4218 (2016),
DOI 10.1007/s10773-016-3046-3, swaps one bit per NEQR address.

The geometric adaptation of A. M. Iliyasu, P. Q. Le, F. Dong and K. Hirota,
"Watermarking and authentication of quantum images based on restricted
geometric transformations", Inf. Sci. 186(1), 126–149 (2012),
DOI 10.1016/j.ins.2011.09.028, encodes bits as block orientations.
Hanai chooses the orientations classically and implements the selected
reflections on quantum position registers. Neither method authenticates
ownership or guarantees recovery after lossy edits.
"""

import numpy as np
import pennylane as qml

from ._analysis import _check_bits, _image, _position, _read_flags, _uniform
from .encryption import _pixels, scramble as _scramble_image
from .neqr_edge_detection import _levels, _load


def _swap_lsb(levels, bits, q, position):
	"""Exchange the NEQR low bit with a one-bit payload at every address."""
	_uniform(position)
	_load(levels, position, range(q))
	_load(bits, position, [q])
	qml.SWAP(wires=[q - 1, q])


def _exchange_plane(levels, bits, q, device):
	"""Read both swapped bits while retaining the unchanged high bits."""
	replacement = np.empty(levels.size, dtype=bool)
	displaced = np.empty_like(replacement)
	# At most 18 wires per pass, including the payload qubit.
	block = min(16, 2 ** (17 - q))
	flat_levels, flat_bits = levels.ravel(), bits.ravel()
	for start in range(0, levels.size, block):
		section = slice(start, start + block)
		values = flat_levels[section]
		payload = flat_bits[section]
		position = _position(values.size, q + 1)

		@qml.qnode(qml.device(device, wires=position[-1] + 1))
		def circuit():
			_swap_lsb(values, payload, q, position)
			return qml.probs(wires=[q - 1, *position]), qml.probs(wires=[q, *position])

		new, old = circuit()
		replacement[section] = _read_flags(new, values.shape)
		displaced[section] = _read_flags(old, values.shape)
	return replacement.reshape(levels.shape), displaced.reshape(levels.shape)


def lsb_watermark_embed(cover, mark, intensity_bits=8, *, return_lsb=False, device="default.qubit"):
	"""Swap a binary mark into the least significant bit of each NEQR pixel.

	The circuit loads the rounded cover and mark at a shared address, then
	exchanges their low bits with SWAP. Readout combines the measured bits
	with the unchanged upper planes. Use lossless storage at the same precision.

	Args:
		cover: Non-empty 2D grey image in [0, 1].
		mark: Binary 2D array of the same shape as the cover.
		intensity_bits: NEQR precision in bits, from 1 to 16.
		return_lsb: Also return the displaced bits. Embedding them again
			restores the quantised cover.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Normalised float image, or (image, original Boolean plane) if requested.

	Example:
		>>> from hanai.operations import lsb_watermark_embed
		>>> marked, old = lsb_watermark_embed([[0, 1]], [[1, 0]], 2, return_lsb=True)
		>>> old.tolist()
		[[False, True]]
		>>> lsb_watermark_embed(marked, old, 2).tolist()
		[[0.0, 1.0]]
	"""
	_check_bits(intensity_bits)
	levels = _levels(_image(cover), intensity_bits)
	bits = _image(mark, binary=True).astype(int)
	if bits.shape != levels.shape:
		raise ValueError("The watermark and cover must have the same shape.")
	new, old = _exchange_plane(levels, bits, intensity_bits, device)
	marked = ((levels & ~1) | new) / (2 ** intensity_bits - 1)
	return (marked, old) if return_lsb else marked


def lsb_watermark_extract(marked, intensity_bits=8, *, device="default.qubit") -> np.ndarray:
	"""Extract the NEQR low plane into a clean wire with SWAP.

	Args:
		marked: Watermarked 2D image in [0, 1]. No original cover is needed.
		intensity_bits: Same precision as embedding, from 1 to 16.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Boolean mark with the shape of the watermarked image.

	Example:
		>>> from hanai.operations import lsb_watermark_embed, lsb_watermark_extract
		>>> marked = lsb_watermark_embed([[0, 1]], [[1, 0]])
		>>> lsb_watermark_extract(marked).tolist()
		[[True, False]]
	"""
	_check_bits(intensity_bits)
	levels = _levels(_image(marked), intensity_bits)
	_, bits = _exchange_plane(levels, np.zeros_like(levels), intensity_bits, device)
	return bits


def _blocks(image, block_shape):
	if (not isinstance(block_shape, (list, tuple)) or len(block_shape) != 2
			or any(type(v) is not int or v < 1 for v in block_shape)):
		raise ValueError("block_shape must contain two positive integers.")
	h, w = block_shape
	rows, cols = image.shape
	if rows % h or cols % w:
		raise ValueError("block_shape must tile the image exactly.")
	return image.reshape(rows // h, h, cols // w, w).transpose(0, 2, 1, 3)


def _orientation(blocks, axis):
	if type(axis) is not int or axis not in (0, 1):
		raise ValueError("axis must be 0 (top-bottom) or 1 (left-right).")
	shape = blocks.shape[:2]
	forward = blocks.reshape(*shape, -1)
	reverse = np.flip(blocks, axis=2 + axis).reshape(*shape, -1)
	different = forward != reverse
	ambiguous = ~different.any(axis=-1)
	if ambiguous.any():
		y, x = np.argwhere(ambiguous)[0]
		raise ValueError(f"Block ({y}, {x}) is symmetric along axis {axis} and cannot encode a bit.")
	row, col = np.indices(shape)
	first = different.argmax(axis=-1)
	return forward[row, col, first] > reverse[row, col, first]


def geometric_watermark_embed(cover, mark, block_shape=(2, 2), *, axis=1, device="default.qubit") -> np.ndarray:
	"""Encode one bit per block by reflecting selected blocks on a circuit.

	Compare each block with its reflection in row-major order. At the first
	unequal pair, one means the block value exceeds its reflection. Flip when that
	orientation differs from the requested bit. This convention permits
	extraction without the original cover. The circuit permutes positions
	without quantising pixels.

	Args:
		cover: Non-empty 2D grey image in [0, 1].
		mark: Binary 2D array with one entry per block in the block grid.
		block_shape: (Height, width) of a non-overlapping rectangular block.
		axis: Reflect left-right (1) or top-bottom (0) within each block.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Watermarked image of the same shape and dtype as the cover.

	Raises:
		ValueError: For invalid tiling, a mismatched mark, or any symmetric
			block, including constant blocks and blocks assigned a zero bit.

	Example:
		>>> from hanai.operations import geometric_watermark_embed
		>>> geometric_watermark_embed([[0, 1], [0.25, 0.5]], [[1]]).tolist()
		[[1.0, 0.0], [0.5, 0.25]]
	"""
	pixels = _pixels(cover)
	blocks = _blocks(pixels, block_shape)
	orientation = _orientation(blocks, axis)
	bits = _image(mark, binary=True)
	if bits.shape != orientation.shape:
		raise ValueError(f"Expected a watermark of shape {orientation.shape}, one bit per block.")
	indices = np.arange(pixels.size).reshape(pixels.shape)
	order = _blocks(indices, block_shape)
	flip = bits != orientation
	order[flip] = np.flip(order[flip], axis=1 + axis)
	return _scramble_image(pixels, indices.ravel(), device=device)


def geometric_watermark_extract(marked, block_shape=(2, 2), *, axis=1) -> np.ndarray:
	"""Read the orientation of each block by classical comparison.

	Args:
		marked: Watermarked 2D grey image in [0, 1].
		block_shape: Same (height, width) as embedding.
		axis: Same reflection axis as embedding, 1 for left-right or 0 for top-bottom.

	Returns:
		Boolean mark with one bit per block. No original cover is required.

	Raises:
		ValueError: If blocks do not tile the image or a block is symmetric.

	Example:
		>>> from hanai.operations import geometric_watermark_extract
		>>> geometric_watermark_extract([[1, 0], [0.5, 0.25]]).tolist()
		[[True]]
	"""
	return _orientation(_blocks(_pixels(marked), block_shape), axis)
