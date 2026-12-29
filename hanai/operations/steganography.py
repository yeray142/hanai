"""One payload bit per NEQR pixel on a row-major interval.

Adapted from N. Jiang, N. Zhao and L. Wang, "LSB Based Quantum Image
Steganography Algorithm", Int. J. Theor. Phys. 55(1), 107–123 (2016),
DOI 10.1007/s10773-015-2640-0. Hanai uses the same NEQR SWAP circuit
as its watermark operations on the selected pixels. The caller supplies
an offset and length. No metadata or secret addressing is embedded.
"""

import numpy as np

from ._analysis import _check_bits, _image
from .neqr_edge_detection import _levels
from .watermarking import _exchange_plane


def _interval(size, offset, length):
	if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0 for v in (offset, length)):
		raise ValueError("offset and length must be non-negative integers.")
	offset, length = int(offset), int(length)
	if offset + length > size:
		raise ValueError(f"Payload exceeds capacity of {size} bits at offset {offset}.")
	return slice(offset, offset + length)


def lsb_stego_embed(cover, payload, intensity_bits=8, *, offset=0, device="default.qubit") -> np.ndarray:
	"""Hide a flat bit sequence in successive NEQR least significant bits.

	One bit fits per pixel. The whole cover is rounded to the selected grey
	levels and only the payload interval is loaded into the SWAP circuit.
	Use lossless storage and record the length separately.

	Args:
		cover: Non-empty 2D grey image in [0, 1].
		payload: 1D sequence of zeros and ones. Use NumPy packbits and
			unpackbits to convert between bytes and bits.
		intensity_bits: NEQR precision in bits, from 1 to 16.
		offset: Zero-based starting pixel in row-major order.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Normalised float image of the same shape as the cover.

	Raises:
		ValueError: For invalid bits or an interval outside the cover.

	Example:
		>>> from hanai.operations import lsb_stego_embed
		>>> lsb_stego_embed([[0, 0, 0]], [1, 0], 1, offset=1).tolist()
		[[0.0, 1.0, 0.0]]
	"""
	_check_bits(intensity_bits)
	levels = _levels(_image(cover), intensity_bits)
	bits = np.asarray(payload)
	if bits.ndim != 1 or bits.dtype.kind not in "biuf" or not np.all((bits == 0) | (bits == 1)):
		raise ValueError("payload must be a one-dimensional sequence of binary bits.")
	section = _interval(levels.size, offset, bits.size)
	values = levels.ravel()[section]
	new, _ = _exchange_plane(values, bits.astype(int), intensity_bits, device)
	levels.flat[section] = (values & ~1) | new
	return levels / (2 ** intensity_bits - 1)


def lsb_stego_extract(stego, length, intensity_bits=8, *, offset=0, device="default.qubit") -> np.ndarray:
	"""Recover a known number of bits from an NEQR low plane.

	Args:
		stego: 2D grey image in [0, 1] returned by :func:`lsb_stego_embed`.
		length: Number of bits to read.
		intensity_bits: Same precision as embedding, from 1 to 16.
		offset: Same row-major starting pixel as embedding.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		One-dimensional Boolean array in payload order.

	Raises:
		ValueError: For negative lengths or intervals beyond capacity.

	Example:
		>>> from hanai.operations import lsb_stego_embed, lsb_stego_extract
		>>> stego = lsb_stego_embed([[0, 1, 0]], [1, 0])
		>>> lsb_stego_extract(stego, 2).tolist()
		[True, False]
	"""
	_check_bits(intensity_bits)
	levels = _levels(_image(stego), intensity_bits)
	values = levels.ravel()[_interval(levels.size, offset, length)]
	_, bits = _exchange_plane(values, np.zeros_like(values), intensity_bits, device)
	return bits
