"""Real Ket: hierarchical quadtree amplitude encoding (Latorre, 2005)."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape


class RealKetEncoder(ImageEncoder):
	"""Amplitude encoding with the pixels ordered as a quadtree, coarse to fine.

	For a ``2^n x 2^n`` image, wires ``2i`` and ``2i + 1`` pick the row half and the
	column half at level ``i`` of the quadtree, so each pair of qubits chooses one of
	four quadrants and the next pair zooms into it:

	.. math::

		|I\\rangle = \\frac{1}{\\lVert x \\rVert} \\sum_{y, x}
		x_{yx}\\, |y_{n-1} x_{n-1}\\rangle |y_{n-2} x_{n-2}\\rangle \\cdots |y_0 x_0\\rangle.

	The amplitudes are those of :class:`AmplitudeEncoder`; only the qubit order
	changes. In this order the entanglement between the first ``2i`` wires and the
	rest measures how much detail the image has below level ``i``, which is what
	Latorre used to compress images by truncating that entanglement.

	Other sizes and shapes: each axis of length ``L`` is padded to ``2^ceil(log2 L)``
	(at least 2) with black pixels, and the axes' bits are interleaved, most
	significant first, in axis order. When one axis runs out of bits the others
	continue alone, so a ``2 x 8`` image uses wires ``y0 x2 x1 x0``.
	:meth:`wire_bits` lists which axis and bit each wire holds.

	As with amplitude encoding the overall scale ``||x||`` is lost: pass ``norm`` to
	:meth:`decode` to restore it. Differentiable in every interface.
	"""

	supports_batching = True

	@staticmethod
	def _axis_qubits(image_shape: ImageShape) -> List[int]:
		shape = tuple(image_shape) or (1,)
		return [max(1, math.ceil(math.log2(d))) for d in shape]

	def num_wires(self, image_shape: ImageShape) -> int:
		"""``ceil(log2 L)`` (at least 1) qubits per image axis of length ``L``."""
		return sum(self._axis_qubits(image_shape))

	def wire_bits(self, image_shape: ImageShape) -> List[Tuple[int, int]]:
		"""``(axis, bit)`` held by each wire, in wire order; bit 0 is the least significant.

		For a ``4 x 4`` image this is ``[(0, 1), (1, 1), (0, 0), (1, 0)]``: row high bit,
		column high bit, row low bit, column low bit.
		"""
		widths = self._axis_qubits(image_shape)
		order = []
		for level in range(max(widths)):
			for axis, width in enumerate(widths):
				if level < width:
					order.append((axis, width - 1 - level))
		return order

	def _gather(self, image_shape: ImageShape) -> np.ndarray:
		"""For each basis state, the row-major pixel index it holds, or ``N`` for padding."""
		shape = tuple(image_shape) or (1,)
		order = self.wire_bits(shape)
		n = len(order)
		states = np.arange(2 ** n)
		coords = [np.zeros_like(states) for _ in shape]
		for wire, (axis, bit) in enumerate(order):
			coords[axis] |= ((states >> (n - 1 - wire)) & 1) << bit
		inside = np.all([c < d for c, d in zip(coords, shape)], axis=0)
		flat = np.ravel_multi_index([np.minimum(c, d - 1) for c, d in zip(coords, shape)], shape)
		return np.where(inside, flat, self._num_pixels(shape))

	def encode(self, image: Any, wires: Sequence) -> None:
		"""Reorder the pixels into quadtree order and load them with ``qml.AmplitudeEmbedding``."""
		flat = self._pixels(image)
		if np.any(np.sum(qml.math.to_numpy(flat), axis=0) == 0.0):
			raise ValueError("Real Ket encoding needs at least one non-zero pixel.")
		padded = qml.math.concatenate([flat, qml.math.zeros_like(flat[:1])])
		state = qml.math.take(padded, self._gather(self._image_shape(image)), axis=0)
		if self._batched:
			state = qml.math.transpose(state)  # AmplitudeEmbedding wants (batch, N)
		qml.AmplitudeEmbedding(state, wires=wires, normalize=True)

	def decode(self, result: Any, image_shape: ImageShape, norm: Optional[float] = None) -> np.ndarray:
		"""Rebuild the image from the result of :meth:`measure`.

		The pixels are the square roots of the probabilities, so the decoded image has
		unit L2 norm unless you pass the original ``norm``.

		Args:
			result: What the QNode returned for :meth:`measure`.
			image_shape: Shape of the encoded image.
			norm: The image's L2 norm, ``np.linalg.norm(image)``, to restore its scale.

		Returns:
			The decoded image, a NumPy array of ``image_shape``.
		"""
		probs = self._to_numpy(result).reshape(-1)
		gather = self._gather(image_shape)
		n_pix = self._num_pixels(image_shape)
		image = np.zeros(n_pix)
		inside = gather < n_pix
		image[gather[inside]] = np.sqrt(probs[inside])
		return (image * (1.0 if norm is None else norm)).reshape(image_shape)


def real_ket_embedding(image: Any, wires: Sequence) -> None:
	"""Functional form of :class:`RealKetEncoder`: ``RealKetEncoder()(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`RealKetEncoder` accepts.
		wires: ``RealKetEncoder().num_wires(image.shape)`` wires, in the layout :class:`RealKetEncoder`
			describes.
	"""
	RealKetEncoder()(image, wires)
