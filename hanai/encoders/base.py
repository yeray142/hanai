"""Shared interface for quantum image encoders.

Every encoder in :mod:`hanai.encoders` follows the same three-step contract:

1. ``encoder.num_wires(image_shape)`` tells you how many wires the encoding needs.
2. ``encoder(image, wires)`` queues the encoding gates inside a QNode (or tape).
3. ``encoder.measure(wires)`` returns the measurement that ``encoder.decode``
   understands, and ``encoder.decode(result, image_shape)`` turns that measurement
   result back into an image.

So an exact (analytic) round trip is always::

    @qml.qnode(qml.device("default.qubit"))
    def circuit(image):
        encoder(image, wires)
        return encoder.measure(wires)

    restored = encoder.decode(circuit(image), image.shape)

Images are arrays of any shape (``(H, W)``, ``(C, H, W)``, ...) with values in
``[0, 1]``. They are flattened in row-major (C) order; pixel ``k`` of the
flattened image is called "position ``k``". Position registers are big-endian:
the first position wire holds the most significant bit, matching PennyLane's
own basis-state ordering.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Sequence, Tuple

import numpy as np
import pennylane as qml

ImageShape = Tuple[int, ...]


class ImageEncoder(ABC):
	"""Base class for encoders that load a classical image into a quantum state."""

	#: Whether gradients flow from the encoded state back to the pixel values.
	differentiable: bool = True

	# ------------------------------------------------------------------ API

	@abstractmethod
	def num_wires(self, image_shape: ImageShape) -> int:
		"""Number of wires needed to encode an image of ``image_shape``."""

	@abstractmethod
	def encode(self, image: Any, wires: Sequence) -> None:
		"""Queue the encoding operations on ``wires``. Called by ``__call__``."""

	def measure(self, wires: Sequence):
		"""Measurement whose result :meth:`decode` expects. Defaults to ``qml.probs``."""
		return qml.probs(wires=list(wires))

	@abstractmethod
	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		"""Rebuild an image of ``image_shape`` from the result of :meth:`measure`."""

	def __call__(self, image: Any, wires: Sequence) -> None:
		"""Validate ``image`` and ``wires``, then queue the encoding gates.

		Args:
			image: One unbatched image with values in ``[0, 1]`` (NumPy array, torch
				tensor, nested list, or any array PennyLane understands).
			wires: Exactly :meth:`num_wires` wires, laid out as the encoder's class
				docstring describes.

		Raises:
			ValueError: If pixel values fall outside ``[0, 1]``, the image is empty,
				or the number of wires is wrong.
			TypeError: If ``image`` is not an array type PennyLane supports.
		"""
		image = self._validate(image)
		wires = list(wires)
		required = self.num_wires(tuple(qml.math.shape(image)))
		if len(wires) != required:
			raise ValueError(f"Need {required} wires, but got {len(wires)}.")
		self.encode(image, wires)

	# -------------------------------------------------------------- helpers

	@staticmethod
	def _validate(image: Any):
		if isinstance(image, (list, tuple)):
			image = np.asarray(image, dtype=float)
		if qml.math.get_interface(image) not in ("numpy", "torch", "jax", "tensorflow", "autograd"):
			raise TypeError(f"Unsupported image type: {type(image).__name__}")
		if qml.math.size(image) == 0:
			raise ValueError("Image must contain at least one pixel.")
		lo = float(np.min(qml.math.to_numpy(image)))
		hi = float(np.max(qml.math.to_numpy(image)))
		if lo < 0 or hi > 1:
			raise ValueError("Input image values must be normalized between 0 and 1.")
		return image

	@staticmethod
	def _num_pixels(image_shape: ImageShape) -> int:
		return int(np.prod(image_shape)) if len(image_shape) else 1

	@classmethod
	def _position_qubits(cls, image_shape: ImageShape) -> int:
		"""Qubits needed to index every pixel (at least one)."""
		return max(1, math.ceil(math.log2(cls._num_pixels(image_shape))))

	@staticmethod
	def _to_numpy(result: Any) -> np.ndarray:
		if isinstance(result, (list, tuple)):
			return np.array([ImageEncoder._to_numpy(r) for r in result])
		return np.asarray(qml.math.to_numpy(result), dtype=float)


def _bits(value: int, width: int) -> list[int]:
	"""Big-endian bit list of ``value`` (internal helper)."""
	return [(value >> (width - 1 - k)) & 1 for k in range(width)]
