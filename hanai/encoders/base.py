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
	"""Base class for encoders that load a classical image into a quantum state.

	Every encoder follows the same contract: :meth:`num_wires` sizes the circuit,
	calling the encoder queues its gates, and :meth:`measure` plus :meth:`decode` read
	the image back. To write a new encoder, subclass this and implement
	:meth:`num_wires`, :meth:`encode` and :meth:`decode` (and :meth:`measure` if
	``qml.probs`` on all wires is not what :meth:`decode` needs).

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import FRQIEncoder
		>>> image = np.array([[0.0, 0.25], [0.5, 1.0]])
		>>> encoder = FRQIEncoder()
		>>> wires = range(encoder.num_wires(image.shape))
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(image, wires)
		...     return encoder.measure(wires)
		>>> np.round(encoder.decode(circuit(), image.shape), 6)
		array([[0.  , 0.25],
		       [0.5 , 1.  ]])
	"""

	#: Whether gradients flow from the encoded state back to the pixel values.
	differentiable: bool = True

	#: Whether ``encoder(images, wires, batched=True)`` works. Batches use PennyLane's
	#: parameter broadcasting, so they need a circuit whose gates do not depend on the
	#: pixel values; basis encodings (NEQR, GQIR, NCQI) cannot batch.
	supports_batching: bool = False

	# Set by ``__call__`` while ``encode`` runs on a batch (internal).
	_batched: bool = False

	# ------------------------------------------------------------------ API

	@abstractmethod
	def num_wires(self, image_shape: ImageShape) -> int:
		"""Number of wires needed to encode an image of ``image_shape``.

		Args:
			image_shape: Shape of one image, such as ``(H, W)`` or ``(C, H, W)``.

		Returns:
			The number of wires to pass to :meth:`__call__`.
		"""

	@abstractmethod
	def encode(self, image: Any, wires: Sequence) -> None:
		"""Queue the encoding operations on ``wires``.

		Subclasses implement this; users call the encoder itself (:meth:`__call__`),
		which validates the image and the wires first.

		Args:
			image: The validated image (a batch while :meth:`__call__` runs with
				``batched=True``; read pixels with ``self._pixels(image)``).
			wires: Exactly :meth:`num_wires` wires.
		"""

	def measure(self, wires: Sequence):
		"""Measurement whose result :meth:`decode` expects.

		Return it from the QNode after encoding. Defaults to ``qml.probs`` on all
		``wires``; works with exact simulation and with finite shots.

		Args:
			wires: The wires the image was encoded on.

		Returns:
			A PennyLane measurement process.
		"""
		return qml.probs(wires=list(wires))

	@abstractmethod
	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		"""Rebuild an image of ``image_shape`` from the result of :meth:`measure`.

		Args:
			result: What the QNode returned for :meth:`measure` (exact or estimated
				from shots).
			image_shape: Shape of the encoded image.

		Returns:
			The decoded image, a NumPy array of ``image_shape`` with values in ``[0, 1]``.
		"""

	def __call__(self, image: Any, wires: Sequence, *, batched: bool = False) -> None:
		"""Validate ``image`` and ``wires``, then queue the encoding gates.

		Args:
			image: One image with values in ``[0, 1]`` (NumPy array, torch tensor,
				nested list, or any array PennyLane understands). With
				``batched=True``, a stack of images of the same shape, batch axis first.
			wires: Exactly :meth:`num_wires` wires for one image, laid out as the
				encoder's class docstring describes.
			batched: Treat the first axis of ``image`` as a batch. The gates are
				queued once with broadcast parameters, so the QNode returns one result
				per image; split it with :meth:`decode_batch`. Only for encoders with
				:attr:`supports_batching`.

		Raises:
			ValueError: If pixel values fall outside ``[0, 1]``, the image is empty,
				or the number of wires is wrong.
			TypeError: If ``image`` is not an array type PennyLane supports.
			NotImplementedError: If ``batched=True`` and the encoder cannot batch.
		"""
		image = self._validate(image)
		wires = list(wires)
		shape = tuple(qml.math.shape(image))
		if batched:
			if not self.supports_batching:
				raise NotImplementedError(
					f"{type(self).__name__} builds a different circuit for every image, so it "
					"cannot batch: encode the images one at a time."
				)
			if len(shape) < 2:
				raise ValueError(f"A batch needs a batch axis and image axes; got shape {shape}.")
			shape = shape[1:]
		required = self.num_wires(shape)
		if len(wires) != required:
			raise ValueError(f"Need {required} wires, but got {len(wires)}.")
		self._batched = batched
		try:
			self.encode(image, wires)
		finally:
			self._batched = False

	def decode_batch(self, result: Any, image_shape: ImageShape, **decode_kwargs: Any) -> np.ndarray:
		"""Decode the result of a batched QNode into a stack of images.

		Args:
			result: What the QNode returned for ``encoder(images, wires, batched=True)``
				followed by ``encoder.measure(wires)``.
			image_shape: Shape of one image.
			**decode_kwargs: Passed on to :meth:`decode`. A list or 1-D array with one
				value per image (such as ``norm=`` for amplitude encodings) is split, so
				each image gets its own value.

		Returns:
			An array of shape ``(batch, *image_shape)``.
		"""
		items = self._split_batch(result)
		images = []
		for i, item in enumerate(items):
			kwargs = {
				key: (value[i] if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value) == 1 else value)
				for key, value in decode_kwargs.items()
			}
			images.append(self.decode(item, image_shape, **kwargs))
		return np.stack(images)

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

	def _image_shape(self, image: Any) -> ImageShape:
		"""Shape of one image, without the batch axis while encoding a batch."""
		shape = tuple(qml.math.shape(image))
		return shape[1:] if self._batched else shape

	def _pixels(self, image: Any) -> Any:
		"""Row-major pixel vector of ``image``.

		Shape ``(N,)`` for one image, and ``(N, batch)`` while encoding a batch, so
		``_pixels(image)[k]`` is pixel ``k`` (a broadcast parameter for a batch).
		"""
		if self._batched:
			batch = qml.math.shape(image)[0]
			return qml.math.transpose(qml.math.reshape(image, (batch, -1)))
		return qml.math.flatten(image)

	@classmethod
	def _split_batch(cls, result: Any) -> list:
		"""Split a broadcast QNode result into one result per image."""
		if isinstance(result, (list, tuple)):
			parts = [cls._to_numpy(r) for r in result]
			return [[part[i] for part in parts] for i in range(parts[0].shape[0])]
		array = cls._to_numpy(result)
		return [array[i] for i in range(array.shape[0])]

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
