"""Angle encoding: one qubit per pixel."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape


class AngleEncoder(ImageEncoder):
	"""Rotate one qubit per pixel by ``pi * x``.

	Each wire ends in ``cos(pi x/2)|0> + sin(pi x/2)|1>`` (up to a phase for ``"X"``),
	so ``<Z> = cos(pi x)`` and decoding is ``x = arccos(<Z>) / pi``. Uses as many
	wires as pixels, so it suits small images, patches or pooled features.
	Differentiable in every interface.

	Args:
		rotation: ``"Y"`` (default, real amplitudes) or ``"X"``.
	"""

	supports_batching = True

	_GATES = {"X": qml.RX, "Y": qml.RY}

	def __init__(self, rotation: str = "Y"):
		if rotation not in self._GATES:
			raise ValueError(f"rotation must be one of {sorted(self._GATES)}, got {rotation!r}.")
		self.rotation = rotation

	def num_wires(self, image_shape: ImageShape) -> int:
		return self._num_pixels(image_shape)

	def encode(self, image: Any, wires: Sequence) -> None:
		features = np.pi * self._pixels(image)
		if self._batched:
			features = qml.math.transpose(features)  # AngleEmbedding wants (batch, N)
		qml.AngleEmbedding(features, wires=wires, rotation=self.rotation)

	def measure(self, wires: Sequence):
		return [qml.expval(qml.PauliZ(w)) for w in wires]

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		z = np.clip(self._to_numpy(result).reshape(-1), -1.0, 1.0)
		return (np.arccos(z) / np.pi).reshape(image_shape)


def angle_embedding(image: Any, wires: Sequence, rotation: str = "Y") -> None:
	"""Functional form of :class:`AngleEncoder`: ``AngleEncoder(rotation)(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`AngleEncoder` accepts.
		wires: ``AngleEncoder(rotation).num_wires(image.shape)`` wires, in the layout :class:`AngleEncoder`
			describes.
		rotation: ``"Y"`` (default) or ``"X"``, as in the encoder.
	"""
	AngleEncoder(rotation)(image, wires)
