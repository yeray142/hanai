"""Amplitude encoding: pixels become the amplitudes of the state."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape


class AmplitudeEncoder(ImageEncoder):
	"""Load the L2-normalised image into the amplitudes of ``ceil(log2(N))`` qubits.

	The state is ``sum_k (x_k / ||x||) |k>``, zero-padded up to a power of two.
	This is the most qubit-efficient encoding, but the overall scale ``||x||`` is
	lost: pass ``norm`` to :meth:`decode` to restore it, otherwise the decoded
	image has unit L2 norm. Differentiable in every interface.
	"""

	supports_batching = True

	def num_wires(self, image_shape: ImageShape) -> int:
		return self._position_qubits(image_shape)

	def encode(self, image: Any, wires: Sequence) -> None:
		flat = self._pixels(image)
		if np.any(np.sum(qml.math.to_numpy(flat), axis=0) == 0.0):
			raise ValueError("Amplitude encoding needs at least one non-zero pixel.")
		if self._batched:
			flat = qml.math.transpose(flat)  # AmplitudeEmbedding wants (batch, N)
		qml.AmplitudeEmbedding(flat, wires=wires, pad_with=0.0, normalize=True)

	def decode(self, result: Any, image_shape: ImageShape, norm: Optional[float] = None) -> np.ndarray:
		probs = self._to_numpy(result).reshape(-1)
		amplitudes = np.sqrt(probs[: self._num_pixels(image_shape)])
		return (amplitudes * (1.0 if norm is None else norm)).reshape(image_shape)


def amplitude_embedding(image: Any, wires: Sequence) -> None:
	"""Functional form of :class:`AmplitudeEncoder`."""
	AmplitudeEncoder()(image, wires)
