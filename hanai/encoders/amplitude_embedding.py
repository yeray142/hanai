"""Amplitude encoding: pixels become the amplitudes of the state."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape
from .low_rank import _LowRankSupport


class AmplitudeEncoder(_LowRankSupport, ImageEncoder):
	"""Load the L2-normalised image into the amplitudes of ``ceil(log2(N))`` qubits.

	The state is ``sum_k (x_k / ||x||) |k>``, zero-padded up to a power of two.
	This is the most qubit-efficient encoding, but the overall scale ``||x||`` is
	lost: pass ``norm`` to :meth:`decode` to restore it, otherwise the decoded
	image has unit L2 norm. Differentiable in every interface.

	For images this is QPIE, the Quantum Probability Image Encoding (Yao et al., 2017).

	Low-rank compression (arXiv:2606.10874): pass ``rank=`` or ``fidelity=`` to prepare
	the closest rank-``r`` Schmidt approximation of the state instead of the exact one
	(see :mod:`hanai.encoders.low_rank`). The circuit is then built from an SVD of the
	pixels, so it is no longer differentiable and cannot batch; :meth:`decode` and
	:meth:`measure` are unchanged.

	Args:
		rank: Keep at most this many Schmidt terms of the encoded state. ``None``
			(default) with no ``fidelity`` prepares the exact state.
		fidelity: Instead of ``rank``, keep the fewest Schmidt terms whose state has at
			least this fidelity with the exact one, in ``(0, 1]``.
		split: Number of wires, counted from ``wires[0]``, in the first part of the
			Schmidt cut. Defaults to ``ceil(num_wires / 2)``.
	"""

	supports_batching = True

	def __init__(self, *, rank: Optional[int] = None, fidelity: Optional[float] = None, split: Optional[int] = None):
		self._init_low_rank(rank, fidelity, split)

	def num_wires(self, image_shape: ImageShape) -> int:
		return self._position_qubits(image_shape)

	def target_state(self, image: Any) -> np.ndarray:
		"""The exact amplitude-encoded (QPIE) statevector of ``image``.

		Args:
			image: One image with values in ``[0, 1]`` and at least one non-zero pixel.

		Returns:
			The normalised, zero-padded ``2**num_wires`` amplitudes.
		"""
		pixels = np.asarray(qml.math.to_numpy(image), dtype=float).reshape(-1)
		if not pixels.any():
			raise ValueError("Amplitude encoding needs at least one non-zero pixel.")
		state = np.zeros(2 ** self.num_wires(pixels.shape))
		state[: pixels.size] = pixels / np.linalg.norm(pixels)
		return state

	def encode(self, image: Any, wires: Sequence) -> None:
		if self._encode_low_rank(image, wires):
			return
		flat = self._pixels(image)
		if np.any(np.sum(qml.math.to_numpy(flat), axis=0) == 0.0):
			raise ValueError("Amplitude encoding needs at least one non-zero pixel.")
		if self._batched:
			flat = qml.math.transpose(flat)  # AmplitudeEmbedding wants (batch, N)
		qml.AmplitudeEmbedding(flat, wires=wires, pad_with=0.0, normalize=True)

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
		amplitudes = np.sqrt(probs[: self._num_pixels(image_shape)])
		return (amplitudes * (1.0 if norm is None else norm)).reshape(image_shape)


def amplitude_embedding(image: Any, wires: Sequence) -> None:
	"""Functional form of :class:`AmplitudeEncoder`: ``AmplitudeEncoder()(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`AmplitudeEncoder` accepts.
		wires: ``AmplitudeEncoder().num_wires(image.shape)`` wires, in the layout :class:`AmplitudeEncoder`
			describes.
	"""
	AmplitudeEncoder()(image, wires)
