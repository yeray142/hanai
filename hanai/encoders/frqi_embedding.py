"""FRQI: Flexible Representation of Quantum Images (Le et al., 2011)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape, _bits
from .low_rank import _LowRankSupport


class FRQIEncoder(_LowRankSupport, ImageEncoder):
	"""Encode pixel intensities as rotation angles on one colour qubit.

	The prepared state is

	.. math::

		|I\\rangle = \\frac{1}{\\sqrt{2^n}} \\sum_{k}
		\\left(\\cos\\theta_k |0\\rangle + \\sin\\theta_k |1\\rangle\\right) |k\\rangle,
		\\qquad \\theta_k = \\frac{\\pi}{2} x_k,

	so a pixel value ``x_k`` in ``[0, 1]`` maps linearly to an angle in ``[0, pi/2]``.
	The map is smooth, so gradients flow back to the pixels (any autodiff interface).

	Wire layout: ``wires[0]`` is the colour qubit, ``wires[1:]`` is the big-endian
	position register (``ceil(log2(num_pixels))`` qubits). Positions past the last
	pixel are left at angle 0. Supports batches (``batched=True``).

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

	Example:
		>>> from hanai.encoders import FRQIEncoder
		>>> from hanai.resources import encoder_resources
		>>> image = np.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
		>>> exact, compressed = FRQIEncoder(), FRQIEncoder(rank=1)
		>>> round(compressed.low_rank(image).fidelity, 4)
		0.9135
		>>> encoder_resources(compressed, image).depth < encoder_resources(exact, image).depth
		True
	"""

	supports_batching = True

	def __init__(self, *, rank: Optional[int] = None, fidelity: Optional[float] = None, split: Optional[int] = None):
		self._init_low_rank(rank, fidelity, split)

	def num_wires(self, image_shape: ImageShape) -> int:
		return 1 + self._position_qubits(image_shape)

	def target_state(self, image: Any) -> np.ndarray:
		"""The exact FRQI statevector of ``image`` (colour wire first), as a NumPy array.

		Args:
			image: One image with values in ``[0, 1]``.

		Returns:
			The ``2**num_wires`` real amplitudes the uncompressed circuit prepares.
		"""
		pixels = np.asarray(qml.math.to_numpy(image), dtype=float).reshape(-1)
		n = self.num_wires(pixels.shape) - 1
		theta = np.zeros(2 ** n)
		theta[: pixels.size] = np.pi / 2 * pixels
		return np.concatenate([np.cos(theta), np.sin(theta)]) / np.sqrt(2 ** n)

	def encode(self, image: Any, wires: Sequence) -> None:
		if self._encode_low_rank(image, wires):
			return
		colour, position = wires[0], wires[1:]
		n = len(position)
		angles = np.pi * self._pixels(image)  # RY(2 * theta), theta = pi/2 * x

		for wire in position:
			qml.Hadamard(wires=wire)
		for k in range(qml.math.shape(angles)[0]):
			qml.ctrl(qml.RY(angles[k], wires=colour), control=position, control_values=_bits(k, n))

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		probs = self._to_numpy(result).reshape(2, -1)  # [colour, position]
		n_pix = self._num_pixels(image_shape)
		theta = np.arctan2(np.sqrt(probs[1, :n_pix]), np.sqrt(probs[0, :n_pix]))
		return (theta * 2 / np.pi).reshape(image_shape)


def frqi_embedding(image: Any, wires: Sequence) -> None:
	"""Functional form of :class:`FRQIEncoder`: ``FRQIEncoder()(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`FRQIEncoder` accepts.
		wires: ``FRQIEncoder().num_wires(image.shape)`` wires, in the layout :class:`FRQIEncoder`
			describes.
	"""
	FRQIEncoder()(image, wires)
