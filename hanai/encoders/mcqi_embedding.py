"""MCQI: Multi-Channel Quantum Image representation (Sun, Iliyasu, Yan, Dong, Hirota, 2011)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pennylane as qml

from . import _colour
from .base import ImageEncoder, ImageShape, _bits


class MCQIEncoder(ImageEncoder):
	"""Encode every colour channel as an FRQI-style angle on one shared colour qubit.

	For a channel-first image ``x`` of shape ``(C, H, W)`` the prepared state is

	.. math::

		|I\\rangle = \\frac{1}{\\sqrt{2^{c+n}}} \\sum_{k} \\sum_{j}
		\\left(\\cos\\theta_{jk} |0\\rangle + \\sin\\theta_{jk} |1\\rangle\\right)
		|j\\rangle |k\\rangle,
		\\qquad \\theta_{jk} = \\frac{\\pi}{2} x_{jk},

	where ``j`` runs over channels and ``k`` over pixel positions. With the four RGBa
	channels this is the MCQI state of Sun et al.: one colour qubit, two channel qubits
	and ``2m`` position qubits for a ``2^m x 2^m`` image. An RGB image (``C = 3``) leaves
	the fourth (alpha) channel at angle 0, and any ``C`` works: the channel register has
	``ceil(log2 C)`` qubits, so a one-channel image is exactly FRQI.

	Wire layout: ``wires[0]`` is the colour qubit, ``wires[1:1 + c]`` the big-endian
	channel register (``c = ceil(log2 C)``), ``wires[1 + c:]`` the big-endian position
	register (``ceil(log2(H * W))`` qubits, row then column). Slots past the last
	channel or pixel are left at angle 0.

	The angle map is smooth, so gradients flow back to the pixels (any autodiff
	interface).
	"""

	supports_batching = True

	def num_wires(self, image_shape: ImageShape) -> int:
		channels, pixels = _colour.split_channels(image_shape)
		return 1 + _colour.channel_qubits(channels) + self._position_qubits((pixels,))

	def encode(self, image: Any, wires: Sequence) -> None:
		channels, pixels = _colour.split_channels(self._image_shape(image))
		c = _colour.channel_qubits(channels)
		colour, channel, position = wires[0], wires[1 : 1 + c], wires[1 + c :]
		# (C, pixels) per image, or (C, pixels, batch) for a batch; RY(2 * theta), theta = pi/2 * x
		angles = np.pi * qml.math.reshape(self._pixels(image), (channels, pixels, -1) if self._batched else (channels, pixels))

		for wire in [*channel, *position]:
			qml.Hadamard(wires=wire)
		for j in range(channels):
			for k in range(pixels):
				qml.ctrl(
					qml.RY(angles[j][k], wires=colour),
					control=[*channel, *position],
					control_values=_bits(j, c) + _bits(k, len(position)),
				)

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		channels, pixels = _colour.split_channels(image_shape)
		c = _colour.channel_qubits(channels)
		probs = self._to_numpy(result).reshape(2, 2 ** c, -1)  # [colour, channel, position]
		probs = probs[:, :channels, :pixels]
		theta = np.arctan2(np.sqrt(probs[1]), np.sqrt(probs[0]))
		return (theta * 2 / np.pi).reshape(image_shape)


def mcqi_embedding(image: Any, wires: Sequence) -> None:
	"""Functional form of :class:`MCQIEncoder`: ``MCQIEncoder()(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`MCQIEncoder` accepts.
		wires: ``MCQIEncoder().num_wires(image.shape)`` wires, in the layout :class:`MCQIEncoder`
			describes.
	"""
	MCQIEncoder()(image, wires)
