"""FRQI: Flexible Representation of Quantum Images (Le et al., 2011)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape, _bits


class FRQIEncoder(ImageEncoder):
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
	"""

	supports_batching = True

	def num_wires(self, image_shape: ImageShape) -> int:
		return 1 + self._position_qubits(image_shape)

	def encode(self, image: Any, wires: Sequence) -> None:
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
