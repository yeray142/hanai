"""NCQI: Novel Colour Quantum Image representation (Sang, Wang, Niu, 2017)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pennylane as qml

from . import _colour
from .base import ImageEncoder, ImageShape, _bits


class NCQIEncoder(ImageEncoder):
	"""Encode every channel's quantised value in a basis register: NEQR for colour.

	For a channel-first image ``x`` of shape ``(C, H, W)`` the prepared state is

	.. math::

		|I\\rangle = \\frac{1}{\\sqrt{2^n}} \\sum_k
		|v_{0k}\\rangle |v_{1k}\\rangle \\cdots |v_{C-1,k}\\rangle |k\\rangle,
		\\qquad v_{jk} = \\mathrm{round}\\left(x_{jk} (2^q - 1)\\right).

	With ``C = 3`` this is the NCQI state of Sang et al., ``|R G B\\rangle|y x\\rangle``,
	which needs ``3q + 2m`` qubits for a ``2^m x 2^m`` image.

	Wire layout: ``wires[:C * q]`` is the colour register, channel 0 first and each
	channel's ``q`` bits most significant first (``wires[:q]`` is red for RGB);
	``wires[C * q:]`` is the big-endian position register (``ceil(log2(H * W))``
	qubits, row then column).

	NCQI is a basis encoding, so it is not differentiable with respect to pixels.
	Decoding is exact from any measurement that keeps one shot per pixel. The default
	of 8 bits per channel needs 24 colour qubits for RGB, beyond statevector simulation;
	pass a smaller ``intensity_bits`` to simulate.

	Args:
		intensity_bits: Qubits ``q`` per channel, so each channel is quantised to
			``2^q`` levels. Defaults to 8 (24-bit colour for RGB).
	"""

	differentiable = False

	def __init__(self, intensity_bits: int = 8):
		if not isinstance(intensity_bits, int) or intensity_bits < 1:
			raise ValueError("intensity_bits must be a positive integer.")
		self.q = intensity_bits

	def num_wires(self, image_shape: ImageShape) -> int:
		channels, pixels = _colour.split_channels(image_shape)
		return channels * self.q + self._position_qubits((pixels,))

	def encode(self, image: Any, wires: Sequence) -> None:
		channels, pixels = _colour.split_channels(qml.math.shape(image))
		width = channels * self.q
		colour, position = wires[:width], wires[width:]
		levels = 2 ** self.q - 1
		values = np.rint(_colour.to_numpy(_colour.channel_rows(image)) * levels).astype(int)

		for wire in position:
			qml.Hadamard(wires=wire)
		for k in range(pixels):
			ctrl = _bits(k, len(position))
			for j in range(channels):
				for b, bit in enumerate(_bits(int(values[j, k]), self.q)):
					if bit:
						target = colour[j * self.q + b]
						qml.MultiControlledX(wires=[*position, target], control_values=ctrl)

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		channels, pixels = _colour.split_channels(image_shape)
		width = channels * self.q
		probs = self._to_numpy(result).reshape(2 ** width, -1)  # [colour, position]
		codes = np.argmax(probs[:, :pixels], axis=0)  # one colour word per pixel
		shifts = (channels - 1 - np.arange(channels)) * self.q
		values = (codes[None, :] >> shifts[:, None]) & (2 ** self.q - 1)
		return (values / (2 ** self.q - 1)).reshape(image_shape)


def ncqi_embedding(image: Any, wires: Sequence, intensity_bits: int = 8) -> None:
	"""Functional form of :class:`NCQIEncoder`: ``NCQIEncoder(intensity_bits)(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`NCQIEncoder` accepts.
		wires: ``NCQIEncoder(intensity_bits).num_wires(image.shape)`` wires, in the layout :class:`NCQIEncoder`
			describes.
		intensity_bits: Qubits per intensity value, as in the encoder. Defaults to 8.
	"""
	NCQIEncoder(intensity_bits)(image, wires)
