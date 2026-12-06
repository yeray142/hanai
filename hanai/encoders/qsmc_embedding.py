"""QSMC & QSNC: quantum states for M colours and N coordinates (Li et al., 2014)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape, _bits


class QSMCEncoder(ImageEncoder):
	"""Encode each pixel's colour and its coordinate as two angle qubits (QSMC & QSNC).

	The prepared state is

	.. math::

		|I\\rangle = \\frac{1}{\\sqrt{2^n}} \\sum_k
		\\left(\\cos\\varphi_k |0\\rangle + \\sin\\varphi_k |1\\rangle\\right)
		\\left(\\cos\\theta_k |0\\rangle + \\sin\\theta_k |1\\rangle\\right) |k\\rangle,

	with the colour angle (QSMC) ``phi_k = (pi/2) x_k`` and the coordinate angle (QSNC)
	``theta_k = (pi/2) k / (N - 1)`` for ``N`` pixels, so both map linearly onto
	``[0, pi/2]``. The coordinate qubit stores where the pixel is in the same angle form
	as its colour, so a colour and its coordinate are read back together;
	:meth:`decode_coordinates` recovers the coordinates. For ``2^m x 2^m`` images this
	takes ``2 + 2m`` qubits, as in Li et al.

	Images of any shape are flattened row-major, so a channel-first colour image
	``(C, H, W)`` gets one coordinate per channel sample (colour values are angles, so
	one colour qubit holds any number of levels).

	Wire layout: ``wires[0]`` is the colour qubit (QSMC), ``wires[1]`` the coordinate
	qubit (QSNC), ``wires[2:]`` the big-endian position register
	(``ceil(log2(num_pixels))`` qubits). Positions past the last pixel are left at
	angle 0 on both qubits.

	The colour map is smooth, so gradients flow back to the pixels.
	"""

	supports_batching = True

	def num_wires(self, image_shape: ImageShape) -> int:
		return 2 + self._position_qubits(image_shape)

	@staticmethod
	def coordinate_angles(num_pixels: int) -> np.ndarray:
		"""QSNC angles ``theta_k = (pi/2) k / (N - 1)`` for ``N = num_pixels`` coordinates."""
		if num_pixels == 1:
			return np.zeros(1)
		return np.pi / 2 * np.arange(num_pixels) / (num_pixels - 1)

	def encode(self, image: Any, wires: Sequence) -> None:
		colour, coordinate, position = wires[0], wires[1], wires[2:]
		n = len(position)
		angles = np.pi * self._pixels(image)  # RY(2 * phi), phi = pi/2 * x
		pixels = qml.math.shape(angles)[0]
		coords = 2 * self.coordinate_angles(pixels)

		for wire in position:
			qml.Hadamard(wires=wire)
		for k in range(pixels):
			ctrl = _bits(k, n)
			qml.ctrl(qml.RY(angles[k], wires=colour), control=position, control_values=ctrl)
			if coords[k]:
				qml.ctrl(qml.RY(coords[k], wires=coordinate), control=position, control_values=ctrl)

	def _marginals(self, result: Any, image_shape: ImageShape) -> tuple[np.ndarray, np.ndarray]:
		probs = self._to_numpy(result).reshape(2, 2, -1)  # [colour, coordinate, position]
		n_pix = self._num_pixels(image_shape)
		probs = probs[:, :, :n_pix]
		return probs.sum(axis=1), probs.sum(axis=0)

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		colour, _ = self._marginals(result, image_shape)
		phi = np.arctan2(np.sqrt(colour[1]), np.sqrt(colour[0]))
		return (phi * 2 / np.pi).reshape(image_shape)

	def decode_coordinates(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		"""Flattened pixel index of each position, read from the coordinate qubit (QSNC).

		Returns an integer array of ``image_shape``; on an exact simulation entry ``k``
		of the flattened result is ``k``.
		"""
		_, coordinate = self._marginals(result, image_shape)
		n_pix = self._num_pixels(image_shape)
		theta = np.arctan2(np.sqrt(coordinate[1]), np.sqrt(coordinate[0]))
		index = np.rint(theta * 2 / np.pi * max(n_pix - 1, 0)).astype(int)
		return index.reshape(image_shape)


def qsmc_embedding(image: Any, wires: Sequence) -> None:
	"""Functional form of :class:`QSMCEncoder`: ``QSMCEncoder()(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`QSMCEncoder` accepts.
		wires: ``QSMCEncoder().num_wires(image.shape)`` wires, in the layout :class:`QSMCEncoder`
			describes.
	"""
	QSMCEncoder()(image, wires)
