"""GQIR: Generalised Quantum Image Representation (Jiang, Abd-El-Atty, Wang, 2015)."""

from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape, _bits


class GQIREncoder(ImageEncoder):
	"""NEQR for images of any size: one position register per image axis.

	For an ``H x W`` image with ``h = ceil(log2 H)`` and ``w = ceil(log2 W)``, the
	prepared state is

	.. math::

		|I\\rangle = \\frac{1}{\\sqrt{2^{h+w}}} \\sum_{y=0}^{H-1} \\sum_{x=0}^{W-1}
		|v_{yx}\\rangle |y\\rangle |x\\rangle,
		\\qquad v_{yx} = \\mathrm{round}\\left(x_{yx} (2^q - 1)\\right),

	and every ``(y, x)`` outside the image keeps intensity 0. Unlike
	:class:`NEQREncoder`, which flattens the image into one position register, the
	row and the column always have their own registers, so ``|y>`` and ``|x>`` are
	the true coordinates even when ``W`` is not a power of two (for a ``3 x 5`` image,
	pixel ``(1, 2)`` is ``|01>|010>``). On ``2^m x 2^n`` images GQIR is INEQR
	(Jiang and Wang, 2015), and on ``2^n x 2^n`` images it prepares the same state as
	NEQR.

	The encoder accepts images of any number of axes: each axis ``d`` of length
	``L_d`` gets a big-endian register of ``ceil(log2 L_d)`` qubits (at least one), in
	axis order. A ``(C, H, W)`` image therefore gets channel, row and column
	registers.

	Wire layout: ``wires[:q]`` is the intensity register (most significant bit
	first), followed by the axis registers; :meth:`registers` splits a wire list for
	you. GQIR is a basis encoding, so it is not differentiable with respect to pixels.
	Decoding takes the most likely intensity at each position, so it is exact on a
	simulator and needs only enough shots to see every position once.

	Args:
		intensity_bits: Number of qubits ``q`` in the intensity register, so pixel
			values are quantised to ``2^q`` grey levels. Defaults to 8 (256 levels).
	"""

	differentiable = False

	def __init__(self, intensity_bits: int = 8):
		if not isinstance(intensity_bits, int) or intensity_bits < 1:
			raise ValueError("intensity_bits must be a positive integer.")
		self.q = intensity_bits

	@staticmethod
	def _axis_qubits(image_shape: ImageShape) -> List[int]:
		shape = tuple(image_shape) or (1,)
		return [max(1, math.ceil(math.log2(d))) for d in shape]

	def num_wires(self, image_shape: ImageShape) -> int:
		"""Intensity qubits plus ``ceil(log2 L)`` (at least 1) qubits per image axis."""
		return self.q + sum(self._axis_qubits(image_shape))

	def registers(self, wires: Sequence, image_shape: ImageShape) -> Tuple[list, List[list]]:
		"""Split ``wires`` into ``(intensity_wires, [axis_0_wires, axis_1_wires, ...])``.

		For a 2-D image this is ``(intensity, [row_wires, col_wires])``, ready for
		position-register operations that act on rows or columns.

		Raises:
			ValueError: If ``wires`` does not hold exactly :meth:`num_wires` wires.
		"""
		wires = list(wires)
		if len(wires) != self.num_wires(image_shape):
			raise ValueError(f"Need {self.num_wires(image_shape)} wires, but got {len(wires)}.")
		axes, start = [], self.q
		for n in self._axis_qubits(image_shape):
			axes.append(wires[start:start + n])
			start += n
		return wires[: self.q], axes

	def _position_index(self, image_shape: ImageShape) -> np.ndarray:
		"""Basis index in the position registers of every pixel, in row-major order."""
		shape = tuple(image_shape) or (1,)
		widths = self._axis_qubits(shape)
		index = np.zeros(shape, dtype=np.int64)
		for axis, (length, width) in enumerate(zip(shape, widths)):
			coord = np.arange(length).reshape([-1 if a == axis else 1 for a in range(len(shape))])
			shift = sum(widths[axis + 1:])
			index = index + (coord << shift)
		return index.reshape(-1)

	def encode(self, image: Any, wires: Sequence) -> None:
		"""Hadamards on the position registers, then one multi-controlled X per set intensity bit."""
		shape = tuple(qml.math.shape(image))
		intensity, axes = GQIREncoder.registers(self, wires, shape)
		position = [w for axis in axes for w in axis]
		levels = 2 ** self.q - 1
		values = np.rint(self._to_numpy(qml.math.flatten(image)) * levels).astype(int)

		for wire in position:
			qml.Hadamard(wires=wire)
		for k, value in zip(self._position_index(shape), values):
			ctrl = _bits(int(k), len(position))
			for b, bit in enumerate(_bits(int(value), self.q)):
				if bit:
					qml.MultiControlledX(wires=[*position, intensity[b]], control_values=ctrl)

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		"""Most likely intensity at each pixel's ``(y, x)`` position, scaled back to ``[0, 1]``."""
		probs = self._to_numpy(result).reshape(2 ** self.q, -1)  # [intensity, position]
		values = np.argmax(probs[:, self._position_index(image_shape)], axis=0)
		return (values / (2 ** self.q - 1)).reshape(image_shape)


def gqir_embedding(image: Any, wires: Sequence, intensity_bits: int = 8) -> None:
	"""Functional form of :class:`GQIREncoder`: ``GQIREncoder(intensity_bits)(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`GQIREncoder` accepts.
		wires: ``GQIREncoder(intensity_bits).num_wires(image.shape)`` wires, in the layout :class:`GQIREncoder`
			describes.
		intensity_bits: Qubits per intensity value, as in the encoder. Defaults to 8.
	"""
	GQIREncoder(intensity_bits)(image, wires)
