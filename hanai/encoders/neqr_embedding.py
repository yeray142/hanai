"""NEQR: Novel Enhanced Quantum Representation (Zhang et al., 2013)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape, _bits
from .low_rank import _LowRankSupport


class NEQREncoder(_LowRankSupport, ImageEncoder):
	"""Encode each quantised pixel intensity in a ``q``-qubit basis register.

	The prepared state is

	.. math::

		|I\\rangle = \\frac{1}{\\sqrt{2^n}} \\sum_k |v_k\\rangle |k\\rangle,
		\\qquad v_k = \\mathrm{round}\\left(x_k (2^q - 1)\\right).

	Wire layout: ``wires[:q]`` is the intensity register (most significant bit
	first), ``wires[q:]`` is the big-endian position register
	(``ceil(log2(num_pixels))`` qubits). For a ``2^m x 2^m`` image this is the
	usual NEQR layout of ``m`` row qubits followed by ``m`` column qubits.

	NEQR is a basis encoding, so it is not differentiable with respect to pixels.
	Decoding is exact from any measurement that keeps one shot per pixel.

	Low-rank compression (arXiv:2606.10874): pass ``rank=`` or ``fidelity=`` to prepare
	the closest rank-``r`` Schmidt approximation of the state instead of the exact one
	(see :mod:`hanai.encoders.low_rank`). The circuit is then built from an SVD of the
	pixels, as before; :meth:`decode` and
	:meth:`measure` are unchanged.

	Decoding a compressed state still picks the most likely grey level of each pixel,
	so a moderate rank often decodes to the exact image.

	Args:
		intensity_bits: Number of qubits ``q`` in the intensity register, so pixel
			values are quantised to ``2^q`` grey levels. Defaults to 8 (256 levels).
		rank: Keep at most this many Schmidt terms of the encoded state. ``None``
			(default) with no ``fidelity`` prepares the exact state.
		fidelity: Instead of ``rank``, keep the fewest Schmidt terms whose state has at
			least this fidelity with the exact one, in ``(0, 1]``.
		split: Number of wires, counted from ``wires[0]``, in the first part of the
			Schmidt cut. Defaults to ``ceil(num_wires / 2)``.
	"""

	differentiable = False

	def __init__(
		self,
		intensity_bits: int = 8,
		*,
		rank: Optional[int] = None,
		fidelity: Optional[float] = None,
		split: Optional[int] = None,
	):
		if not isinstance(intensity_bits, int) or intensity_bits < 1:
			raise ValueError("intensity_bits must be a positive integer.")
		self.q = intensity_bits
		self._init_low_rank(rank, fidelity, split)

	def num_wires(self, image_shape: ImageShape) -> int:
		return self.q + self._position_qubits(image_shape)

	def target_state(self, image: Any) -> np.ndarray:
		"""The exact NEQR statevector of ``image`` (intensity wires first).

		Args:
			image: One image with values in ``[0, 1]``.

		Returns:
			The ``2**num_wires`` real amplitudes the uncompressed circuit prepares.
		"""
		values = np.rint(self._to_numpy(qml.math.flatten(image)) * (2 ** self.q - 1)).astype(int)
		n = self.num_wires(values.shape) - self.q
		state = np.zeros(2 ** (self.q + n))
		positions = np.arange(2 ** n)
		levels = np.zeros(2 ** n, dtype=int)
		levels[: values.size] = values
		state[levels * 2 ** n + positions] = 1.0 / np.sqrt(2 ** n)
		return state

	def encode(self, image: Any, wires: Sequence) -> None:
		if self._encode_low_rank(image, wires):
			return
		intensity, position = wires[: self.q], wires[self.q:]
		n = len(position)
		levels = 2 ** self.q - 1
		values = np.rint(self._to_numpy(qml.math.flatten(image)) * levels).astype(int)

		for wire in position:
			qml.Hadamard(wires=wire)
		for k, value in enumerate(values):
			ctrl = _bits(k, n)
			for b, bit in enumerate(_bits(int(value), self.q)):
				if bit:
					qml.MultiControlledX(wires=[*position, intensity[b]], control_values=ctrl)

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		probs = self._to_numpy(result).reshape(2 ** self.q, -1)  # [intensity, position]
		n_pix = self._num_pixels(image_shape)
		values = np.argmax(probs[:, :n_pix], axis=0)
		return (values / (2 ** self.q - 1)).reshape(image_shape)


def neqr_embedding(image: Any, wires: Sequence, intensity_bits: int = 8) -> None:
	"""Functional form of :class:`NEQREncoder`: ``NEQREncoder(intensity_bits)(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`NEQREncoder` accepts.
		wires: ``NEQREncoder(intensity_bits).num_wires(image.shape)`` wires, in the layout :class:`NEQREncoder`
			describes.
		intensity_bits: Qubits per intensity value, as in the encoder. Defaults to 8.
	"""
	NEQREncoder(intensity_bits)(image, wires)
