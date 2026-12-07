"""Qubit lattice: one qubit per pixel, laid out on the image grid (Venegas-Andraca and Bose, 2003)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape


class QubitLatticeEncoder(ImageEncoder):
	"""Store every pixel in its own qubit, optionally in several identical copies.

	Pixel ``x`` becomes

	.. math::

		|p\\rangle = \\cos\\theta |0\\rangle + \\sin\\theta |1\\rangle,
		\\qquad \\theta = \\frac{\\pi}{2} x,

	the same single-qubit state as FRQI's colour qubit, but with no position
	register: the image is a product state on a lattice of qubits. That makes the
	state cheap to prepare (one ``RY`` per qubit, depth 1) and lets local operations
	act on neighbouring pixels directly, at the price of one qubit per pixel.

	A single qubit reveals its pixel only statistically, so the original proposal
	keeps several copies of the lattice and reads the value from all of them.
	``copies=c`` prepares ``c`` lattices; :meth:`decode` averages them, so ``c``
	copies with ``s`` shots give the error of ``c * s`` shots.

	Wire layout: copy-major, then row-major: wire ``c * N + k`` holds pixel ``k`` of
	copy ``c``. :meth:`lattice` returns the wires as an array shaped like the image.
	Differentiable in every interface.

	Args:
		copies: Number of copies of the lattice. Defaults to 1.
	"""

	supports_batching = True

	def __init__(self, copies: int = 1):
		if not isinstance(copies, int) or copies < 1:
			raise ValueError("copies must be a positive integer.")
		self.copies = copies

	def num_wires(self, image_shape: ImageShape) -> int:
		"""``copies`` times the number of pixels."""
		return self.copies * self._num_pixels(image_shape)

	def lattice(self, wires: Sequence, image_shape: ImageShape) -> np.ndarray:
		"""Wires arranged as an object array of shape ``(copies, *image_shape)``.

		``lattice(wires, shape)[c, y, x]`` is the wire that holds pixel ``(y, x)`` of
		copy ``c``, so neighbours on the image are neighbours in the array.

		Raises:
			ValueError: If ``wires`` does not hold exactly :meth:`num_wires` wires.
		"""
		wires = list(wires)
		if len(wires) != self.num_wires(image_shape):
			raise ValueError(f"Need {self.num_wires(image_shape)} wires, but got {len(wires)}.")
		grid = np.empty(len(wires), dtype=object)
		grid[:] = wires
		return grid.reshape((self.copies, *tuple(image_shape)))

	def encode(self, image: Any, wires: Sequence) -> None:
		"""One ``RY(pi x)`` per qubit, repeated on every copy."""
		angles = np.pi * self._pixels(image)
		n_pix = qml.math.shape(angles)[0]
		for c in range(self.copies):
			for k in range(n_pix):
				qml.RY(angles[k], wires=wires[c * n_pix + k])

	def measure(self, wires: Sequence):
		"""One ``qml.probs`` per wire, so shot noise on each pixel stays independent."""
		return [qml.probs(wires=w) for w in wires]

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		"""Average ``P(1)`` over the copies and invert ``P(1) = sin^2(pi x / 2)``."""
		probs = self._to_numpy(result).reshape(self.copies, -1, 2)
		p1 = np.clip(probs[..., 1].mean(axis=0), 0.0, 1.0)
		return (2 / np.pi * np.arcsin(np.sqrt(p1))).reshape(image_shape)


def qubit_lattice_embedding(image: Any, wires: Sequence, copies: int = 1) -> None:
	"""Functional form of :class:`QubitLatticeEncoder`: ``QubitLatticeEncoder(copies)(image, wires)``.

	Use it inside a QNode when you only need the encoding gates; keep an encoder
	instance instead when you also want to measure and decode.

	Args:
		image: The image, with values in ``[0, 1]``, in the shape :class:`QubitLatticeEncoder` accepts.
		wires: ``QubitLatticeEncoder(copies).num_wires(image.shape)`` wires, in the layout :class:`QubitLatticeEncoder`
			describes.
		copies: Number of copies of the qubit lattice. Defaults to 1.
	"""
	QubitLatticeEncoder(copies)(image, wires)
