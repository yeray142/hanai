"""Bitplane representation of quantum images (BRQI)."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape, _bits


class BRQIEncoder(ImageEncoder):
	"""Store the bit at each (plane, position) address on one value wire.

	Based on H.-S. Li et al., "A Quantum Image Representation Based on Bitplanes",
	IEEE Access 6, 62396–62404 (2018), DOI 10.1109/ACCESS.2018.2871691.

	The first wire holds the value. The next ``ceil(log2(q))`` wires index planes
	from the most significant bit (plane zero) downwards. The remaining wires
	index row-major pixels. Both addresses are big-endian and uniformly
	superposed. An 8-bit image of shape ``(2**n, 2**n)`` needs ``2*n + 4`` wires.
	Hanai extends this layout by filling unused plane and pixel addresses with
	zero. Decoding ignores this padding and treats unobserved bits as zero.

	Args:
		intensity_bits: Number of planes, from 1 to 53 (float64 precision).
			Pixels are rounded to the nearest of ``2**q`` levels.

	Example:
		>>> import pennylane as qml
		>>> from hanai.encoders import BRQIEncoder
		>>> encoder = BRQIEncoder(2)
		>>> wires = range(encoder.num_wires((2, 2)))
		>>> @qml.qnode(qml.device("default.qubit", wires=wires))
		... def circuit():
		...     encoder([[0, 1], [1, 0]], wires)
		...     return encoder.measure(wires)
		>>> encoder.decode(circuit(), (2, 2))
		array([[0., 1.],
		       [1., 0.]])
	"""

	differentiable = False
	supports_batching = False

	def __init__(self, intensity_bits: int = 8):
		if type(intensity_bits) is not int or not 1 <= intensity_bits <= 53:
			raise ValueError("intensity_bits must be an integer between 1 and 53.")
		self.q = intensity_bits
		self._plane_bits = (self.q - 1).bit_length()

	def num_wires(self, image_shape: ImageShape) -> int:
		return 1 + self._plane_bits + (self._num_pixels(image_shape) - 1).bit_length()

	def encode(self, image: Any, wires: Sequence) -> None:
		pixels = self._to_numpy(image).ravel()
		if not np.isfinite(pixels).all():
			raise ValueError("Pixels must be finite.")
		values = np.rint(pixels * (2 ** self.q - 1)).astype(np.int64)
		value, *address = wires
		for wire in address:
			qml.Hadamard(wire)
		for plane in range(self.q):
			bits = (values >> (self.q - 1 - plane)) & 1
			for position in np.flatnonzero(bits):
				if address:
					ctrl = _bits(plane, self._plane_bits) + _bits(int(position), len(address) - self._plane_bits)
					qml.MultiControlledX([*address, value], control_values=ctrl)
				else:
					qml.PauliX(value)

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		count = self._num_pixels(image_shape)
		probs = self._to_numpy(result).reshape(2, 2 ** self._plane_bits, 2 ** (count - 1).bit_length())
		planes = np.argmax(probs[:, :self.q, :count], axis=0)
		weights = 1 << np.arange(self.q - 1, -1, -1, dtype=np.int64)
		return ((weights @ planes) / (2 ** self.q - 1)).reshape(image_shape)


def brqi_embedding(image: Any, wires: Sequence, intensity_bits: int = 8) -> None:
	"""Queue the gates of :class:`BRQIEncoder` inside a circuit.

	Args:
		image: One image with values in [0, 1].
		wires: Value, plane and pixel wires in encoder order.
		intensity_bits: Number of bitplanes.

	Example:
		>>> from hanai.encoders import brqi_embedding
		>>> from hanai.resources import circuit_resources
		>>> circuit_resources(brqi_embedding, [[0, 1]], range(2), 1).num_wires
		2
	"""
	BRQIEncoder(intensity_bits)(image, wires)
