"""Reversible position permutations for quantum image processing demonstrations.

These operations are not cryptographically secure encryption. They preserve
every pixel value and its frequency. Do not use them to protect data.

Inspired by R.-G. Zhou, Q. Wu, M.-Q. Zhang and C.-Y. Shen, "Quantum Image
Encryption and Decryption Algorithms Based on Quantum Image Geometric
Transformations", Int. J. Theor. Phys. 52(6), 1802–1817 (2013),
DOI 10.1007/s10773-012-1274-8. Hanai uses an explicit permutation or a
fixed sequence of rotation, reflection and cyclic shifts. The inverse is
the adjoint circuit. There is no key generation or intensity masking.
"""

import numpy as np
import pennylane as qml

from ._analysis import _image, _position, _uniform
from .geometric import flip_horizontal, rotate
from .neqr_edge_detection import _bits
from .translation import translate


def _pixels(image):
	"""Validate as a Hanai grey image but preserve the exact input dtype."""
	if hasattr(image, "detach"):
		image = image.detach().cpu().numpy()
	_image(image)
	return np.asarray(image)


def _exchange(left, right, position):
	"""Swap two addresses by walking a Gray path and restoring its interior."""
	path = []
	for i, bit in enumerate(_bits(left ^ right, len(position))):
		if bit:
			values = _bits(left, len(position))
			controls = position[:i] + position[i + 1:]
			path.append(([*controls, position[i]], values[:i] + values[i + 1:]))
			left ^= 1 << (len(position) - 1 - i)
	for wires, controls in path + path[-2::-1]:
		if controls:
			qml.MultiControlledX(wires, control_values=controls)
		else:
			qml.PauliX(wires[0])


def _permutation(position, permutation):
	"""A cycle (a,b,c) in the gather indices swaps (a,b) then (b,c)."""
	seen = set()
	for first in range(len(permutation)):
		if first in seen:
			continue
		current = first
		seen.add(current)
		while permutation[current] != first:
			following = int(permutation[current])
			_exchange(current, following, position)
			current = following
			seen.add(current)


def _geometry(position, row_bits, key):
	turns, mirror, down, right = key
	rows, cols = position[:row_bits], position[row_bits:]
	rotate(rows, cols, turns)
	if mirror:
		flip_horizontal(cols)
	translate(rows, cols, rows=down, cols=right)


def _apply(pixels, transform, args, inverse, device):
	"""Read source addresses at transformed positions, then gather exact pixels."""
	position = _position(pixels.size, 0)
	width = len(position)
	operation = qml.adjoint(transform) if inverse else transform
	indices = np.zeros(pixels.size, dtype=int)
	# Tag up to six source bits per pass. This bounds the state size at
	# 64 amplitudes per padded pixel, independent of the intensity precision.
	for start in range(0, width, 6):
		source = position[start:start + 6]
		tag = list(range(width, width + len(source)))

		@qml.qnode(qml.device(device, wires=width + len(tag)))
		def circuit():
			_uniform(position)
			for wire, copy in zip(source, tag):
				qml.CNOT([wire, copy])
			operation(position, *args)
			return qml.probs(wires=[*tag, *position])

		probs = np.asarray(circuit()).reshape(2 ** len(tag), -1)
		indices = (indices << len(tag)) | probs[:, :pixels.size].argmax(axis=0)
	return pixels.ravel()[indices].reshape(pixels.shape)


def _scramble(image, permutation, inverse, device):
	pixels = _pixels(image)
	order = np.asarray(permutation)
	if (order.shape != (pixels.size,) or order.dtype.kind not in "iu"
			or not np.array_equal(np.sort(order), np.arange(pixels.size))):
		raise ValueError("permutation must list each flat pixel index exactly once.")
	return _apply(pixels, _permutation, (order,), inverse, device)


def scramble(image, permutation, *, device="default.qubit") -> np.ndarray:
	"""Reorder pixels by reversible swaps of basis addresses.

	Each cycle is compiled into exchanges using controlled X gates. Padded
	addresses remain fixed. The simulator reads the source indices and uses
	them to gather the original values without rounding. This demonstration
	is not cryptographically secure encryption.

	Args:
		image: Non-empty 2D grey image in [0, 1].
		permutation: Flat integer sequence in row-major gather order.
			Output pixel i receives input pixel permutation[i].
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Reordered image of the same shape and dtype.

	Example:
		>>> from hanai.operations import scramble
		>>> scramble([[0, 0.25], [0.5, 1]], [1, 3, 0, 2]).tolist()
		[[0.25, 1.0], [0.0, 0.5]]
	"""
	return _scramble(image, permutation, False, device)


def unscramble(image, permutation, *, device="default.qubit") -> np.ndarray:
	"""Undo :func:`scramble` by applying its adjoint circuit.

	This demonstration is not cryptographically secure encryption.

	Args:
		image: Scrambled 2D grey image in [0, 1].
		permutation: The same flat indices supplied to :func:`scramble`.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Restored image of the same shape and dtype.

	Example:
		>>> from hanai.operations import scramble, unscramble
		>>> order = [2, 0, 1]
		>>> unscramble(scramble([[0, 0.5, 1]], order), order).tolist()
		[[0.0, 0.5, 1.0]]
	"""
	return _scramble(image, permutation, True, device)


def _transform(image, key, inverse, device):
	pixels = _pixels(image)
	if any(side < 2 or side & (side - 1) for side in pixels.shape):
		raise ValueError("Both image sides must be powers of two and at least 2.")
	if not isinstance(key, (tuple, list)) or len(key) != 4:
		raise ValueError("Expected a key of (quarter_turns, mirror, rows, cols).")
	turns, mirror, rows, cols = key
	if type(mirror) is not bool or any(type(v) is not int for v in (turns, rows, cols)):
		raise ValueError("The mirror flag must be bool and the three other key entries integers.")
	if turns % 2 and pixels.shape[0] != pixels.shape[1]:
		raise ValueError("Odd quarter turns require a square image.")
	return _apply(pixels, _geometry, (pixels.shape[0].bit_length() - 1, key), inverse, device)


def geometric_encrypt(image, key=(0, True, 1, -1), *, device="default.qubit") -> np.ndarray:
	"""Apply a rotation, optional mirror and cyclic shifts to image addresses.

	This quantum image processing demonstration is not cryptographically
	secure encryption. All intensity values remain visible.

	Args:
		image: 2D grey image in [0, 1] with power-of-two sides of at least two.
		key: (Counterclockwise quarter turns, horizontal mirror flag, rows
			down, columns right). Odd quarter turns require a square image.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Permuted image with the original shape and dtype.

	Example:
		>>> from hanai.operations import geometric_encrypt
		>>> geometric_encrypt([[0, 0.25], [0.5, 1]], (1, False, 0, 0)).tolist()
		[[0.25, 1.0], [0.0, 0.5]]
	"""
	return _transform(image, key, False, device)


def geometric_decrypt(image, key=(0, True, 1, -1), *, device="default.qubit") -> np.ndarray:
	"""Undo :func:`geometric_encrypt` with its adjoint in reverse gate order.

	This quantum image processing demonstration is not cryptographically
	secure encryption. The supplied key is not authenticated.

	Args:
		image: Permuted grey image from :func:`geometric_encrypt`.
		key: Same (quarter turns, horizontal mirror flag, rows, columns) tuple.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Restored image of the same shape and dtype.

	Example:
		>>> from hanai.operations import geometric_encrypt, geometric_decrypt
		>>> marked = geometric_encrypt([[0, 0.25], [0.5, 1]])
		>>> geometric_decrypt(marked).tolist()
		[[0.0, 0.25], [0.5, 1.0]]
	"""
	return _transform(image, key, True, device)
