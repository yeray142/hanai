"""Binary NEQR morphology with periodic borders.

Adapted from S. Yuan et al., Quantum Inf. Process. 14(5), 1625–1645 (2015),
DOI 10.1007/s11128-014-0862-3. Shifted NEQR lookup tables share an address
register. Hanai compiles the cyclic shifts into the tables and uses reversible
AND and OR gates to evaluate the neighbourhood.
"""

from collections.abc import Sequence

import numpy as np
import pennylane as qml

from ._analysis import _image, _position, _read_flags, _uniform
from .neqr_edge_detection import _load


def _reduce(inputs, output, dilate):
	wires = [*inputs, output]
	if len(wires) < 2 or len(set(wires)) != len(wires):
		raise ValueError("Provide at least one input and use distinct wires.")
	qml.MultiControlledX(wires, control_values=[int(not dilate)] * len(inputs))
	if dilate:
		qml.PauliX(output)
	return output


def binary_erode(input_wires: Sequence, output):
	"""XOR the AND of a binary neighbourhood into a target wire.

	Args:
		input_wires: One wire per included pixel, left unchanged.
		output: Distinct target wire. Initialise to zero for the eroded bit.

	Returns:
		The output wire.

	Example:
		>>> from hanai.operations import binary_erode
		>>> from hanai.resources import circuit_resources
		>>> circuit_resources(binary_erode, [0, 1], 2).num_wires
		3
	"""
	return _reduce(input_wires, output, False)


def binary_dilate(input_wires: Sequence, output):
	"""XOR the OR of a binary neighbourhood into a target wire.

	Args:
		input_wires: One wire per included pixel, left unchanged.
		output: Distinct target wire. Initialise to zero for the dilated bit.

	Returns:
		The output wire.

	Example:
		>>> from hanai.operations import binary_dilate
		>>> from hanai.resources import circuit_resources
		>>> circuit_resources(binary_dilate, ["a", "b"], "out").num_wires
		3
	"""
	return _reduce(input_wires, output, True)


def _morphology(image, structure, operation, device):
	pixels = _image(image, binary=True).astype(int)
	if structure is None:
		structure = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
	mask = _image(structure, binary=True)
	if not mask.any() or any(side % 2 == 0 for side in mask.shape):
		raise ValueError("structure must have odd sides and at least one active pixel.")
	offsets = np.argwhere(mask) - np.array(mask.shape) // 2
	# Erosion samples p + offset, dilation samples p - offset.
	if operation is binary_erode:
		offsets = -offsets
	# Bound the number of simultaneous neighbourhood wires for large masks.
	results = []
	for start in range(0, len(offsets), 9):
		group = offsets[start:start + 9]
		output = len(group)
		position = _position(pixels.size, output + 1)

		@qml.qnode(qml.device(device, wires=position[-1] + 1))
		def circuit():
			_uniform(position)
			for wire, offset in enumerate(group):
				_load(np.roll(pixels, offset, axis=(0, 1)), position, [wire])
			operation(range(output), output)
			return qml.probs(wires=[output, *position])

		results.append(_read_flags(circuit(), pixels.shape))
	return (np.all if operation is binary_erode else np.any)(results, axis=0)


def neqr_erosion(image, structure=None, *, device="default.qubit") -> np.ndarray:
	"""Erode a binary image with wrap-around on both axes.

	For every active offset d, the pixel at p + d must be set. Footprints with
	more than nine active cells use groups of nine with a classical final AND.

	Args:
		image: Non-empty 2D array of zeros and ones.
		structure: Odd-sized binary footprint centred on the pixel. Defaults
			to the five-pixel cross.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Boolean mask of the input shape.

	Example:
		>>> from hanai.operations import neqr_erosion
		>>> neqr_erosion([[1, 0, 1]], [[1, 1, 0]]).tolist()
		[[True, False, False]]
	"""
	return _morphology(image, structure, binary_erode, device)


def neqr_dilation(image, structure=None, *, device="default.qubit") -> np.ndarray:
	"""Dilate a binary image with wrap-around on both axes.

	At least one pixel at p - d must be set for an active offset d. Footprints
	with more than nine active cells use groups of nine with a classical final OR.

	Args:
		image: Non-empty 2D array of zeros and ones.
		structure: Odd-sized binary footprint centred on the pixel. Defaults
			to the five-pixel cross.
		device: PennyLane simulator with analytic probabilities.

	Returns:
		Boolean mask of the input shape.

	Example:
		>>> from hanai.operations import neqr_dilation
		>>> neqr_dilation([[1, 0, 0, 0]]).tolist()
		[[True, True, False, True]]
	"""
	return _morphology(image, structure, binary_dilate, device)
