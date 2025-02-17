import torch

import numpy as np
import pennylane as qml

from typing import Union, Tuple


def frqi_embedding(image: torch.Tensor, wires: Union[Tuple, list]):
	"""Embeds an image into a quantum circuit using the Flexible Representation of Quantum Images (FRQI) encoding.

    This function takes an image represented as a PyTorch tensor and embeds it into a quantum circuit
    using the FRQI encoding scheme. The image is encoded into the amplitudes of a quantum state,
    where each pixel's intensity is represented by a rotation angle.

    Parameters
    ----------
    image : torch.Tensor
        A 2 or 3-dimensional PyTorch tensor of shape (C, H, W) or (H, W) representing the image
        to be embedded. The tensor should contain pixel intensity values normalized between 0 and 1.
    wires : Union[Tuple[int], list[int]]
        A tuple or list of qubit indices. The first qubit is the target qubit, and the remaining
        qubits are used for position encoding.

    Returns
    -------
    None
        This function modifies the quantum circuit in-place and does not return a value.

    Raises
    ------
    AssertionError
        If the input image is not a PyTorch tensor or if its values are not normalized between 0 and 1.
    """
	assert isinstance(image, torch.Tensor), "Input image must be a PyTorch tensor"
	assert image.min() >= 0 and image.max() <= 1, "Input image values must be normalized between 0 and 1"

	position_wires = wires[1:]
	target_wire = wires[0]
	num_position_qubits = len(position_wires)

	# Initial Hadamard gates for superposition
	for wire in position_wires:
		qml.Hadamard(wire)

	# Process each angle in the image
	angles = np.arcsin(image.flatten().numpy())
	for idx, angle in enumerate(angles):
		# Convert current and next indices to binary
		current_state = format(idx - 1, f'0{num_position_qubits}b') if idx > 0 else '0' * num_position_qubits
		next_state = format(idx, f'0{num_position_qubits}b')

		# Apply X gates to change states
		if idx > 0:
			changes = []
			for i, (curr, next_) in enumerate(zip(current_state, next_state)):
				if curr != next_:
					changes.append(i)

			for qubit_idx in changes:
				qml.PauliX(position_wires[np.abs(qubit_idx)])

		# Create multi-controlled RY operation
		controlled_ry = qml.ctrl(qml.RY, control=position_wires)
		controlled_ry(2 * angle, wires=target_wire)
