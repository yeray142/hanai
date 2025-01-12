import math
from typing import Tuple, Union

import numpy as np
import torch

import pennylane as qml


def neqr_embedding(image: torch.Tensor, wires: Union[Tuple, list]):
	""" Encodes an image into a quantum state using the NEQR embedding.

	Parameters
	----------
	image : torch.Tensor
		A 2 or 3-dimensional PyTorch tensor of shape (C, H, W) or (H, W) representing the image to be embedded.
	wires : Union[Tuple[int], list[int]]
		A tuple or list of qubit indices. The first qubit is the target qubit, and the remaining qubits are used for position encoding.

	Returns
	-------
	None
	"""
	# Calculate the required parameters
	image_size = image.shape[0]
	n = int(math.log2(image_size))
	q = 8

	# Verify wire count
	required_qubits = 2*n + q
	if len(wires) != required_qubits:
		raise ValueError(f"Need {required_qubits} wires, but got {len(wires)}.")

	# Apply Hadamard gates to position qubits
	for i in range(q, q + 2*n):
		qml.Hadamard(wires=wires[i])

	# For each pixel position
	for i in range(image_size):
		for j in range(image_size):
			# Convert positions to binary
			pos_x = format(i, f'0{n}b')
			pos_y = format(j, f'0{n}b')
			# Convert intensity to 8-bit binary
			intensity = format(int(image[i, j] * 255), '08b')

			# Position encoding for y-coordinate
			for k in range(n):
				if pos_y[k] == '0':
					qml.PauliX(wires=wires[q + k])

			# Position encoding for x-coordinate
			for k in range(n):
				if pos_x[k] == '0':
					qml.PauliX(wires=wires[q + n + k])

			# Intensity encoding
			control_wires = []
			for k in range(2 * n):
				control_wires.append(q + k)

			intensity = intensity[::-1]
			for k in range(q):
				if intensity[k] != '0':
					qml.MultiControlledX(wires=(*control_wires, wires[k]))

			# Uncompute position encoding
			for k in range(n):
				if pos_y[k] == '0':
					qml.PauliX(wires=wires[q + k])
			for k in range(n):
				if pos_x[k] == '0':
					qml.PauliX(wires=wires[q + n + k])
