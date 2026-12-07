"""Quantum Hadamard Edge Detection (QHED).

Implements the QHED scheme of Yao et al., "Quantum Image Processing and Its Application to
Edge Detection: Theory and Experiment", Phys. Rev. X 7, 031041 (2017), in its
single-ancilla form: the ancilla is put in ``|+>`` as the least significant bit of a
position register, the combined register is decremented by one (a cyclic amplitude
permutation), and a final Hadamard on the ancilla leaves, on the ``ancilla = 1`` branch,
amplitudes proportional to ``c_k - c_{k+1}`` for neighbouring pixels along that register.

Because only position registers are touched, the circuit applies unchanged to FRQI
states (post-select the colour qubit on ``|1>``, whose amplitudes are ``sin(pi x / 2) / sqrt(N)``)
and to amplitude-encoded images.
"""

from typing import Sequence

import numpy as np
import pennylane as qml
import torch

from hanai.encoders import frqi_embedding

from .registers import frqi_position_registers


def decrement(wires: Sequence):
	"""Cyclic decrement ``|k> -> |k - 1 mod 2^m>`` of the register ``wires``.

	Bit ``i`` flips exactly when every less significant bit is 0, so the circuit is one
	(multi-)controlled X per qubit, conditioned on zeros, applied from the most
	significant bit down to the least significant one. :func:`qhed` uses it to pair
	every position with its neighbour.

	Args:
		wires: The ``m`` wires of the register, most significant bit first.
	"""
	wires = list(wires)
	for i in range(len(wires) - 1):
		lower = wires[i + 1:]
		qml.MultiControlledX(wires=[*lower, wires[i]], control_values=[0] * len(lower))
	qml.PauliX(wires=wires[-1])


def qhed(position_wires: Sequence, ancilla):
	"""Apply single-ancilla QHED along the axis indexed by ``position_wires``.

	A Hadamard on the ancilla, a cyclic :func:`decrement` of the register extended by
	the ancilla as its least significant bit, and a second Hadamard. Afterwards, on the
	``ancilla = 1`` branch, the amplitude at position ``k`` is
	``(c_k - c_{k+1 mod N}) / 2``, where ``c_k`` are the amplitudes before the call;
	the last position wraps around.

	Args:
		position_wires: The register whose neighbouring values are differenced: the
			column register for horizontal gradients (vertical edges), the row register
			for vertical gradients. Get it from
			:func:`~hanai.operations.frqi_position_registers` or
			:func:`~hanai.operations.neqr_position_registers`.
		ancilla: A fresh wire in ``|0>``, not part of the image.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.operations import qhed
		>>> @qml.qnode(qml.device("default.qubit", wires=3))
		... def circuit():
		...     qml.AmplitudeEmbedding([0, 0, 1, 1], wires=[0, 1], normalize=True)
		...     qhed([0, 1], ancilla=2)
		...     return qml.probs(wires=[2, 0, 1])
		>>> np.round(circuit()[4:], 3)   # ancilla = 1: |c_k - c_{k+1}|^2 / 4
		array([0.   , 0.125, 0.   , 0.125])
	"""
	qml.Hadamard(wires=ancilla)
	decrement([*position_wires, ancilla])
	qml.Hadamard(wires=ancilla)


def frqi_edge_detection(image: torch.Tensor, direction: str = "both", wrap: bool = False) -> np.ndarray:
	"""Detect edges in a square grey-scale image with FRQI encoding and QHED.

	Encodes the image with :class:`~hanai.encoders.FRQIEncoder`, applies :func:`qhed`
	to the column or row register, simulates the circuit exactly on
	``default.qubit`` and reconstructs the gradient magnitude from the outcome
	probabilities of ``colour = 1, ancilla = 1``.

	Args:
		image: Square ``(2^n, 2^n)`` tensor with values in ``[0, 1]``.
		direction: ``"horizontal"`` (differences along x, finds vertical edges),
			``"vertical"`` (differences along y) or ``"both"`` (maximum of the two).
		wrap: Keep the cyclic difference between the last and first pixel of each
			line. By default that boundary column or row is set to 0.

	Returns:
		``|s(y, x) - s(y, x+1)|`` (or the vertical analogue), same shape as ``image``,
		where ``s = sin(pi * I / 2)`` is the colour-qubit amplitude FRQI stores for each
		pixel. ``s`` is monotone in ``I`` and equals it at 0 and 1, so a step between
		black and white gives an edge strength of exactly 1.

	Raises:
		ValueError: If ``direction`` is unknown or the image is not square with a
			power-of-two side of at least 2.

	Example:
		>>> import torch
		>>> from hanai.operations import frqi_edge_detection
		>>> image = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
		>>> frqi_edge_detection(image, direction="horizontal").round(6)
		array([[1., 0.],
		       [1., 0.]])
	"""
	if direction not in ("horizontal", "vertical", "both"):
		raise ValueError(f"direction must be 'horizontal', 'vertical' or 'both', got {direction!r}")
	if direction == "both":
		return np.maximum(
			frqi_edge_detection(image, "horizontal", wrap),
			frqi_edge_detection(image, "vertical", wrap),
		)

	side = image.shape[-1]
	if image.dim() != 2 or image.shape[0] != side or side < 2 or side & (side - 1):
		raise ValueError(f"image must be square with a power-of-two side >= 2, got {tuple(image.shape)}")
	n = int(np.log2(side))
	num_pixels = side * side

	wires = list(range(1 + 2 * n))
	ancilla = len(wires)
	rows, cols = frqi_position_registers(wires)
	axis_wires = cols if direction == "horizontal" else rows

	dev = qml.device("default.qubit", wires=len(wires) + 1)

	@qml.qnode(dev)
	def circuit():
		frqi_embedding(image, wires)
		qhed(axis_wires, ancilla)
		return qml.probs(wires=[wires[0], ancilla, *rows, *cols])

	probs = np.asarray(circuit()).reshape(2, 2, side, side)
	# Amplitude on |colour=1, ancilla=1, pos> is (s_k - s_{k+1}) / (2 sqrt(N)), s = sin(pi x / 2).
	edges = np.sqrt(np.clip(4 * num_pixels * probs[1, 1], 0.0, None))
	if not wrap:
		if direction == "horizontal":
			edges[:, -1] = 0.0
		else:
			edges[-1, :] = 0.0
	return edges
