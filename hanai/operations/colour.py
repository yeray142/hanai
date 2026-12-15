"""Colour-qubit transforms and channel operations for FRQI, MCQI and NCQI images.

FRQI and MCQI store every pixel (and every channel of a pixel, for MCQI) as an angle
``theta = (pi/2) x`` on one colour qubit. A ``RY`` rotation of that qubit shifts every
angle at once, and a rotation controlled on the MCQI channel register shifts a single
channel (Le et al., 2011; Sun et al., 2013). The channel register itself, or the NCQI
channel registers, can be permuted to swap channels.
"""

from typing import Sequence

import numpy as np
import pennylane as qml


def _bits(value: int, width: int) -> list:
	return [(value >> (width - 1 - i)) & 1 for i in range(width)]


def colour_transform(colour_wire, shift, channel_wires: Sequence = ()):
	"""Add ``shift`` to every pixel of an FRQI or MCQI image by rotating its colour qubit.

	The colour qubit holds ``theta = (pi/2) x``, so ``RY(pi * shift)`` maps every pixel
	``x`` to ``x + shift`` (a brightness change). Values stay meaningful while
	``x + shift`` lies in ``[0, 1]``: past either end the angle folds back, so the
	decoded value is ``|x + shift|`` below 0 and ``2 - (x + shift)`` above 1.

	For MCQI, pass the channel register as ``channel_wires`` and one shift per channel
	(a sequence): each channel's rotation is controlled on its channel index, so you can
	brighten red and darken blue in one call. A scalar ``shift`` with a channel register
	shifts every channel with a single uncontrolled rotation.

	Args:
		colour_wire: The colour qubit (``wires[0]`` of FRQI and MCQI).
		shift: The change in pixel value, or one change per channel for MCQI. A
			trainable scalar keeps its gradient.
		channel_wires: The MCQI channel register (``wires[1:1 + c]``), needed only for
			per-channel shifts.

	Raises:
		ValueError: If there are more shifts than the channel register can index, or
			per-channel shifts are given without a channel register.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import FRQIEncoder
		>>> from hanai.operations import colour_transform
		>>> image = np.array([[0.0, 0.25], [0.5, 0.75]])
		>>> encoder = FRQIEncoder()
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(image, [0, 1, 2])
		...     colour_transform(0, 0.25)
		...     return encoder.measure([0, 1, 2])
		>>> np.allclose(encoder.decode(circuit(), image.shape), image + 0.25)
		True
	"""
	if np.ndim(shift) == 0:
		qml.RY(np.pi * shift, wires=colour_wire)
		return
	channel_wires = list(channel_wires)
	shifts = list(shift)
	if not channel_wires:
		raise ValueError("Per-channel shifts need the MCQI channel register (channel_wires).")
	if len(shifts) > 2 ** len(channel_wires):
		raise ValueError(
			f"{len(shifts)} shifts but a {len(channel_wires)}-qubit channel register "
			f"indexes only {2 ** len(channel_wires)} channels."
		)
	for j, s in enumerate(shifts):
		qml.ctrl(
			qml.RY(np.pi * s, wires=colour_wire),
			control=channel_wires,
			control_values=_bits(j, len(channel_wires)),
		)


def swap_channels(channel_wires: Sequence, permutation: Sequence[int]):
	"""Reorder the colour channels: output channel ``i`` is input channel ``permutation[i]``.

	The result matches ``image[permutation]`` for a channel-first image. Two layouts are
	accepted:

	- MCQI: ``channel_wires`` is the channel register (``wires[1:1 + c]``). The channel
	  index basis states are permuted with one ``QubitUnitary`` on that register (two
	  qubits for RGB or RGBA). ``permutation`` may be shorter than ``2^c``; the unused
	  slots stay where they are.
	- NCQI: ``channel_wires`` is a list of per-channel registers
	  (``[wires[:q], wires[q:2q], ...]``). The registers are swapped wire by wire, with
	  only ``SWAP`` gates.

	Args:
		channel_wires: The MCQI channel register, or the NCQI channel registers.
		permutation: A permutation of ``range(C)``, for example ``[2, 1, 0]`` for RGB to
			BGR.

	Raises:
		ValueError: If ``permutation`` is not a permutation, does not fit the register,
			or the NCQI registers differ in size.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import MCQIEncoder
		>>> from hanai.operations import swap_channels
		>>> image = np.random.default_rng(0).random((3, 2, 2))
		>>> encoder = MCQIEncoder()
		>>> wires = list(range(encoder.num_wires(image.shape)))  # colour, 2 channel, 2 position
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(image, wires)
		...     swap_channels(wires[1:3], [2, 1, 0])  # RGB -> BGR
		...     return encoder.measure(wires)
		>>> np.allclose(encoder.decode(circuit(), image.shape), image[[2, 1, 0]])
		True
	"""
	perm = [int(p) for p in permutation]
	if sorted(perm) != list(range(len(perm))):
		raise ValueError(f"{list(permutation)} is not a permutation of range({len(perm)}).")
	channel_wires = list(channel_wires)
	if channel_wires and isinstance(channel_wires[0], (list, tuple, qml.wires.Wires)):
		_swap_registers([list(r) for r in channel_wires], perm)
		return
	size = 2 ** len(channel_wires)
	if len(perm) > size:
		raise ValueError(
			f"A {len(channel_wires)}-qubit channel register holds {size} channels, "
			f"not {len(perm)}."
		)
	full = perm + list(range(len(perm), size))
	if full == list(range(size)):
		return
	matrix = np.zeros((size, size))
	for i, p in enumerate(full):
		matrix[i, p] = 1.0  # |p> -> |i>
	qml.QubitUnitary(matrix, wires=channel_wires)


def _swap_registers(registers: list, perm: list):
	if len(registers) != len(perm):
		raise ValueError(f"{len(registers)} channel registers but a permutation of {len(perm)}.")
	if len({len(r) for r in registers}) != 1:
		raise ValueError("NCQI channel registers must all have the same number of qubits.")
	holder = list(range(len(perm)))  # holder[slot] = input channel stored in that slot
	for target, source in enumerate(perm):
		slot = holder.index(source)
		if slot != target:
			for a, b in zip(registers[target], registers[slot]):
				qml.SWAP(wires=[a, b])
			holder[target], holder[slot] = holder[slot], holder[target]
