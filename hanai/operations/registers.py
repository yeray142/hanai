"""Helpers that locate the row and column position registers of an encoded image."""

from typing import Sequence, Tuple


def _split(position_wires: Sequence, name: str) -> Tuple[list, list]:
	position_wires = list(position_wires)
	if len(position_wires) == 0 or len(position_wires) % 2 != 0:
		raise ValueError(
			f"{name} needs an even, non-zero number of position wires "
			f"(square 2^n x 2^n image), got {len(position_wires)}."
		)
	n = len(position_wires) // 2
	return position_wires[:n], position_wires[n:]


def frqi_position_registers(wires: Sequence) -> Tuple[list, list]:
	"""Return ``(row_wires, col_wires)`` for wires laid out as in :func:`hanai.encoders.frqi_embedding`.

	``wires[0]`` is the colour qubit. The remaining wires index the row-major flattened
	pixel, most significant bit first, so the first half holds the row and the second
	half the column.

	Args:
		wires: All the wires of an FRQI-encoded ``2^n x 2^n`` image, in encoder order.

	Returns:
		``(row_wires, col_wires)``, ``n`` wires each, most significant bit first.

	Raises:
		ValueError: If the position register cannot be split into two equal halves.

	Example:
		>>> from hanai.operations import frqi_position_registers
		>>> frqi_position_registers(range(5))
		([1, 2], [3, 4])
	"""
	return _split(list(wires)[1:], "FRQI")


def neqr_position_registers(wires: Sequence, intensity_qubits: int = 8) -> Tuple[list, list]:
	"""Return ``(row_wires, col_wires)`` for wires laid out as in :func:`hanai.encoders.neqr_embedding`.

	``wires[:intensity_qubits]`` hold the intensity. The rest is the big-endian, row-major
	position register, so its first half is the row and its second half the column.

	Args:
		wires: All the wires of an NEQR-encoded ``2^n x 2^n`` image, in encoder order.
		intensity_qubits: Size of the intensity register (the encoder's
			``intensity_bits``). Defaults to 8.

	Returns:
		``(row_wires, col_wires)``, ``n`` wires each, most significant bit first.

	Raises:
		ValueError: If the position register cannot be split into two equal halves.
	"""
	return _split(list(wires)[intensity_qubits:], "NEQR")

