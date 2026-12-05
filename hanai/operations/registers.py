"""Helpers that locate the row and column position registers of an encoded image."""

import math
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
	"""
	return _split(list(wires)[1:], "FRQI")


def neqr_position_registers(wires: Sequence, intensity_qubits: int = 8) -> Tuple[list, list]:
	"""Return ``(row_wires, col_wires)`` for wires laid out as in :func:`hanai.encoders.neqr_embedding`.

	``wires[:8]`` hold the intensity. ``neqr_embedding`` writes the column index ``j`` on the
	next ``n`` wires and the row index ``i`` on the last ``n`` wires (both MSB first).
	"""
	col, row = _split(list(wires)[intensity_qubits:], "NEQR")
	return row, col


def image_side(num_position_wires: int) -> int:
	"""Side length of the square image addressed by ``num_position_wires`` qubits."""
	return int(math.sqrt(2 ** num_position_wires))
