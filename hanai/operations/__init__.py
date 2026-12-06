"""Non-deep-learning quantum image operations.

Geometric transformations (flips, transpose, rotations) implemented as permutations of the
position qubits, and Quantum Hadamard Edge Detection (QHED). They act on images already
loaded with :mod:`hanai.encoders` (FRQI or NEQR) or with amplitude encoding.
"""

from .registers import frqi_position_registers, neqr_position_registers
from .geometric import flip_horizontal, flip_vertical, transpose, rotate_90, rotate_180, rotate
from .edge_detection import decrement, qhed, frqi_edge_detection

__all__ = [
	'frqi_position_registers', 'neqr_position_registers',
	'flip_horizontal', 'flip_vertical', 'transpose', 'rotate_90', 'rotate_180', 'rotate',
	'decrement', 'qhed', 'frqi_edge_detection',
]
