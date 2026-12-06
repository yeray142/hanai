"""Non-deep-learning quantum image operations.

Geometric transformations (flips, transpose, rotations, cyclic translation) acting on the
position qubits, pixel-wise operations (inversion), and Quantum Hadamard Edge Detection
(QHED). They act on images already loaded with :mod:`hanai.encoders` (FRQI or NEQR) or with amplitude encoding.
"""

from .registers import frqi_position_registers, neqr_position_registers
from .geometric import flip_horizontal, flip_vertical, transpose, rotate_90, rotate_180, rotate
from .translation import translate
from .pixel import invert
from .edge_detection import decrement, qhed, frqi_edge_detection

__all__ = [
	'frqi_position_registers', 'neqr_position_registers',
	'flip_horizontal', 'flip_vertical', 'transpose', 'rotate_90', 'rotate_180', 'rotate',
	'translate', 'invert',
	'decrement', 'qhed', 'frqi_edge_detection',
]
