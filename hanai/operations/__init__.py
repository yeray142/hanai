"""Non-deep-learning quantum image operations.

Geometric transformations (flips, transpose, rotations, cyclic and full translation,
scaling by powers of two, and arbitrary rotation and zoom of QUALPI log-polar images)
acting on the position qubits; pixel-wise and colour operations (inversion, colour-qubit
shifts, channel swaps); Fourier, Hadamard and wavelet transforms; frequency-domain
filtering; and edge detection (QHED, QSobel, Laplacian, and fully quantum NEQR edge
detection with exact arithmetic and QPA thresholding). They act on images already
loaded with :mod:`hanai.encoders` or with amplitude encoding.
"""

from .registers import frqi_position_registers, neqr_position_registers
from .geometric import flip_horizontal, flip_vertical, transpose, rotate_90, rotate_180, rotate
from .translation import translate, translate_full
from .scaling import scale_up, scale_down
from .log_polar import qualpi_rotate, qualpi_scale
from .pixel import invert
from .colour import colour_transform, swap_channels
from .transforms import image_qft, hadamard_transform, haar_wavelet, d4_wavelet
from .filtering import low_pass, high_pass
from .convolution import convolve, qsobel, laplacian_edge_detection
from .denoising import quantum_median3, neqr_median_filter
from .edge_detection import decrement, qhed, frqi_edge_detection
from .neqr_edge_detection import (
	quantum_partition, neqr_edge_num_work_wires, neqr_edge_detector, neqr_edge_detection,
)

__all__ = [
	"quantum_median3", "neqr_median_filter",
	'frqi_position_registers', 'neqr_position_registers',
	'flip_horizontal', 'flip_vertical', 'transpose', 'rotate_90', 'rotate_180', 'rotate',
	'translate', 'translate_full', 'scale_up', 'scale_down',
	'qualpi_rotate', 'qualpi_scale',
	'invert', 'colour_transform', 'swap_channels',
	'image_qft', 'hadamard_transform', 'haar_wavelet', 'd4_wavelet',
	'low_pass', 'high_pass',
	'convolve', 'qsobel', 'laplacian_edge_detection',
	'decrement', 'qhed', 'frqi_edge_detection',
	'quantum_partition', 'neqr_edge_num_work_wires', 'neqr_edge_detector', 'neqr_edge_detection',
]
