"""Quantum encoders for image data.

Every encoder implements :class:`~hanai.encoders.base.ImageEncoder`: ``num_wires``,
``__call__(image, wires)`` to queue the gates, ``measure(wires)`` and ``decode``.
The lowercase ``*_embedding`` functions are one-line functional shortcuts, and
:func:`state_to_image` decodes an image from a simulator's statevector.
FRQI, NEQR and amplitude (QPIE) encoders can also prepare a low-rank Schmidt
approximation of their state (``rank=`` or ``fidelity=``, see
:func:`low_rank_approximation`), with far shallower circuits. :class:`QUALPIEncoder`
stores log-polar images (see :func:`log_polar_sample`), where rotations and zooms are
shifts of one register.
"""

from .base import ImageEncoder
from .angle_embedding import AngleEncoder, angle_embedding
from .amplitude_embedding import AmplitudeEncoder, amplitude_embedding
from .frqi_embedding import FRQIEncoder, frqi_embedding
from .neqr_embedding import NEQREncoder, neqr_embedding
from .brqi_embedding import BRQIEncoder, brqi_embedding
from .gqir_embedding import GQIREncoder, gqir_embedding
from .real_ket_embedding import RealKetEncoder, real_ket_embedding
from .qualpi_embedding import (
	QUALPIEncoder, qualpi_embedding, log_polar_grid, log_polar_sample, log_polar_to_cartesian,
)
from .qubit_lattice_embedding import QubitLatticeEncoder, qubit_lattice_embedding
from .mcqi_embedding import MCQIEncoder, mcqi_embedding
from .ncqi_embedding import NCQIEncoder, ncqi_embedding
from .qsmc_embedding import QSMCEncoder, qsmc_embedding
from .readout import state_to_image
from .low_rank import LowRankApproximation, low_rank_approximation, low_rank_state_preparation

__all__ = [
	"ImageEncoder",
	"AngleEncoder", "angle_embedding",
	"AmplitudeEncoder", "amplitude_embedding",
	"FRQIEncoder", "frqi_embedding",
	"NEQREncoder", "neqr_embedding",
	"BRQIEncoder", "brqi_embedding",
	"GQIREncoder", "gqir_embedding",
	"RealKetEncoder", "real_ket_embedding",
	"QUALPIEncoder", "qualpi_embedding",
	"log_polar_grid", "log_polar_sample", "log_polar_to_cartesian",
	"QubitLatticeEncoder", "qubit_lattice_embedding",
	"MCQIEncoder", "mcqi_embedding",
	"NCQIEncoder", "ncqi_embedding",
	"QSMCEncoder", "qsmc_embedding",
	"state_to_image",
	"LowRankApproximation", "low_rank_approximation", "low_rank_state_preparation",
]
