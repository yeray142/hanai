"""Quantum encoders for image data.

Every encoder implements :class:`~hanai.encoders.base.ImageEncoder`: ``num_wires``,
``__call__(image, wires)`` to queue the gates, ``measure(wires)`` and ``decode``.
The lowercase ``*_embedding`` functions are one-line functional shortcuts.
"""

from .base import ImageEncoder
from .angle_embedding import AngleEncoder, angle_embedding
from .amplitude_embedding import AmplitudeEncoder, amplitude_embedding
from .frqi_embedding import FRQIEncoder, frqi_embedding
from .neqr_embedding import NEQREncoder, neqr_embedding
from .mcqi_embedding import MCQIEncoder, mcqi_embedding
from .ncqi_embedding import NCQIEncoder, ncqi_embedding
from .qsmc_embedding import QSMCEncoder, qsmc_embedding

__all__ = [
	"ImageEncoder",
	"AngleEncoder", "angle_embedding",
	"AmplitudeEncoder", "amplitude_embedding",
	"FRQIEncoder", "frqi_embedding",
	"NEQREncoder", "neqr_embedding",
	"MCQIEncoder", "mcqi_embedding",
	"NCQIEncoder", "ncqi_embedding",
	"QSMCEncoder", "qsmc_embedding",
]
