"""QUALPI: quantum images in log-polar coordinates (Zhang, Lu, Gao and Xu, 2013).

A QUALPI image is a grey-scale image sampled on a log-polar grid around its centre and
stored like NEQR: a ``q``-qubit intensity register, an ``m``-qubit log-radius register
``|rho>`` and an ``n``-qubit angle register ``|theta>``. In these coordinates a rotation
about the centre is a cyclic shift of ``|theta>`` and a zoom is a shift of ``|rho>``,
so both take a single adder (:func:`hanai.operations.qualpi_rotate` and
:func:`hanai.operations.qualpi_scale`) for any angle or factor on the grid.

The classical part, resampling a Cartesian image onto the grid and back, is done by
:func:`log_polar_sample` and :func:`log_polar_to_cartesian`.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml

from .base import ImageShape
from .gqir_embedding import GQIREncoder


def _is_power_of_two(n: int) -> bool:
	return n >= 1 and not n & (n - 1)


def log_polar_grid(
	image_shape: ImageShape,
	radii: int,
	angles: int,
	min_radius: float = 1.0,
	max_radius: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
	"""Radii and angles of the log-polar sampling grid used by QUALPI.

	Radius ``i`` is ``min_radius * (max_radius / min_radius) ** (i / (radii - 1))``
	(geometric spacing, so one step of ``|rho>`` scales by the constant ratio
	``r[1] / r[0]``), and angle ``j`` is ``2 pi j / angles``, counter-clockwise from the
	positive ``x`` axis (to the right of the centre, with ``y`` pointing up).

	Args:
		image_shape: ``(H, W)`` of the Cartesian image.
		radii: Number of radii (rows of the log-polar image).
		angles: Number of angles (columns of the log-polar image).
		min_radius: Innermost radius, in pixels. Defaults to 1.
		max_radius: Outermost radius, in pixels. Defaults to ``min(H, W) / 2``.

	Returns:
		``(r, theta)``: arrays of length ``radii`` and ``angles``.

	Raises:
		ValueError: If the sizes or radii are not positive, or ``max_radius`` is not
			larger than ``min_radius`` when there is more than one radius.
	"""
	height, width = (int(d) for d in image_shape)
	if radii < 1 or angles < 1:
		raise ValueError("radii and angles must be positive.")
	if max_radius is None:
		max_radius = min(height, width) / 2
	if min_radius <= 0 or max_radius <= 0:
		raise ValueError("min_radius and max_radius must be positive.")
	if radii == 1:
		r = np.array([float(min_radius)])
	else:
		if max_radius <= min_radius:
			raise ValueError("max_radius must be larger than min_radius.")
		r = min_radius * (max_radius / min_radius) ** (np.arange(radii) / (radii - 1))
	theta = 2 * np.pi * np.arange(angles) / angles
	return r, theta


def log_polar_sample(
	image: Any,
	radii: int,
	angles: int,
	min_radius: float = 1.0,
	max_radius: Optional[float] = None,
) -> np.ndarray:
	"""Resample a Cartesian ``(H, W)`` image onto a log-polar grid around its centre.

	Each grid point of :func:`log_polar_grid` takes the value of the nearest pixel
	(ties are rounded away from the centre, and points that fall outside the image are
	clipped to its border). On an odd-sized image the centre is a pixel, so a quarter
	turn of the image (``np.rot90``) is exactly a cyclic shift of the angles by
	``angles / 4`` when ``angles`` is a multiple of 4; on even-sized images the
	samples on the axes fall between pixels and the match is approximate. Row ``i`` of the
	result is radius ``i`` and column ``j`` is angle ``j``, so it is the image that
	:class:`QUALPIEncoder` encodes.

	Args:
		image: Grey-scale image of shape ``(H, W)``.
		radii: Number of radii, the rows of the result.
		angles: Number of angles, the columns of the result.
		min_radius: Innermost radius, in pixels. Defaults to 1.
		max_radius: Outermost radius, in pixels. Defaults to ``min(H, W) / 2``.

	Returns:
		The log-polar image, of shape ``(radii, angles)``.

	Example:
		>>> import numpy as np
		>>> from hanai.encoders import log_polar_sample
		>>> image = np.zeros((7, 7)); image[:3] = 1.0  # top three rows white
		>>> log_polar_sample(image, radii=2, angles=4)  # right, up, left, down
		array([[0., 1., 0., 0.],
		       [0., 1., 0., 0.]])
	"""
	image = np.asarray(qml.math.to_numpy(image), dtype=float)
	if image.ndim != 2:
		raise ValueError(f"log_polar_sample needs a 2-D image, got shape {image.shape}.")
	height, width = image.shape
	r, theta = log_polar_grid(image.shape, radii, angles, min_radius, max_radius)
	cy, cx = (height - 1) / 2, (width - 1) / 2
	rows = _round_from_centre(cy, -np.outer(r, np.sin(theta))).clip(0, height - 1)
	cols = _round_from_centre(cx, np.outer(r, np.cos(theta))).clip(0, width - 1)
	return image[rows, cols]


def _round_from_centre(centre: float, offset: np.ndarray) -> np.ndarray:
	"""Nearest pixel index to ``centre + offset``, with ties rounded away from the centre.

	Rounding symmetrically about the centre makes the sampling commute with the
	image's own symmetries (flips and quarter turns). Offsets are snapped to 1e-9 so
	that ``cos(pi / 2)`` counts as 0.
	"""
	offset = np.round(offset, 9)
	up = np.floor(centre + offset + 0.5)
	down = np.ceil(centre + offset - 0.5)
	return np.where(offset >= 0, up, down).astype(int)


def log_polar_to_cartesian(
	log_polar: Any,
	image_shape: ImageShape,
	min_radius: float = 1.0,
	max_radius: Optional[float] = None,
	fill: float = 0.0,
) -> np.ndarray:
	"""Map a log-polar image back onto a Cartesian ``(H, W)`` grid.

	The inverse of :func:`log_polar_sample` (with the same radii arguments), by nearest
	neighbour on ``(log r, theta)``. Pixels inside ``min_radius`` take the innermost
	ring, and pixels beyond ``max_radius`` (plus half a radial step) take ``fill``.
	The mapping is lossy, as the log-polar grid is sparse far from the centre.

	Args:
		log_polar: Image of shape ``(radii, angles)``.
		image_shape: ``(H, W)`` of the Cartesian result.
		min_radius: Innermost radius, as given to :func:`log_polar_sample`.
		max_radius: Outermost radius, as given to :func:`log_polar_sample`.
		fill: Value of the pixels outside the outermost radius.

	Returns:
		The Cartesian image, of shape ``image_shape``.
	"""
	log_polar = np.asarray(qml.math.to_numpy(log_polar), dtype=float)
	if log_polar.ndim != 2:
		raise ValueError(f"log_polar must be 2-D (radii, angles), got shape {log_polar.shape}.")
	radii, angles = log_polar.shape
	height, width = (int(d) for d in image_shape)
	r_grid, _ = log_polar_grid((height, width), radii, angles, min_radius, max_radius)
	cy, cx = (height - 1) / 2, (width - 1) / 2
	y = cy - np.arange(height)[:, None]
	x = np.arange(width)[None, :] - cx
	r = np.hypot(x, y)
	theta = np.mod(np.arctan2(y, x), 2 * np.pi)
	j = np.mod(np.rint(theta * angles / (2 * np.pi)).astype(int), angles)
	if radii == 1:
		i = np.zeros_like(j)
		outside = r > r_grid[0] + 0.5
	else:
		ratio = math.log(r_grid[-1] / r_grid[0])
		position = (radii - 1) * np.log(np.maximum(r, r_grid[0]) / r_grid[0]) / ratio
		i = np.rint(position).astype(int)
		outside = i > radii - 1
		i = i.clip(0, radii - 1)
	out = log_polar[i, j]
	out[outside] = fill
	return out


class QUALPIEncoder(GQIREncoder):
	"""Encode a log-polar image as QUALPI (Zhang, Lu, Gao and Xu, 2013).

	For a log-polar image ``g`` with ``2^m`` radii and ``2^n`` angles (from
	:func:`log_polar_sample`), the prepared state is

	.. math::

		|I\\rangle = \\frac{1}{\\sqrt{2^{m+n}}} \\sum_{\\rho=0}^{2^m-1}
		\\sum_{\\theta=0}^{2^n-1} |g(\\rho, \\theta)\\rangle |\\rho\\rangle |\\theta\\rangle,

	with ``g`` quantised to ``q`` bits as in NEQR. The circuit is the same as
	:class:`GQIREncoder` on the ``(radii, angles)`` image; what QUALPI adds is the
	meaning of the registers: a rotation about the image centre by ``2 pi k / 2^n`` is
	a cyclic shift of ``|theta>`` by ``k`` (:func:`hanai.operations.qualpi_rotate`), and
	a zoom by the grid's radial ratio is a shift of ``|rho>``
	(:func:`hanai.operations.qualpi_scale`).

	The encoder takes the log-polar image itself, of shape ``(2^m, 2^n)``, so the round
	trip is exact; sample a Cartesian image first with :func:`log_polar_sample` and map
	the decoded result back with :func:`log_polar_to_cartesian`.

	Wire layout: ``wires[:q]`` is the intensity register (most significant bit first),
	then the ``m`` radius wires and the ``n`` angle wires, both big-endian.
	:meth:`registers` splits a wire list into ``(intensity, rho, theta)``.

	Args:
		intensity_bits: Number of qubits ``q`` in the intensity register. Defaults to 8.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import QUALPIEncoder
		>>> log_polar = np.array([[0.0, 1/3, 2/3, 1.0], [1.0, 2/3, 1/3, 0.0]])
		>>> encoder = QUALPIEncoder(intensity_bits=2)
		>>> wires = list(range(encoder.num_wires(log_polar.shape)))
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(log_polar, wires)
		...     return encoder.measure(wires)
		>>> np.allclose(encoder.decode(circuit(), log_polar.shape), log_polar)
		True
	"""

	@staticmethod
	def _check_shape(image_shape: ImageShape) -> Tuple[int, int]:
		shape = tuple(int(d) for d in image_shape)
		if len(shape) != 2 or not all(_is_power_of_two(d) for d in shape):
			raise ValueError(
				"QUALPIEncoder needs a log-polar image of shape (2^m radii, 2^n angles), "
				f"got {shape}. Resample a Cartesian image with log_polar_sample first."
			)
		return shape

	def num_wires(self, image_shape: ImageShape) -> int:
		"""Intensity qubits plus ``m`` radius and ``n`` angle qubits (at least one each)."""
		self._check_shape(image_shape)
		return super().num_wires(image_shape)

	def registers(self, wires: Sequence, image_shape: ImageShape) -> Tuple[list, list, list]:
		"""Split ``wires`` into ``(intensity_wires, rho_wires, theta_wires)``.

		Raises:
			ValueError: If the shape is not ``(2^m, 2^n)`` or the number of wires is wrong.
		"""
		self._check_shape(image_shape)
		intensity, (rho, theta) = super().registers(wires, image_shape)
		return intensity, rho, theta

	def encode(self, image: Any, wires: Sequence) -> None:
		"""Hadamards on ``|rho>`` and ``|theta>``, then one multi-controlled X per set intensity bit."""
		self._check_shape(qml.math.shape(image))
		super().encode(image, wires)

	def decode(self, result: Any, image_shape: ImageShape) -> np.ndarray:
		"""Most likely intensity at each ``(rho, theta)``: the log-polar image, in ``[0, 1]``."""
		self._check_shape(image_shape)
		return super().decode(result, image_shape)


def qualpi_embedding(image: Any, wires: Sequence, intensity_bits: int = 8) -> None:
	"""Functional form of :class:`QUALPIEncoder`: ``QUALPIEncoder(intensity_bits)(image, wires)``.

	Args:
		image: Log-polar image of shape ``(2^m, 2^n)``, values in ``[0, 1]`` (see
			:func:`log_polar_sample`).
		wires: ``QUALPIEncoder(intensity_bits).num_wires(image.shape)`` wires.
		intensity_bits: Qubits per intensity value. Defaults to 8.
	"""
	QUALPIEncoder(intensity_bits)(image, wires)
