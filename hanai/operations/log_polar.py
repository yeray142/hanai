"""Rotation and scaling of QUALPI (log-polar) images.

In log-polar coordinates a rotation about the image centre and a zoom are both
translations, so each needs one QFT-based adder on one register, whatever the angle or
the factor (Zhang, Lu, Gao and Xu, 2013). Use :meth:`hanai.encoders.QUALPIEncoder.registers`
to find the ``rho`` (log radius) and ``theta`` (angle) registers.
"""

from typing import Sequence

import pennylane as qml

from .translation import _shift_with_fill


def qualpi_rotate(theta_wires: Sequence, steps: int):
	"""Rotate a QUALPI image counter-clockwise by ``steps * 2 pi / 2^n`` about its centre.

	One cyclic shift of the ``n``-qubit angle register, so the log-polar image becomes
	``np.roll(log_polar, steps, axis=1)``. Any multiple of the angular step costs the
	same single :class:`pennylane.Adder`, unlike the Cartesian rotations of
	:func:`rotate`, which only reach quarter turns. Negative steps turn clockwise, and
	whole turns add no gates.

	Args:
		theta_wires: The big-endian angle register.
		steps: Number of angular steps to turn counter-clockwise.

	Raises:
		ValueError: If ``theta_wires`` is empty.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import QUALPIEncoder
		>>> from hanai.operations import qualpi_rotate
		>>> log_polar = np.array([[0.0, 1/3, 2/3, 1.0], [1.0, 2/3, 1/3, 0.0]])
		>>> encoder = QUALPIEncoder(intensity_bits=2)
		>>> wires = list(range(encoder.num_wires(log_polar.shape)))
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     encoder(log_polar, wires)
		...     _, rho, theta = encoder.registers(wires, log_polar.shape)
		...     qualpi_rotate(theta, steps=1)  # 90 degrees with 4 angles
		...     return encoder.measure(wires)
		>>> np.allclose(encoder.decode(circuit(), log_polar.shape), np.roll(log_polar, 1, axis=1))
		True
	"""
	theta_wires = list(theta_wires)
	if not theta_wires:
		raise ValueError("qualpi_rotate needs a non-empty angle register.")
	k = int(steps) % (2 ** len(theta_wires))
	if k:
		qml.Adder(k, x_wires=theta_wires)


def qualpi_scale(rho_wires: Sequence, steps: int, pixel_wires: Sequence, work_wires: Sequence):
	"""Zoom a QUALPI image about its centre by ``ratio ** steps``.

	``ratio`` is the radial step of the log-polar grid (``r[1] / r[0]`` from
	:func:`hanai.encoders.log_polar_grid`). Positive steps enlarge, negative steps
	shrink. In log-polar coordinates this is a shift of the radius register, so the
	log-polar image moves ``steps`` rows outwards: rings pushed past the outermost
	radius are dropped and the uncovered rings become black, the same as
	:func:`translate_full` along one axis. The result equals ``np.roll(log_polar,
	steps, axis=0)`` with the wrapped rows set to 0.

	Args:
		rho_wires: The big-endian radius register.
		steps: Number of radial steps to zoom in (negative zooms out).
		pixel_wires: The intensity register, blanked where rings were uncovered.
		work_wires: ``len(pixel_wires) + 1`` fresh wires in ``|0>``: a flag, then one
			garbage wire per intensity wire.

	Raises:
		ValueError: If a register is empty, or the work wires are the wrong number or
			overlap the image wires.
	"""
	_shift_with_fill([(rho_wires, steps)], pixel_wires, work_wires, "qualpi_scale")
