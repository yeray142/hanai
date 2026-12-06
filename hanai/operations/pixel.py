"""Pixel-wise operations that act on the colour or intensity qubits of an encoded image."""

from typing import Sequence

import pennylane as qml


def invert(wires: Sequence | int):
	"""Invert every pixel's intensity (the image negative) with one ``X`` gate per wire.

	Pass the wires that hold the intensity:

	- FRQI: the colour qubit ``wires[0]``. Its angle ``theta = (pi/2) x`` becomes
	  ``pi/2 - theta``, so every pixel ``x`` becomes ``1 - x``.
	- NEQR and GQIR: the ``q`` intensity qubits. Flipping every bit maps ``v`` to
	  ``2^q - 1 - v``, so with ``q = 8`` a pixel ``p`` becomes ``1 - p``.

	The position registers are untouched, so it combines freely with geometric operations.
	"""
	wires = qml.wires.Wires(wires)
	if not wires:
		raise ValueError("invert needs at least one intensity or colour wire.")
	for wire in wires:
		qml.PauliX(wires=wire)
