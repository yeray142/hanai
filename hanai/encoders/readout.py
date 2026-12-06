"""Read an image back out of a statevector (``state_to_image``)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape


def state_to_image(
	encoder: ImageEncoder,
	state: Any,
	image_shape: ImageShape,
	wires: Optional[Sequence] = None,
	**decode_kwargs: Any,
) -> np.ndarray:
	"""Decode the image that ``encoder`` would read from a statevector.

	Use it to check a circuit on a simulator: run the circuit with
	``return qml.state()``, then turn the state back into an image without writing a
	second QNode for the encoder's measurement. The state is loaded exactly, and
	``encoder.measure`` and ``encoder.decode`` are applied to it, so the result is what
	an infinite number of shots would give.

	Args:
		encoder: The encoder whose layout the state follows.
		state: A normalised statevector of ``2 ** len(wires)`` amplitudes, as returned
			by ``qml.state()`` (NumPy, torch, ...).
		image_shape: Shape of the image to rebuild.
		wires: Encoder wires, in the order the state lists them. Defaults to
			``range(encoder.num_wires(image_shape))``.
		**decode_kwargs: Passed on to ``encoder.decode``, such as ``norm=`` for
			:class:`AmplitudeEncoder` and :class:`RealKetEncoder`.

	Returns:
		The decoded image, of shape ``image_shape``.

	Raises:
		ValueError: If the state's length does not match the number of wires.
	"""
	image_shape = tuple(image_shape)
	wires = list(range(encoder.num_wires(image_shape))) if wires is None else list(wires)
	state = qml.math.to_numpy(state).reshape(-1)
	if state.shape[0] != 2 ** len(wires):
		raise ValueError(
			f"A state of {state.shape[0]} amplitudes does not fit {len(wires)} wires "
			f"(needs {2 ** len(wires)})."
		)

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def readout():
		qml.StatePrep(state, wires=wires)
		return encoder.measure(wires)

	return encoder.decode(readout(), image_shape, **decode_kwargs)
