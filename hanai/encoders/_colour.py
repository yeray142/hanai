"""Shape helpers shared by the colour encoders (internal)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pennylane as qml

from .base import ImageEncoder, ImageShape


def split_channels(image_shape: ImageShape) -> tuple[int, int]:
	"""Return ``(num_channels, pixels_per_channel)`` for a channel-first shape ``(C, ...)``.

	Raises:
		ValueError: If the shape has fewer than two axes.
	"""
	shape = tuple(int(s) for s in image_shape)
	if len(shape) < 2:
		raise ValueError(
			f"Colour encoders expect a channel-first image of shape (C, H, W) or (C, N); got {shape}."
		)
	return shape[0], ImageEncoder._num_pixels(shape[1:])


def channel_qubits(num_channels: int) -> int:
	"""Qubits needed to index ``num_channels`` channels (zero for one channel)."""
	return math.ceil(math.log2(num_channels)) if num_channels > 1 else 0


def channel_rows(image: Any) -> Any:
	"""Reshape an image to ``(C, pixels)``, keeping its autodiff interface."""
	num_channels = qml.math.shape(image)[0]
	return qml.math.reshape(image, (num_channels, -1))


def to_numpy(image: Any) -> np.ndarray:
	"""Detached NumPy copy of ``image``."""
	return np.asarray(qml.math.to_numpy(image), dtype=float)
