"""Depth versus accuracy of low-rank encodings (implementation of :mod:`hanai.resources`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from hanai.encoders import ImageEncoder, state_to_image

from .counts import ResourceCount, _as_image, encoder_resources


@dataclass(frozen=True)
class CompressionPoint:
	"""One row of :func:`compression_tradeoff`: what a rank costs and what it loses.

	Example:
		>>> import numpy as np
		>>> from hanai.encoders import FRQIEncoder
		>>> from hanai.resources import compression_tradeoff
		>>> image = np.outer(np.linspace(0, 1, 4), np.linspace(1, 0, 4))
		>>> exact, rank1 = compression_tradeoff(FRQIEncoder(), image, ranks=[1])
		>>> exact.rank is None, rank1.rank
		(True, 1)
		>>> rank1.resources.depth < exact.resources.depth
		True
	"""

	#: Schmidt terms kept, or ``None`` for the exact (uncompressed) encoder.
	rank: Optional[int]
	#: Fidelity of the prepared state with the exact encoding state.
	fidelity: float
	#: Mean squared error of the decoded image against the decoded exact state,
	#: pixels in ``[0, 1]`` (what infinitely many shots would read).
	mse: float
	#: Resources of the circuit, from :func:`encoder_resources`.
	resources: ResourceCount

	@property
	def psnr(self) -> float:
		"""Peak signal-to-noise ratio in dB for a peak of 1 (``inf`` when exact)."""
		return math.inf if self.mse <= 1e-15 else 10 * math.log10(1.0 / self.mse)


def compression_tradeoff(
	encoder: ImageEncoder,
	image: Any,
	ranks: Optional[Iterable[int]] = None,
	*,
	fidelities: Optional[Iterable[float]] = None,
	split: Optional[int] = None,
	include_exact: bool = True,
	decode_kwargs: Optional[Mapping[str, Any]] = None,
	decompose: bool = True,
	gate_set: Optional[Iterable[str]] = None,
) -> list[CompressionPoint]:
	"""Sweep the rank of a low-rank encoder: depth, gates, fidelity and image error.

	This is the comparison of arXiv:2606.10874: for each rank, the resources of the
	compressed circuit next to how far its decoded image is from the exact encoding.

	Args:
		encoder: An encoder that supports compression (:class:`~hanai.encoders.FRQIEncoder`,
			:class:`~hanai.encoders.NEQREncoder` or :class:`~hanai.encoders.AmplitudeEncoder`).
			Its own ``rank``/``fidelity`` is ignored.
		image: The image, or its shape (see :func:`encoder_resources`).
		ranks: Ranks to try. Defaults to powers of two up to the image's Schmidt rank.
		fidelities: Target fidelities to try instead of (or as well as) ``ranks``.
		split: Wires in the first part of the Schmidt cut (default ``ceil(n / 2)``).
		include_exact: Put the uncompressed encoder first, as the baseline. Counting
			its gates can be slow for large NEQR images.
		decode_kwargs: Passed to ``encoder.decode``, such as ``{"norm": ...}`` for
			amplitude encoding.
		decompose: Decompose before counting (default ``True``).
		gate_set: Operation names to decompose into.

	Returns:
		One :class:`CompressionPoint` per setting, the exact baseline first.

	Raises:
		TypeError: If the encoder cannot compress.
	"""
	if not hasattr(encoder, "compress"):
		raise TypeError(f"{type(encoder).__name__} has no low-rank mode.")
	image = np.asarray(_as_image(image), dtype=float)
	decode_kwargs = dict(decode_kwargs or {})
	exact = encoder.compress(split=split)
	reference = state_to_image(exact, exact.target_state(image), image.shape, **decode_kwargs)

	settings: list[dict] = []
	if ranks is None and fidelities is None:
		schmidt_rank = exact.low_rank(image).schmidt_rank
		ranks = [2 ** k for k in range(int(math.log2(schmidt_rank)) + 1)]
		if ranks[-1] != schmidt_rank:
			ranks.append(schmidt_rank)
	settings += [{"rank": int(r)} for r in (ranks or [])]
	settings += [{"fidelity": float(f)} for f in (fidelities or [])]

	count = dict(decompose=decompose, gate_set=gate_set)
	points = []
	if include_exact:
		points.append(CompressionPoint(None, 1.0, 0.0, encoder_resources(exact, image, **count)))
	for setting in settings:
		compressed = encoder.compress(split=split, **setting)
		approx = compressed.low_rank(image)
		decoded = state_to_image(exact, approx.state, image.shape, **decode_kwargs)
		mse = float(np.mean((decoded - reference) ** 2))
		points.append(CompressionPoint(approx.rank, approx.fidelity, mse, encoder_resources(compressed, image, **count)))
	return points


def tradeoff_table(points: Sequence[CompressionPoint]) -> str:
	"""Format :func:`compression_tradeoff` results as a Markdown table.

	When the exact baseline is in ``points`` (``rank is None``), a column gives each
	row's depth reduction against it.

	Args:
		points: The rows, as :func:`compression_tradeoff` returns them.

	Returns:
		The table as a string, ending with a newline.
	"""
	base = next((p for p in points if p.rank is None), None)
	header = ["Rank", "Fidelity", "MSE", "PSNR (dB)", "Depth", "2-qubit gates"]
	if base is not None:
		header.append("Depth saved")
	rows = []
	for p in points:
		row = [
			"exact" if p.rank is None else str(p.rank),
			f"{p.fidelity:.4f}",
			f"{p.mse:.2e}",
			"inf" if math.isinf(p.psnr) else f"{p.psnr:.1f}",
			str(p.resources.depth),
			str(p.resources.two_qubit_gates),
		]
		if base is not None:
			saved = 1 - p.resources.depth / base.resources.depth if base.resources.depth else 0.0
			row.append("-" if p.rank is None else f"{100 * saved:.2f}%")
		rows.append(row)
	widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]

	def line(cells):
		return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

	out = [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
	return "\n".join(out + [line(r) for r in rows]) + "\n"
