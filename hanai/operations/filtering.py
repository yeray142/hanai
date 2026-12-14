"""Frequency-domain low-pass and high-pass filtering of amplitude-encoded images.

The filter follows the classical recipe in the quantum Fourier basis (Caraiman and
Manta, 2013): a 2D QFT, a flag that marks the frequencies to keep, post-selection on
that flag, and the inverse QFT. Keeping a set of frequencies is not unitary, so the
filtered image is obtained with probability equal to the kept share of the spectrum's
energy; on a simulator PennyLane renormalises the post-selected state.
"""

from typing import Sequence, Tuple

import numpy as np
import pennylane as qml

from .transforms import image_qft
from .translation import _mark_below


def _mark_pass_band(wires: list, cutoff: int, flag):
	"""Flip ``flag`` on the frequencies ``|f| <= cutoff`` of a register (``f`` in ``[-N/2, N/2)``)."""
	size = 2 ** len(wires)
	if 2 * cutoff + 1 >= size:
		qml.PauliX(wires=flag)  # every frequency passes
		return
	# stop band = {cutoff + 1 <= k < size - cutoff} = [k < size - cutoff] XOR [k < cutoff + 1]
	_mark_below(wires, cutoff + 1, flag)
	_mark_below(wires, size - cutoff, flag)
	qml.PauliX(wires=flag)


def _filter(row_wires, col_wires, cutoff, work_wires, keep_low: bool, name: str):
	rows, cols = list(row_wires), list(col_wires)
	if not rows or not cols:
		raise ValueError(f"{name} needs non-empty row and column registers.")
	work = list(work_wires)
	if len(work) != 3:
		raise ValueError(f"{name} needs exactly 3 work wires (two band flags and a result), got {len(work)}.")
	cy, cx = (int(cutoff), int(cutoff)) if np.ndim(cutoff) == 0 else (int(c) for c in cutoff)
	if cy < 0 or cx < 0:
		raise ValueError(f"{name} cutoffs must be >= 0, got {cutoff}.")
	row_flag, col_flag, result = work

	def flags():
		_mark_pass_band(rows, cy, row_flag)
		_mark_pass_band(cols, cx, col_flag)

	image_qft(rows, cols)
	flags()
	qml.Toffoli(wires=[row_flag, col_flag, result])  # result = 1 inside the low-pass box
	qml.measure(result, postselect=1 if keep_low else 0)
	qml.adjoint(flags)()  # the flags depend only on the position: uncompute them to |0>
	image_qft(rows, cols, inverse=True)


def low_pass(
	row_wires: Sequence,
	col_wires: Sequence,
	cutoff: int | Tuple[int, int],
	work_wires: Sequence,
):
	"""Keep only the low frequencies ``|f_y| <= cutoff`` and ``|f_x| <= cutoff`` (a box filter).

	For an amplitude-encoded image ``A`` the post-selected state is proportional to
	``np.fft.ifft2(np.fft.fft2(A) * mask)``, where ``mask`` is 1 on the kept
	frequencies (NumPy's frequency order, ``f = k`` for ``k < N/2`` and ``k - N`` above).
	The mask is symmetric in ``f``, so the filtered image stays real. Frequencies are
	marked with at most ``2 log2 N`` multi-controlled ``X`` gates per axis.

	Post-selection keeps the share of the image's energy inside the pass band (all of
	the mean, so it never fails on a non-negative image). Return probabilities after
	it, for example ``qml.probs(wires=[*row_wires, *col_wires])``; ``qml.state()`` is
	not available. The work wires end in ``|0>`` (the result wire in its post-selected
	value, as a measured wire).

	Args:
		row_wires: The big-endian row register of an amplitude-encoded image.
		col_wires: The big-endian column register.
		cutoff: The largest kept frequency, or ``(row_cutoff, col_cutoff)``.
		work_wires: Three fresh wires in ``|0>``: a row flag, a column flag and the
			post-selected result.

	Raises:
		ValueError: If a register is empty, a cutoff is negative, or there are not
			exactly three work wires.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.operations import low_pass
		>>> image = np.random.default_rng(1).random((4, 4))
		>>> @qml.qnode(qml.device("default.qubit"))
		... def smoothed():
		...     qml.AmplitudeEmbedding(image.ravel(), wires=range(4), normalize=True)
		...     low_pass([0, 1], [2, 3], cutoff=1, work_wires=[4, 5, 6])
		...     return qml.probs(wires=range(4))
		>>> f = np.abs(np.fft.fftfreq(4, 1 / 4)) <= 1
		>>> ref = np.fft.ifft2(np.fft.fft2(image) * np.outer(f, f)).real
		>>> np.allclose(smoothed(), (ref ** 2 / np.sum(ref ** 2)).ravel())
		True
	"""
	_filter(row_wires, col_wires, cutoff, work_wires, True, "low_pass")


def high_pass(
	row_wires: Sequence,
	col_wires: Sequence,
	cutoff: int | Tuple[int, int],
	work_wires: Sequence,
):
	"""Remove the low frequencies kept by :func:`low_pass`; keep everything else.

	The kept set is the complement of the low-pass box: ``|f_y| > cutoff`` or
	``|f_x| > cutoff``. The state is proportional to
	``np.fft.ifft2(np.fft.fft2(A) * (1 - mask))``, which sharpens edges and removes the
	mean. Post-selection fails (probability 0) on an image with no energy outside the
	box, such as a constant image.

	Args:
		row_wires: The big-endian row register of an amplitude-encoded image.
		col_wires: The big-endian column register.
		cutoff: The largest removed frequency, or ``(row_cutoff, col_cutoff)``.
		work_wires: Three fresh wires in ``|0>``, as for :func:`low_pass`.

	Raises:
		ValueError: As for :func:`low_pass`.
	"""
	_filter(row_wires, col_wires, cutoff, work_wires, False, "high_pass")
