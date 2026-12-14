"""Small-kernel convolutions of amplitude-encoded images: QSobel and Laplacian edge detection.

A 2D correlation with a ``k x k`` kernel is a weighted sum of shifted copies of the image,
``G = sum_t w_t roll(A, -d_t)``. It is built as a linear combination of unitaries
(Childs and Wiebe, 2012): an index register is prepared in
``sum_t sqrt(|w_t| / W) |t>``, each term's cyclic shift is applied controlled on its
index (the sign as a phase on the index), the preparation is undone, and the index is
post-selected on ``|0>``. The remaining state is ``G / W`` up to normalisation, with
``W = sum_t |w_t|``, and post-selection succeeds with probability ``||G||^2 / W^2``
(for a unit-norm image). Shifts are cyclic, so the image wraps around at the borders,
like ``scipy.ndimage.correlate(image, kernel, mode="wrap")``.

The circuits use only position qubits, so the image must be amplitude-encoded (QPIE):
the convolution then acts on the pixel values themselves.
"""

import math
from typing import Sequence

import numpy as np
import pennylane as qml


def _step(wires: list, amount: int):
	"""Cyclic shift of one register; ``+-1`` uses a multi-controlled ``X`` ladder.

	An increment flips bit ``i`` when every less significant bit is 1 (a decrement, when
	they are all 0). Controlled, that ladder is far cheaper than a controlled QFT adder,
	and the Sobel and Laplacian kernels only shift by one pixel.
	"""
	k = amount % (2 ** len(wires))
	if k == 0:
		return
	if k not in (1, 2 ** len(wires) - 1):
		qml.Adder(k, x_wires=wires)
		return
	value = 1 if k == 1 else 0
	for i in range(len(wires) - 1):
		lower = wires[i + 1:]
		qml.MultiControlledX(wires=[*lower, wires[i]], control_values=[value] * len(lower))
	qml.PauliX(wires=wires[-1])


def _shift(rows: list, cols: list, dy: int, dx: int):
	"""``np.roll(image, (dy, dx))`` on the position registers."""
	_step(rows, dy)
	_step(cols, dx)

# Sobel terms (dy, dx, weight), ordered so that the x and y kernels share weights term by term.
_SOBEL_X = [(-1, -1, -1), (0, -1, -2), (1, -1, -1), (-1, 1, 1), (0, 1, 2), (1, 1, 1)]
_SOBEL_Y = [(dx, dy, w) for dy, dx, w in _SOBEL_X]


def _bits(value: int, width: int) -> list:
	return [(value >> (width - 1 - i)) & 1 for i in range(width)]


def _kernel_terms(kernel) -> list:
	kernel = np.asarray(kernel, dtype=float)
	if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
		raise ValueError(f"The kernel must be a 2D array with odd sides, got shape {kernel.shape}.")
	cy, cx = kernel.shape[0] // 2, kernel.shape[1] // 2
	terms = [
		(i - cy, j - cx, kernel[i, j])
		for i in range(kernel.shape[0])
		for j in range(kernel.shape[1])
		if kernel[i, j] != 0
	]
	if not terms:
		raise ValueError("The kernel has no non-zero entry.")
	return terms


def _index_qubits(num_terms: int) -> int:
	return math.ceil(math.log2(num_terms)) if num_terms > 1 else 0


def _lcu(rows: list, cols: list, branches: list, index: list, controls: list = ()):
	"""Apply ``sum_t w_t shift_t`` per branch; branch ``b`` runs where ``controls`` equal ``b``.

	All branches must share their weights term by term (one index preparation).
	"""
	weights = np.array([w for _, _, w in branches[0]])
	amps = np.zeros(2 ** len(index))
	amps[: len(weights)] = np.sqrt(np.abs(weights) / np.abs(weights).sum())
	if index:
		qml.MottonenStatePreparation(amps, wires=index)
		for t, w in enumerate(weights):
			if w < 0:
				qml.FlipSign(_bits(t, len(index)), wires=index)
	for b, terms in enumerate(branches):
		for t, (dy, dx, _) in enumerate(terms):
			wires = [*controls, *index]
			values = _bits(b, len(controls)) + _bits(t, len(index))
			if not (dy or dx):
				continue
			if wires:
				qml.ctrl(_shift, control=wires, control_values=values)(rows, cols, -dy, -dx)
			else:
				_shift(rows, cols, -dy, -dx)
	if index:
		qml.adjoint(qml.MottonenStatePreparation)(amps, wires=index)
		for wire in index:
			qml.measure(wire, postselect=0)


def _check(rows, cols, work, needed: int, name: str):
	rows, cols, work = list(rows), list(cols), list(work)
	if not rows or not cols:
		raise ValueError(f"{name} needs non-empty row and column registers.")
	if len(work) != needed:
		raise ValueError(f"{name} needs exactly {needed} work wires here, got {len(work)}.")
	return rows, cols, work


def convolve(row_wires: Sequence, col_wires: Sequence, kernel, work_wires: Sequence = ()):
	"""Correlate an amplitude-encoded image with a small kernel (cyclic borders).

	The post-selected state is proportional to
	``scipy.ndimage.correlate(image, kernel, mode="wrap")``:
	``G[y, x] = sum_ij kernel[i, j] * image[y + i - cy, x + j - cx]`` with ``(cy, cx)`` the
	kernel's centre. It is a linear combination of cyclic translations (one controlled
	cyclic shift per non-zero kernel entry, a multi-controlled ``X`` ladder for shifts by
	one pixel and :func:`translate`'s adder otherwise) on ``ceil(log2 T)`` work wires for ``T``
	non-zero entries, post-selected on ``|0...0>``. Return probabilities afterwards
	(``qml.probs`` on the position wires); they are ``G**2 / sum(G**2)``.

	Args:
		row_wires: The big-endian row register of an amplitude-encoded image.
		col_wires: The big-endian column register.
		kernel: A 2D array with odd sides, centred on its middle entry.
		work_wires: ``ceil(log2 T)`` fresh wires in ``|0>`` (none for a one-entry kernel).

	Raises:
		ValueError: If a register is empty, the kernel is not 2D with odd sides or is all
			zero, or the number of work wires is wrong.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.operations import convolve
		>>> image = np.random.default_rng(2).random((4, 4))
		>>> kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])  # 5 entries: 3 work wires
		>>> @qml.qnode(qml.device("default.qubit"))
		... def blurred():
		...     qml.AmplitudeEmbedding(image.ravel(), wires=range(4), normalize=True)
		...     convolve([0, 1], [2, 3], kernel, work_wires=[4, 5, 6])
		...     return qml.probs(wires=range(4))
		>>> ref = sum(np.roll(image, (-dy, -dx), axis=(0, 1)) for dy, dx in
		...           [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
		>>> np.allclose(blurred(), (ref ** 2 / np.sum(ref ** 2)).ravel())
		True
	"""
	terms = _kernel_terms(kernel)
	rows, cols, work = _check(row_wires, col_wires, work_wires, _index_qubits(len(terms)), "convolve")
	_lcu(rows, cols, [terms], work)


def qsobel(row_wires: Sequence, col_wires: Sequence, work_wires: Sequence):
	"""Sobel edge detection: both gradient images at once, on an amplitude-encoded image.

	The Sobel kernels ``Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]`` and ``Ky = Kx.T`` are
	applied as one linear combination of unitaries with a direction qubit
	``work_wires[0]`` in ``|+>``: after post-selection the state is
	``(|0> Gx + |1> Gy) / norm``, with ``Gx`` and ``Gy`` the cyclic correlations of the image
	with each kernel. Summing the probabilities over the direction qubit gives the squared
	gradient magnitude, ``(Gx**2 + Gy**2) / sum(Gx**2 + Gy**2)``:

	.. code-block:: python

		probs = qml.probs(wires=[work_wires[0], *row_wires, *col_wires])
		magnitude = probs.reshape(2, H, W).sum(axis=0)

	This follows the Sobel operator of QSobel (Zhang, Lu, Xu and Wang, 2015) with the
	image in the amplitudes (QPIE) rather than in an NEQR intensity register, which
	needs eight shifted copies of the image and quantum arithmetic: far more qubits than
	a simulator can hold for the image sizes used here. Like the classical operator it
	reacts to edges in every direction, unlike QHED's horizontal or vertical differences.

	Args:
		row_wires: The big-endian row register of an amplitude-encoded image.
		col_wires: The big-endian column register.
		work_wires: Four fresh wires in ``|0>``: the direction qubit, then three index
			qubits that are post-selected on ``|000>``.

	Raises:
		ValueError: If a register is empty or there are not exactly four work wires.
	"""
	rows, cols, work = _check(row_wires, col_wires, work_wires, 4, "qsobel")
	direction, index = work[0], work[1:]
	qml.Hadamard(wires=direction)
	_lcu(rows, cols, [_SOBEL_X, _SOBEL_Y], index, controls=[direction])


def laplacian_edge_detection(
	row_wires: Sequence,
	col_wires: Sequence,
	work_wires: Sequence,
	diagonals: bool = False,
):
	"""Laplacian edge detection on an amplitude-encoded image.

	Correlates the image with the discrete Laplacian, ``[[0, 1, 0], [1, -4, 1], [0, 1, 0]]``
	(three work wires), or with ``diagonals=True`` the eight-neighbour
	``[[1, 1, 1], [1, -8, 1], [1, 1, 1]]`` (four work wires), through :func:`convolve`.
	Flat regions go to zero and every edge, in any direction, lights up, with a single
	post-selected circuit. Probabilities over the position wires are
	``L**2 / sum(L**2)``. Post-selection fails on a constant image, which has no edges.

	Args:
		row_wires: The big-endian row register of an amplitude-encoded image.
		col_wires: The big-endian column register.
		work_wires: Three fresh wires in ``|0>`` (four with ``diagonals=True``).
		diagonals: Use the eight-neighbour kernel.

	Raises:
		ValueError: If a register is empty or the number of work wires is wrong.
	"""
	if diagonals:
		kernel = np.ones((3, 3))
		kernel[1, 1] = -8
	else:
		kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
	terms = _kernel_terms(kernel)
	rows, cols, work = _check(
		row_wires, col_wires, work_wires, _index_qubits(len(terms)), "laplacian_edge_detection"
	)
	_lcu(rows, cols, [terms], work)
