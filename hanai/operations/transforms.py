"""Unitary image transforms on the position registers: Fourier, Hadamard and wavelets.

The image's amplitudes over the row and column registers form a matrix ``A``; a unitary
``U`` on the row register and ``V`` on the column register turns it into ``U A V^T``. With
an amplitude (QPIE) encoding these are the textbook 2D transforms of the image:

- :func:`image_qft`: the 2D discrete Fourier transform (Quantum Fourier Transform per
  axis), the same as ``np.fft.fft2(image, norm="ortho")``.
- :func:`hadamard_transform`: the 2D Walsh-Hadamard transform, one ``H`` per qubit.
- :func:`haar_wavelet` and :func:`d4_wavelet`: multi-level 2D Haar and Daubechies D4
  wavelet transforms in Mallat ordering (Fijany and Williams, 1998).

All of them act only on position qubits, so they also apply, register by register, to
the cosine and sine branches of FRQI and to any basis-position encoding.
"""

from typing import Sequence

import numpy as np
import pennylane as qml

# D4 = (I x RY(2 * _D4_SECOND)) S^-1 (I x RY(2 * _D4_FIRST)) on the least significant qubit,
# with S^-1 the cyclic decrement: the two-angle lattice factorisation of the periodic D4
# matrix (Fijany and Williams, 1998), checked against the filter taps in the tests.
_D4_FIRST = np.pi / 6
_D4_SECOND = -np.pi / 12


def _registers(row_wires: Sequence, col_wires: Sequence, name: str):
	rows, cols = list(row_wires), list(col_wires)
	if not rows and not cols:
		raise ValueError(f"{name} needs a non-empty row or column register.")
	return rows, cols


def image_qft(row_wires: Sequence, col_wires: Sequence = (), inverse: bool = False):
	"""2D discrete Fourier transform of the image, one QFT per position register.

	On an amplitude-encoded image the state becomes ``np.fft.fft2(image, norm="ortho")``
	(row then column register), or ``np.fft.ifft2(image, norm="ortho")`` with
	``inverse=True``. Frequency ``k`` sits at basis state ``|k>``, so negative
	frequencies ``-f`` are at ``|2^n - f>`` as in NumPy. NumPy's forward transform uses
	``e^{-2 pi i jk/N}``, which is PennyLane's adjoint ``qml.QFT``; the inverse transform
	is ``qml.QFT`` itself. Pass an empty register to transform one axis only.

	Args:
		row_wires: The big-endian row register.
		col_wires: The big-endian column register.
		inverse: Apply the inverse transform instead.

	Raises:
		ValueError: If both registers are empty.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.operations import image_qft
		>>> image = np.arange(16.0).reshape(4, 4)
		>>> @qml.qnode(qml.device("default.qubit"))
		... def spectrum():
		...     qml.AmplitudeEmbedding(image.ravel(), wires=range(4), normalize=True)
		...     image_qft([0, 1], [2, 3])
		...     return qml.state()
		>>> expected = np.fft.fft2(image / np.linalg.norm(image), norm="ortho")
		>>> np.allclose(spectrum().reshape(4, 4), expected)
		True
	"""
	for wires in _registers(row_wires, col_wires, "image_qft"):
		if wires:
			if inverse:
				qml.QFT(wires=wires)
			else:
				qml.adjoint(qml.QFT)(wires=wires)


def hadamard_transform(row_wires: Sequence, col_wires: Sequence = ()):
	"""2D Walsh-Hadamard transform: one Hadamard on every position qubit.

	On an amplitude-encoded ``2^m x 2^n`` image the state becomes ``H_m A H_n``, with
	``H_k`` the ``2^k x 2^k`` Sylvester-ordered Hadamard matrix normalised by
	``2^{-k/2}`` (``scipy.linalg.hadamard`` order). The transform is its own inverse.

	Args:
		row_wires: The big-endian row register.
		col_wires: The big-endian column register.

	Raises:
		ValueError: If both registers are empty.
	"""
	rows, cols = _registers(row_wires, col_wires, "hadamard_transform")
	for wire in [*rows, *cols]:
		qml.Hadamard(wires=wire)


def _move_lsb_to_front(wires: list):
	"""Cyclic rotation of the qubits: the least significant bit becomes the most significant."""
	for i in range(len(wires) - 1, 0, -1):
		qml.SWAP(wires=[wires[i - 1], wires[i]])


def _haar_step(wires: list):
	qml.Hadamard(wires=wires[-1])
	_move_lsb_to_front(wires)


def _d4_step(wires: list):
	qml.RY(2 * _D4_FIRST, wires=wires[-1])
	qml.Adder(2 ** len(wires) - 1, x_wires=wires)  # cyclic decrement
	qml.RY(2 * _D4_SECOND, wires=wires[-1])
	_move_lsb_to_front(wires)


def _wavelet(rows, cols, levels, step, min_qubits, name):
	rows, cols = _registers(rows, cols, name)
	levels = int(levels)
	if levels < 1:
		raise ValueError(f"{name} needs levels >= 1, got {levels}.")
	for register in (rows, cols):
		if register and len(register) - levels + 1 < min_qubits:
			raise ValueError(
				f"A {2 ** len(register)}-pixel axis allows at most "
				f"{len(register) - min_qubits + 1} {name} levels, not {levels}."
			)

	def one_level(level):
		for register in (rows, cols):
			if register:
				step(register[level:])

	for level in range(levels):
		controls = [*rows[:level], *cols[:level]]
		if controls:
			# Each level acts on the approximation (low-low) block only: leading bits all 0.
			qml.ctrl(one_level, control=controls, control_values=[0] * len(controls))(level)
		else:
			one_level(level)


def haar_wavelet(row_wires: Sequence, col_wires: Sequence = (), levels: int = 1):
	"""Multi-level 2D Haar wavelet transform (quantum wavelet transform).

	One level along an axis pairs neighbouring pixels: a Hadamard on the least
	significant qubit gives ``(a_{2k} + a_{2k+1})/sqrt(2)`` and
	``(a_{2k} - a_{2k+1})/sqrt(2)``, and a cyclic qubit rotation moves the averages to the
	first half of the axis and the details to the second (Mallat ordering). Each further
	level repeats this on the approximation block, controlled on the leading row and
	column qubits being 0. The result on an amplitude-encoded image is the orthonormal
	2D Haar transform, ``W A W^T`` per level on the low-low block.

	Args:
		row_wires: The big-endian row register.
		col_wires: The big-endian column register (empty for a 1D transform).
		levels: Number of decomposition levels, at most the register size.

	Raises:
		ValueError: If both registers are empty, ``levels < 1``, or a register is too
			small for ``levels``.
	"""
	_wavelet(row_wires, col_wires, levels, _haar_step, 1, "haar_wavelet")


def d4_wavelet(row_wires: Sequence, col_wires: Sequence = (), levels: int = 1):
	"""Multi-level 2D Daubechies D4 wavelet transform with periodic boundaries.

	One level along an axis applies the four-tap D4 filters
	``c = (1 + sqrt3, 3 + sqrt3, 3 - sqrt3, 1 - sqrt3) / (4 sqrt2)`` (smooth) and
	``(c3, -c2, c1, -c0)`` (detail) to every pair of pixels, wrapping at the edge. The
	circuit is the lattice factorisation of Fijany and Williams (1998): a rotation of the
	least significant qubit, a cyclic decrement, a second rotation, then the same qubit
	rotation as :func:`haar_wavelet` to put smooth coefficients first. Further levels act
	on the approximation block, as for Haar. Each level needs at least 4 pixels along an
	axis.

	Args:
		row_wires: The big-endian row register.
		col_wires: The big-endian column register (empty for a 1D transform).
		levels: Number of decomposition levels, at most the register size minus one.

	Raises:
		ValueError: If both registers are empty, ``levels < 1``, or a register is too
			small for ``levels``.
	"""
	_wavelet(row_wires, col_wires, levels, _d4_step, 2, "d4_wavelet")
