"""Low-rank (Schmidt-decomposition) compression of encoding states.

Implements the approach of *Schmidt Decomposition-Based Methods for Efficient Quantum
Image Encoding* (arXiv:2606.10874, 2026), which applies low-rank state preparation
(Araujo et al., 2023) to the FRQI, QPIE and NEQR image states.

The idea: split the encoder's wires in two parts ``A`` and ``B``. The encoded state
is then a matrix ``M`` (rows indexed by ``A``, columns by ``B``), and its singular
value decomposition is the Schmidt decomposition

.. math::

	|\\psi\\rangle = \\sum_{i=1}^{R} \\lambda_i |u_i\\rangle_A |v_i\\rangle_B .

Keeping only the ``r`` largest Schmidt coefficients and renormalising gives the
closest rank-``r`` state, with fidelity
:math:`|\\langle\\psi|\\psi_r\\rangle|^2 = \\sum_{i\\le r} \\lambda_i^2`. Images are
smooth, so most of the weight sits in a few coefficients, and the rank-``r`` state is
prepared with a circuit whose size depends on ``r`` instead of on the number of
pixels:

1. prepare :math:`\\sum_i \\lambda_i |i\\rangle` on :math:`k = \\lceil\\log_2 r\\rceil`
   qubits of ``A`` (Mottonen state preparation),
2. copy those ``k`` qubits onto ``k`` qubits of ``B`` with ``k`` CNOTs, giving
   :math:`\\sum_i \\lambda_i |i\\rangle_A |i\\rangle_B`,
3. apply an isometry on each side that maps :math:`|i\\rangle` to :math:`|u_i\\rangle`
   (on ``A``) and to :math:`|v_i\\rangle` (on ``B``).

Step 3 uses whichever construction has fewer CNOTs: ``r`` Householder reflections,
each built from two state preparations (cost grows linearly with ``r``), or a general
unitary (``qml.QubitUnitary``, decomposed by the quantum Shannon decomposition, cost
fixed by the number of qubits). Rank 1 is a product state and needs no entangling
gates between ``A`` and ``B`` at all.

Encoders that support compression (:class:`~hanai.encoders.FRQIEncoder`,
:class:`~hanai.encoders.AmplitudeEncoder` (QPIE) and :class:`~hanai.encoders.NEQREncoder`)
take ``rank=``, ``fidelity=`` and ``split=`` arguments and use
:func:`low_rank_state_preparation` when one of them is set.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pennylane as qml

#: Schmidt coefficients below this are treated as zero.
_TOL = 1e-10

_METHODS = ("auto", "householder", "unitary")


@dataclass(frozen=True)
class LowRankApproximation:
	"""A rank-``r`` Schmidt approximation of a state, as :func:`low_rank_approximation`
	returns it.

	Example:
		>>> import numpy as np
		>>> from hanai.encoders import low_rank_approximation
		>>> state = np.kron([0.6, 0.8], [1.0, 0.0])  # a product state
		>>> approx = low_rank_approximation(state, split=1, rank=1)
		>>> approx.rank, approx.schmidt_rank, round(approx.fidelity, 6)
		(1, 1, 1.0)
	"""

	#: Number of Schmidt terms kept.
	rank: int
	#: Schmidt rank of the exact state: the number of non-zero coefficients.
	schmidt_rank: int
	#: Largest rank possible for this split: ``min(2**split, 2**(n - split))``.
	max_rank: int
	#: Number of wires in part ``A`` (the first ``split`` wires).
	split: int
	#: Overlap :math:`|\langle\psi|\psi_r\rangle|^2`, the sum of the kept squared
	#: coefficients.
	fidelity: float
	#: Every Schmidt coefficient of the exact state, largest first.
	schmidt_coefficients: np.ndarray
	#: The normalised rank-``r`` state, in the same wire order as the input state.
	state: np.ndarray
	#: ``2**split x r`` matrix whose columns are the kept vectors :math:`|u_i\rangle`.
	left: np.ndarray
	#: ``2**(n - split) x r`` matrix whose columns are the kept vectors :math:`|v_i\rangle`.
	right: np.ndarray

	@property
	def truncation_error(self) -> float:
		"""``1 - fidelity``: the weight of the discarded coefficients."""
		return 1.0 - self.fidelity


def _default_split(num_wires: int) -> int:
	return (num_wires + 1) // 2


def _check_options(rank: Optional[int], fidelity: Optional[float], split: Optional[int]) -> None:
	if rank is not None and fidelity is not None:
		raise ValueError("Pass either rank or fidelity, not both.")
	if rank is not None and (not isinstance(rank, (int, np.integer)) or isinstance(rank, bool) or rank < 1):
		raise ValueError("rank must be a positive integer.")
	if fidelity is not None and not (0.0 < float(fidelity) <= 1.0):
		raise ValueError("fidelity must be in (0, 1].")
	if split is not None and (not isinstance(split, (int, np.integer)) or isinstance(split, bool) or split < 1):
		raise ValueError("split must be a positive integer.")


def low_rank_approximation(
	state: Any,
	split: Optional[int] = None,
	*,
	rank: Optional[int] = None,
	fidelity: Optional[float] = None,
) -> LowRankApproximation:
	"""Truncate the Schmidt decomposition of ``state`` across a cut of its wires.

	Args:
		state: A statevector of ``2**n`` amplitudes (``n >= 2``), real or complex. It is
			normalised first.
		split: Number of wires in part ``A``: the first ``split`` wires of the state, in
			PennyLane's big-endian order. Defaults to ``ceil(n / 2)``.
		rank: Keep at most this many Schmidt terms. It is capped at the Schmidt rank of
			the state, so a rank larger than needed gives the exact state.
		fidelity: Instead of ``rank``, keep the fewest terms whose fidelity with the
			exact state is at least this value (in ``(0, 1]``).

	Returns:
		The :class:`LowRankApproximation`. With neither ``rank`` nor ``fidelity`` every
		non-zero term is kept.

	Raises:
		ValueError: If the state's length is not a power of two of at least 4, the
			split leaves a part empty, or the options are invalid.
	"""
	_check_options(rank, fidelity, split)
	psi = np.asarray(qml.math.to_numpy(state)).reshape(-1)
	dim = psi.shape[0]
	n = int(round(math.log2(dim))) if dim > 0 else 0
	if dim < 4 or 2 ** n != dim:
		raise ValueError(f"A low-rank split needs a state of 2**n amplitudes with n >= 2; got {dim}.")
	split = _default_split(n) if split is None else int(split)
	if not 1 <= split < n:
		raise ValueError(f"split must leave wires on both sides: 1 <= split < {n}.")
	norm = np.linalg.norm(psi)
	if norm == 0:
		raise ValueError("The state is zero.")
	psi = psi / norm
	if np.isrealobj(psi):
		psi = psi.astype(float)

	matrix = psi.reshape(2 ** split, 2 ** (n - split))
	u, s, vh = np.linalg.svd(matrix, full_matrices=False)
	schmidt_rank = max(1, int(np.sum(s > _TOL)))
	weights = np.cumsum(s ** 2)
	if fidelity is not None:
		r = int(np.searchsorted(weights, float(fidelity) - 1e-12) + 1)
	elif rank is not None:
		r = int(rank)
	else:
		r = schmidt_rank
	r = max(1, min(r, schmidt_rank))

	left, coeffs, right = u[:, :r], s[:r], vh[:r, :].T
	kept = float(weights[r - 1])
	approx = (left * (coeffs / math.sqrt(kept))) @ right.T
	return LowRankApproximation(
		rank=r,
		schmidt_rank=schmidt_rank,
		max_rank=min(2 ** split, 2 ** (n - split)),
		split=split,
		fidelity=kept,
		schmidt_coefficients=s,
		state=approx.reshape(-1),
		left=left,
		right=right,
	)


# ----------------------------------------------------------------- circuits

def _qsd_cnots(m: int) -> float:
	"""CNOTs of a general ``m``-qubit unitary after PennyLane's decomposition (fit)."""
	return 0.0 if m <= 1 else 0.54 * 4 ** m


def _reflection_cnots(m: int) -> float:
	"""CNOTs of one Householder reflection on ``m`` qubits (two state preps + a flip)."""
	if m <= 1:
		return 0.0
	return 2 * (2 ** (m + 1) - 4) + 3 * m * m


def _choose_method(method: str, m: int, r: int) -> str:
	if method != "auto":
		return method
	return "householder" if r * _reflection_cnots(m) <= _qsd_cnots(m) else "unitary"


def _householder_vectors(columns: np.ndarray) -> list[np.ndarray]:
	"""Reflection vectors ``w_j`` such that ``R_0 ... R_{r-1} e_j = columns[:, j]``,
	with ``R_j = I - 2 w_j w_j^T``, for real orthonormal ``columns``. ``None`` marks a
	reflection that is not needed.
	"""
	dim, r = columns.shape
	vectors = []
	for j in range(r):
		y = columns[:, j].astype(float)
		for w in vectors:  # undo the earlier reflections (each is its own inverse)
			if w is not None:
				y = y - 2 * w * np.dot(w, y)
		# y is orthogonal to e_0 .. e_{j-1}, so w_j is too and R_j leaves them alone.
		diff = -y
		diff[j] += 1.0
		norm = np.linalg.norm(diff)
		vectors.append(None if norm < 1e-12 else diff / norm)
	return vectors


def _reflection(w: np.ndarray, wires: Sequence) -> None:
	"""Queue ``I - 2|w><w|`` on ``wires``."""
	qml.adjoint(qml.MottonenStatePreparation)(w, wires=wires)
	qml.FlipSign([0] * len(wires), wires=wires)
	qml.MottonenStatePreparation(w, wires=wires)


def _isometry(columns: np.ndarray, wires: Sequence, method: str) -> None:
	"""Queue a unitary on ``wires`` that maps basis state ``|j>`` to ``columns[:, j]``."""
	dim, r = columns.shape
	m = len(wires)
	if r == 1:
		qml.MottonenStatePreparation(np.real_if_close(columns[:, 0], tol=1000), wires=wires)
		return
	# Householder reflections need real columns (all built-in image states are real).
	if not np.iscomplexobj(columns) and _choose_method(method, m, r) == "householder":
		for w in reversed(_householder_vectors(columns)):
			if w is not None:
				_reflection(w, wires)
		return
	# Complete the columns to a full unitary (QR of [columns | random]).
	rng = np.random.default_rng(0)
	filler = rng.standard_normal((dim, dim - r))
	if np.iscomplexobj(columns):
		filler = filler + 1j * rng.standard_normal((dim, dim - r))
	q, _ = np.linalg.qr(np.hstack([columns, filler]))
	q[:, :r] = columns  # QR may flip signs/phases of the given columns: keep them exact
	qml.QubitUnitary(q, wires=wires)


def low_rank_state_preparation(
	state: Any,
	wires: Sequence,
	*,
	rank: Optional[int] = None,
	fidelity: Optional[float] = None,
	split: Optional[int] = None,
	method: str = "auto",
) -> LowRankApproximation:
	"""Prepare a rank-``r`` Schmidt approximation of ``state`` on ``wires``.

	Call it inside a QNode (or any queuing context). See the module docstring for the
	circuit.

	Args:
		state: The exact target statevector of ``2**len(wires)`` amplitudes.
		wires: The wires to prepare it on; ``wires[0]`` is the most significant bit.
		rank: Keep at most this many Schmidt terms (see :func:`low_rank_approximation`).
		fidelity: Instead of ``rank``, the lowest acceptable fidelity.
		split: Number of wires in part ``A``. Defaults to ``ceil(len(wires) / 2)``.
		method: How to build the two isometries: ``"householder"`` (cost linear in the
			rank), ``"unitary"`` (a general unitary, cost fixed by the number of qubits)
			or ``"auto"`` (default: the one with fewer estimated CNOTs).

	Returns:
		The :class:`LowRankApproximation` that was prepared.

	Raises:
		ValueError: If the state does not fit ``wires``, or an option is invalid.

	Example:
		>>> import numpy as np
		>>> import pennylane as qml
		>>> from hanai.encoders import low_rank_state_preparation
		>>> state = np.array([1, 1, 1, 1, 1, 1, 1, -1]) / np.sqrt(8)
		>>> @qml.qnode(qml.device("default.qubit"))
		... def circuit():
		...     low_rank_state_preparation(state, wires=[0, 1, 2], rank=2)
		...     return qml.state()
		>>> bool(np.allclose(circuit(), state))
		True
	"""
	if method not in _METHODS:
		raise ValueError(f"method must be one of {_METHODS}; got {method!r}.")
	wires = list(wires)
	psi = np.asarray(qml.math.to_numpy(state)).reshape(-1)
	if psi.shape[0] != 2 ** len(wires):
		raise ValueError(f"A state of {psi.shape[0]} amplitudes does not fit {len(wires)} wires.")
	approx = low_rank_approximation(psi, split, rank=rank, fidelity=fidelity)
	a_wires, b_wires = wires[: approx.split], wires[approx.split:]
	r = approx.rank
	coeffs = approx.schmidt_coefficients[:r]
	coeffs = coeffs / np.linalg.norm(coeffs)

	if r == 1:  # product state
		qml.MottonenStatePreparation(np.real_if_close(approx.left[:, 0], tol=1000), wires=a_wires)
		qml.MottonenStatePreparation(np.real_if_close(approx.right[:, 0], tol=1000), wires=b_wires)
		return approx

	k = math.ceil(math.log2(r))
	index_a, index_b = a_wires[-k:], b_wires[-k:]
	padded = np.zeros(2 ** k)
	padded[:r] = coeffs
	qml.MottonenStatePreparation(padded, wires=index_a)
	for wa, wb in zip(index_a, index_b):
		qml.CNOT(wires=[wa, wb])
	_isometry(approx.left, a_wires, method)
	_isometry(approx.right, b_wires, method)
	return approx


class _LowRankSupport:
	"""Mixin for encoders that can prepare a low-rank approximation of their state.

	Subclasses implement :meth:`target_state` and call :meth:`_init_low_rank` in
	``__init__``; their ``encode`` starts with ``if self._encode_low_rank(image, wires):
	return``.
	"""

	rank: Optional[int] = None
	fidelity: Optional[float] = None
	split: Optional[int] = None

	def _init_low_rank(self, rank: Optional[int], fidelity: Optional[float], split: Optional[int]) -> None:
		_check_options(rank, fidelity, split)
		self.rank, self.fidelity, self.split = rank, fidelity, split
		if self.compressed:
			# The circuit comes from an SVD of the pixel values: no gradients, no batches.
			self.differentiable = False
			self.supports_batching = False

	@property
	def compressed(self) -> bool:
		"""Whether this encoder prepares a low-rank approximation (``rank`` or
		``fidelity`` was given) instead of the exact state."""
		return self.rank is not None or self.fidelity is not None

	def compress(
		self,
		*,
		rank: Optional[int] = None,
		fidelity: Optional[float] = None,
		split: Optional[int] = None,
	):
		"""A copy of this encoder that prepares a low-rank approximation.

		Equivalent to building the encoder again with the same settings plus ``rank=``
		or ``fidelity=``. With neither, the copy prepares the exact state.

		Args:
			rank: Keep at most this many Schmidt terms.
			fidelity: Instead of ``rank``, the lowest acceptable fidelity.
			split: Wires in the first part of the Schmidt cut. Defaults to this
				encoder's ``split`` (``ceil(num_wires / 2)`` if unset).

		Returns:
			A new encoder of the same class.
		"""
		clone = copy.copy(self)
		for attr in ("differentiable", "supports_batching"):
			clone.__dict__.pop(attr, None)  # back to the class defaults
		clone._init_low_rank(rank, fidelity, self.split if split is None else split)
		return clone

	def target_state(self, image: Any) -> np.ndarray:  # pragma: no cover - abstract
		raise NotImplementedError

	def low_rank(self, image: Any) -> LowRankApproximation:
		"""The Schmidt approximation this encoder prepares for ``image``.

		Use it to see the fidelity and rank before building a circuit, or to inspect
		the Schmidt coefficients of an uncompressed encoder (then every non-zero term is
		kept, and ``fidelity`` is 1).

		Args:
			image: One image with values in ``[0, 1]``.

		Returns:
			The :class:`LowRankApproximation` of :meth:`target_state`.
		"""
		image = self._validate(image)
		state = self.target_state(image)
		split = self.split
		return low_rank_approximation(state, split, rank=self.rank, fidelity=self.fidelity)

	def _encode_low_rank(self, image: Any, wires: Sequence) -> bool:
		if not self.compressed:
			return False
		low_rank_state_preparation(
			self.target_state(image), wires, rank=self.rank, fidelity=self.fidelity, split=self.split
		)
		return True
