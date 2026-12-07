"""Count the qubits, depth and gates of a circuit (implementation of :mod:`hanai.resources`)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pennylane as qml
from pennylane.tape import QuantumScript

from hanai.encoders import ImageEncoder

#: Basis that circuits are decomposed into before counting: single-qubit Clifford+T
#: gates and rotations, plus ``CNOT`` as the only two-qubit gate.
DEFAULT_GATE_SET = frozenset({
	"CNOT",
	"Hadamard", "PauliX", "PauliY", "PauliZ", "S", "T", "Adjoint(S)", "Adjoint(T)", "SX",
	"RX", "RY", "RZ", "PhaseShift", "Rot",
	"GlobalPhase",
})

# Operations that have no physical effect and are left out of every count.
_IGNORED = {"GlobalPhase", "Identity", "Barrier", "Snapshot"}


@dataclass(frozen=True)
class ResourceCount:
	"""Resources of one circuit, as returned by :func:`encoder_resources` and
	:func:`circuit_resources`.

	A frozen dataclass: compare two counts with ``==``, or turn one into a plain
	dictionary with :meth:`as_dict`.

	Example:
		>>> from hanai.encoders import FRQIEncoder
		>>> from hanai.resources import encoder_resources
		>>> counts = encoder_resources(FRQIEncoder(), (2, 2))
		>>> counts.num_wires, counts.multi_qubit_gates
		(3, 0)
	"""

	#: Number of wires the circuit acts on.
	num_wires: int
	#: Circuit depth: the longest chain of gates that share a wire.
	depth: int
	#: Total number of gates.
	num_gates: int
	#: Gates acting on exactly two wires (``CNOT`` after decomposition).
	two_qubit_gates: int
	#: Gates acting on three or more wires. Zero after a decomposition into
	#: :data:`DEFAULT_GATE_SET`.
	multi_qubit_gates: int
	#: Number of gates of each type, by PennyLane operation name.
	gate_counts: Mapping[str, int] = field(default_factory=dict)
	#: Whether the circuit was decomposed before counting.
	decomposed: bool = True

	def as_dict(self) -> dict:
		"""The counts as a plain dictionary (``gate_counts`` as a sorted dict)."""
		return {
			"num_wires": self.num_wires,
			"depth": self.depth,
			"num_gates": self.num_gates,
			"two_qubit_gates": self.two_qubit_gates,
			"multi_qubit_gates": self.multi_qubit_gates,
			"gate_counts": dict(sorted(self.gate_counts.items())),
			"decomposed": self.decomposed,
		}


def _count(operations: Iterable[qml.operation.Operator], wires: Sequence, decomposed: bool) -> ResourceCount:
	layer = {w: 0 for w in wires}
	counts: Counter = Counter()
	two = multi = 0
	for op in operations:
		if op.name in _IGNORED:
			continue
		op_wires = list(op.wires)
		for w in op_wires:
			layer.setdefault(w, 0)
		level = 1 + max(layer[w] for w in op_wires)
		for w in op_wires:
			layer[w] = level
		counts[op.name] += 1
		if len(op_wires) == 2:
			two += 1
		elif len(op_wires) > 2:
			multi += 1
	return ResourceCount(
		num_wires=len(layer),
		depth=max(layer.values(), default=0),
		num_gates=sum(counts.values()),
		two_qubit_gates=two,
		multi_qubit_gates=multi,
		gate_counts=dict(counts),
		decomposed=decomposed,
	)


def circuit_resources(
	qfunc: Callable,
	*args: Any,
	wires: Optional[Sequence] = None,
	decompose: bool = True,
	gate_set: Optional[Iterable[str]] = None,
	**kwargs: Any,
) -> ResourceCount:
	"""Count the resources of the gates that ``qfunc(*args, **kwargs)`` queues.

	``qfunc`` is any quantum function, such as the body of a QNode without its return
	value. Measurements it returns are ignored.

	Args:
		qfunc: The quantum function to record.
		*args: Positional arguments for ``qfunc``.
		wires: Wires to count even if no gate touches them (``num_wires`` is then at
			least ``len(wires)``). Defaults to the wires the gates use.
		decompose: Decompose into ``gate_set`` before counting (default ``True``).
		gate_set: Operation names to decompose into. Defaults to
			:data:`DEFAULT_GATE_SET`.
		**kwargs: Keyword arguments for ``qfunc``.

	Returns:
		The :class:`ResourceCount` of the recorded circuit.
	"""
	with qml.queuing.AnnotatedQueue() as queue:
		qfunc(*args, **kwargs)
	tape = QuantumScript.from_queue(queue)
	if decompose:
		basis = set(DEFAULT_GATE_SET if gate_set is None else gate_set)
		[tape], _ = qml.transforms.decompose(tape, gate_set=basis)
	all_wires = list(wires) if wires is not None else []
	all_wires += [w for w in tape.wires if w not in all_wires]
	return _count(tape.operations, all_wires, decompose)


def _as_image(image_or_shape: Any) -> Any:
	if isinstance(image_or_shape, tuple) and all(isinstance(d, (int, np.integer)) for d in image_or_shape):
		# A shape: use a fixed pseudo-random image, so counts are typical and reproducible.
		return np.random.default_rng(0).uniform(0.05, 0.95, size=image_or_shape)
	return image_or_shape


def encoder_resources(
	encoder: ImageEncoder,
	image: Any,
	*,
	decompose: bool = True,
	gate_set: Optional[Iterable[str]] = None,
) -> ResourceCount:
	"""Count the resources an encoder needs to load ``image``.

	Some encoders' circuits depend on the pixel values (NEQR adds a gate per set
	intensity bit; amplitude encoding skips zero rotations), so pass the image you care
	about. A shape tuple such as ``(4, 4)`` stands for a fixed pseudo-random image with
	values in ``[0.05, 0.95]``, a typical case.

	Args:
		encoder: Any :class:`~hanai.encoders.ImageEncoder`.
		image: The image to encode, or its shape.
		decompose: Decompose into ``gate_set`` before counting (default ``True``).
		gate_set: Operation names to decompose into. Defaults to
			:data:`DEFAULT_GATE_SET`.

	Returns:
		The :class:`ResourceCount` of the encoding circuit, on
		``encoder.num_wires(image.shape)`` wires.
	"""
	image = _as_image(image)
	if isinstance(image, (list, tuple)):
		image = np.asarray(image, dtype=float)
	wires = list(range(encoder.num_wires(tuple(qml.math.shape(image)))))
	return circuit_resources(encoder, image, wires, wires=wires, decompose=decompose, gate_set=gate_set)


EncoderSpec = Union[Mapping[str, ImageEncoder], Sequence[ImageEncoder]]


def compare_encoders(
	encoders: EncoderSpec,
	image: Any,
	*,
	decompose: bool = True,
	gate_set: Optional[Iterable[str]] = None,
) -> dict[str, ResourceCount]:
	"""Count the resources of several encoders on the same image.

	Args:
		encoders: A mapping from display name to encoder, or a sequence of encoders
			(named by class name).
		image: The image to encode, or its shape (see :func:`encoder_resources`).
		decompose: Decompose before counting (default ``True``).
		gate_set: Operation names to decompose into. Defaults to
			:data:`DEFAULT_GATE_SET`.

	Returns:
		A dictionary from name to :class:`ResourceCount`, in the given order.
	"""
	if not isinstance(encoders, Mapping):
		encoders = {type(e).__name__: e for e in encoders}
	image = _as_image(image)
	return {
		name: encoder_resources(enc, image, decompose=decompose, gate_set=gate_set)
		for name, enc in encoders.items()
	}


_COLUMNS = (
	("Qubits", "num_wires"),
	("Depth", "depth"),
	("Gates", "num_gates"),
	("2-qubit gates", "two_qubit_gates"),
)


def resource_table(results: Mapping[str, ResourceCount], *, first_column: str = "Encoder") -> str:
	"""Format :func:`compare_encoders` results as a Markdown table.

	The ``multi_qubit_gates`` column is added only when some circuit has such gates
	(that is, when it was not decomposed).

	Args:
		results: Mapping from name to :class:`ResourceCount`.
		first_column: Header of the name column.

	Returns:
		The table as a string, one row per entry, ending with a newline.
	"""
	columns = list(_COLUMNS)
	if any(r.multi_qubit_gates for r in results.values()):
		columns.append(("3+ qubit gates", "multi_qubit_gates"))
	header = [first_column] + [title for title, _ in columns]
	rows = [[f"`{name}`"] + [str(getattr(r, attr)) for _, attr in columns] for name, r in results.items()]
	widths = [max(len(row[i]) for row in [header] + rows) for i in range(len(header))]

	def line(cells):
		return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

	out = [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
	out += [line(row) for row in rows]
	return "\n".join(out) + "\n"
