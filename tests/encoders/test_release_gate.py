"""The v0.1 "done when" gate: every encoder round-trips on 4x4 and 8x8 test images.

Grey-scale encoders run on ``(4, 4)`` and ``(8, 8)`` images, colour encoders on
``(3, 4, 4)`` and ``(3, 8, 8)`` RGB images. Basis encoders (NEQR, BRQI, GQIR, NCQI) must
come back within half a grey level; every other encoder must come back exactly.

The product-state encoders (angle, qubit lattice) need 64 qubits for 8x8, too many
for a state-vector simulator. Their circuits have no entangling gates, so the test
simulates each qubit on its own, which is exact for a product state.
"""

import inspect

import numpy as np
import pennylane as qml
import pytest
from pennylane.tape import QuantumScript

import hanai.encoders as enc
from hanai.encoders import ImageEncoder
from hanai.resources import DEFAULT_GATE_SET

GREY = [(4, 4), (8, 8)]
COLOUR = [(3, 4, 4), (3, 8, 8)]

# Every concrete encoder, with the settings it is checked with. NCQI uses 2 bits per
# channel: its 8-bit default needs 30 qubits on 3x8x8, past a state-vector simulator.
CASES = {
	"FRQIEncoder": (enc.FRQIEncoder(), GREY),
	"NEQREncoder": (enc.NEQREncoder(), GREY),
	"BRQIEncoder": (enc.BRQIEncoder(), GREY),
	"GQIREncoder": (enc.GQIREncoder(), GREY),
	"QUALPIEncoder": (enc.QUALPIEncoder(), GREY),  # (radii, angles) log-polar images
	"AmplitudeEncoder": (enc.AmplitudeEncoder(), GREY),
	"RealKetEncoder": (enc.RealKetEncoder(), GREY),
	"AngleEncoder": (enc.AngleEncoder(), GREY),
	"QubitLatticeEncoder": (enc.QubitLatticeEncoder(), GREY),
	"MCQIEncoder": (enc.MCQIEncoder(), COLOUR),
	"NCQIEncoder": (enc.NCQIEncoder(intensity_bits=2), COLOUR),
	"QSMCEncoder": (enc.QSMCEncoder(), COLOUR),
}
NEEDS_NORM = (enc.AmplitudeEncoder, enc.RealKetEncoder)
MAX_STATEVECTOR_WIRES = 20


def _exported_encoders():
	return sorted(
		name for name in enc.__all__
		if inspect.isclass(obj := getattr(enc, name))
		and issubclass(obj, ImageEncoder) and not inspect.isabstract(obj)
	)


def test_every_encoder_is_in_the_gate():
	assert sorted(CASES) == _exported_encoders(), "add new encoders to CASES"


def _tape(encoder, image, wires):
	with qml.queuing.AnnotatedQueue() as queue:
		encoder(image, wires)
		measurements = encoder.measure(wires)
	return QuantumScript.from_queue(queue), measurements


def _run(encoder, image):
	wires = list(range(encoder.num_wires(image.shape)))
	if len(wires) <= MAX_STATEVECTOR_WIRES:
		@qml.qnode(qml.device("default.qubit", wires=wires))
		def circuit():
			encoder(image, wires)
			return encoder.measure(wires)

		return circuit()

	# Product state: simulate every measured qubit with only the gates on it.
	tape, measurements = _tape(encoder, image, wires)
	[tape], _ = qml.transforms.decompose(tape, gate_set=set(DEFAULT_GATE_SET))  # unroll templates
	assert all(len(op.wires) == 1 for op in tape.operations), "not a product state"
	results = []
	for m in measurements:
		(wire,) = m.wires
		local = QuantumScript([op for op in tape.operations if op.wires[0] == wire], [m])
		[result] = qml.execute([local], qml.device("default.qubit", wires=[wire]))
		results.append(result)
	return results


def _levels(encoder):
	bits = getattr(encoder, "q", None)
	return None if bits is None else 2 ** bits - 1


@pytest.mark.parametrize(
	"name,shape",
	[(name, shape) for name, (_, shapes) in CASES.items() for shape in shapes],
	ids=lambda v: v if isinstance(v, str) else "x".join(map(str, v)),
)
def test_round_trip(name, shape):
	encoder = CASES[name][0]
	image = np.random.default_rng(len(shape) * 10 + shape[-1]).uniform(0.0, 1.0, size=shape)
	result = _run(encoder, image)
	if isinstance(encoder, NEEDS_NORM):
		restored = encoder.decode(result, image.shape, norm=np.linalg.norm(image))
	else:
		restored = encoder.decode(result, image.shape)

	assert restored.shape == image.shape
	levels = _levels(encoder)
	if levels is None:
		np.testing.assert_allclose(restored, image, atol=1e-6)
	else:
		np.testing.assert_allclose(restored, image, atol=0.5 / levels + 1e-9)
