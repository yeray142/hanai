"""Batched encoding: ``encoder(images, wires, batched=True)`` and ``decode_batch``."""

import numpy as np
import pennylane as qml
import pytest
import torch

import hanai.encoders as enc

BATCHABLE = {
	"frqi": (enc.FRQIEncoder(), (4, 4)),
	"amplitude": (enc.AmplitudeEncoder(), (4, 4)),
	"real_ket": (enc.RealKetEncoder(), (3, 5)),
	"angle": (enc.AngleEncoder(), (2, 3)),
	"angle_x": (enc.AngleEncoder("X"), (2, 2)),
	"lattice2": (enc.QubitLatticeEncoder(copies=2), (2, 2)),
	"mcqi": (enc.MCQIEncoder(), (3, 4, 4)),
	"qsmc": (enc.QSMCEncoder(), (3, 2, 3)),
}
NOT_BATCHABLE = [enc.NEQREncoder(2), enc.GQIREncoder(2), enc.NCQIEncoder(2)]
NEEDS_NORM = (enc.AmplitudeEncoder, enc.RealKetEncoder)


def images(shape, batch=4, seed=0):
	return np.random.default_rng(seed).uniform(0.05, 1.0, size=(batch, *shape))


def qnode(encoder, shape, batched=True, interface="auto"):
	wires = list(range(encoder.num_wires(shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires), interface=interface)
	def circuit(x):
		encoder(x, wires, batched=batched)
		return encoder.measure(wires)

	return circuit


def norms(batch):
	return np.linalg.norm(batch.reshape(batch.shape[0], -1), axis=1)


@pytest.mark.parametrize("name", BATCHABLE)
def test_batch_round_trip(name):
	encoder, shape = BATCHABLE[name]
	batch = images(shape)
	kwargs = {"norm": norms(batch)} if isinstance(encoder, NEEDS_NORM) else {}
	restored = encoder.decode_batch(qnode(encoder, shape)(batch), shape, **kwargs)
	assert restored.shape == batch.shape
	np.testing.assert_allclose(restored, batch, atol=1e-6)


@pytest.mark.parametrize("name", BATCHABLE)
def test_batch_matches_one_at_a_time(name):
	encoder, shape = BATCHABLE[name]
	batch = images(shape, batch=3, seed=1)
	together = encoder._split_batch(qnode(encoder, shape)(batch))
	single = qnode(encoder, shape, batched=False)
	for image, result in zip(batch, together):
		np.testing.assert_allclose(np.asarray(result, dtype=float), np.asarray(single(image), dtype=float), atol=1e-8)


def test_batch_of_one():
	encoder, shape = BATCHABLE["frqi"]
	batch = images(shape, batch=1)
	restored = encoder.decode_batch(qnode(encoder, shape)(batch), shape)
	np.testing.assert_allclose(restored, batch, atol=1e-6)


def test_gradients_flow_through_a_torch_batch():
	encoder, shape = enc.FRQIEncoder(), (2, 2)
	batch = torch.tensor(images(shape, batch=3), requires_grad=True)
	wires = list(range(encoder.num_wires(shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires), interface="torch")
	def circuit(x):
		encoder(x, wires, batched=True)
		return qml.expval(qml.PauliZ(0))

	out = circuit(batch)
	assert out.shape == (3,)
	out.sum().backward()
	assert batch.grad.shape == batch.shape
	assert torch.all(batch.grad != 0)


@pytest.mark.parametrize("encoder", NOT_BATCHABLE, ids=lambda e: type(e).__name__)
def test_basis_encoders_refuse_batches(encoder):
	assert not encoder.supports_batching
	shape = (3, 2, 2) if isinstance(encoder, enc.NCQIEncoder) else (2, 2)
	with pytest.raises(NotImplementedError, match="one at a time"):
		qnode(encoder, shape)(images(shape))
	assert encoder._batched is False


def test_batch_needs_image_axes():
	encoder = enc.FRQIEncoder()
	with pytest.raises(ValueError, match="batch axis"):
		encoder(np.full(4, 0.5), range(3), batched=True)


def test_batch_wire_count_is_per_image():
	encoder = enc.FRQIEncoder()
	with pytest.raises(ValueError, match="Need 3 wires"):
		encoder(images((2, 2)), range(5), batched=True)


@pytest.mark.parametrize("encoder", [enc.AmplitudeEncoder(), enc.RealKetEncoder()], ids=lambda e: type(e).__name__)
def test_black_image_in_a_batch_is_rejected(encoder):
	batch = images((2, 2))
	batch[2] = 0.0
	with pytest.raises(ValueError, match="non-zero pixel"):
		qnode(encoder, (2, 2))(batch)


def test_decode_batch_shares_scalar_kwargs():
	encoder, shape = enc.AmplitudeEncoder(), (2, 2)
	batch = images(shape, batch=2)
	batch[1] = batch[0]  # same image, same norm
	restored = encoder.decode_batch(qnode(encoder, shape)(batch), shape, norm=float(np.linalg.norm(batch[0])))
	np.testing.assert_allclose(restored, batch, atol=1e-6)


def test_batchable_encoders_are_flagged():
	flagged = {type(e).__name__ for e, _ in BATCHABLE.values()}
	for name in enc.__all__:
		obj = getattr(enc, name)
		if isinstance(obj, type) and issubclass(obj, enc.ImageEncoder) and obj is not enc.ImageEncoder:
			assert obj.supports_batching == (name in flagged), name
