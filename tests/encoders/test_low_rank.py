"""Low-rank (Schmidt-decomposition) compression of FRQI, QPIE and NEQR (arXiv:2606.10874)."""

import numpy as np
import pennylane as qml
import pytest

from hanai.encoders import (
	AmplitudeEncoder,
	FRQIEncoder,
	GQIREncoder,
	LowRankApproximation,
	NEQREncoder,
	low_rank_approximation,
	low_rank_state_preparation,
)
from hanai.resources import (
	CompressionPoint,
	circuit_resources,
	compression_tradeoff,
	encoder_resources,
	tradeoff_table,
)

RNG = np.random.default_rng(7)
SMOOTH = np.outer(np.linspace(0.1, 0.9, 8), np.linspace(0.9, 0.2, 8)) + 0.05 * RNG.uniform(size=(8, 8))
ODD = RNG.uniform(0.05, 0.95, size=(3, 3))  # 9 pixels: padded positions
ENCODERS = [FRQIEncoder, AmplitudeEncoder, lambda **kw: NEQREncoder(3, **kw)]
IDS = ["FRQI", "QPIE", "NEQR"]


def _state(encoder, image):
	wires = list(range(encoder.num_wires(image.shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(image, wires)
		return qml.state()

	return np.asarray(circuit())


def _overlap(a, b):
	return abs(np.vdot(a, b)) ** 2


# ------------------------------------------------------------ approximation

def test_product_state_has_rank_one():
	state = np.kron([0.6, 0.8], [0.0, 1.0])
	approx = low_rank_approximation(state, split=1)
	assert isinstance(approx, LowRankApproximation)
	assert (approx.rank, approx.schmidt_rank, approx.max_rank, approx.split) == (1, 1, 2, 1)
	assert approx.fidelity == pytest.approx(1.0)
	assert approx.truncation_error == pytest.approx(0.0)
	assert np.allclose(approx.state, state)


def test_truncation_keeps_largest_terms_and_renormalises():
	state = RNG.standard_normal(32)
	state /= np.linalg.norm(state)
	approx = low_rank_approximation(state, rank=2)
	s = approx.schmidt_coefficients
	assert approx.split == 3 and approx.max_rank == 4
	assert np.all(np.diff(s) <= 1e-12)
	assert approx.fidelity == pytest.approx(s[0] ** 2 + s[1] ** 2)
	assert np.linalg.norm(approx.state) == pytest.approx(1.0)
	assert _overlap(approx.state, state) == pytest.approx(approx.fidelity)
	assert approx.left.shape == (8, 2) and approx.right.shape == (4, 2)


def test_fidelity_picks_smallest_rank():
	state = RNG.standard_normal(64)
	approx_all = low_rank_approximation(state)
	weights = np.cumsum(approx_all.schmidt_coefficients ** 2)
	target = float((weights[1] + weights[2]) / 2)
	approx = low_rank_approximation(state, fidelity=target)
	assert approx.rank == 3 and approx.fidelity >= target
	assert low_rank_approximation(state, fidelity=1.0).rank == approx_all.rank


def test_rank_is_capped_at_schmidt_rank():
	state = np.kron(np.kron([1, 0], [0.6, 0.8]), [1, 1]) / np.sqrt(2)
	assert low_rank_approximation(state, rank=10).rank == 1


@pytest.mark.parametrize(
	"kwargs, match",
	[
		({"rank": 1, "fidelity": 0.9}, "either"),
		({"rank": 0}, "rank"),
		({"rank": True}, "rank"),
		({"fidelity": 0.0}, "fidelity"),
		({"fidelity": 1.5}, "fidelity"),
		({"split": 0}, "split"),
		({"split": 3}, "split"),
	],
)
def test_bad_options(kwargs, match):
	split = kwargs.pop("split", None)
	with pytest.raises(ValueError, match=match):
		low_rank_approximation(np.ones(8), split, **kwargs)


@pytest.mark.parametrize("state", [np.ones(2), np.ones(6), np.zeros(8)])
def test_bad_states(state):
	with pytest.raises(ValueError):
		low_rank_approximation(state)


# -------------------------------------------------------------- circuits

@pytest.mark.parametrize("method", ["householder", "unitary", "auto"])
@pytest.mark.parametrize("n", [2, 3, 5])
def test_full_rank_preparation_is_exact(method, n):
	state = RNG.standard_normal(2 ** n)
	state /= np.linalg.norm(state)

	@qml.qnode(qml.device("default.qubit"))
	def circuit():
		low_rank_state_preparation(state, range(n), method=method)
		return qml.state()

	assert _overlap(circuit(), state) == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["householder", "unitary"])
@pytest.mark.parametrize("rank", [1, 2, 3])
def test_truncated_preparation_matches_approximation(method, rank):
	state = RNG.standard_normal(32)

	@qml.qnode(qml.device("default.qubit"))
	def circuit():
		low_rank_state_preparation(state, range(5), rank=rank, method=method)
		return qml.state()

	approx = low_rank_approximation(state, rank=rank)
	out = circuit()
	assert _overlap(out, approx.state) == pytest.approx(1.0)


def test_complex_state_uses_unitary():
	state = RNG.standard_normal(16) + 1j * RNG.standard_normal(16)
	state /= np.linalg.norm(state)

	@qml.qnode(qml.device("default.qubit"))
	def circuit():
		low_rank_state_preparation(state, range(4), method="householder")
		return qml.state()

	assert _overlap(circuit(), state) == pytest.approx(1.0)


def test_rank_one_has_no_entangling_gates():
	state = np.kron(RNG.uniform(size=8), RNG.uniform(size=4))
	res = circuit_resources(low_rank_state_preparation, state, range(5), rank=1)
	with qml.queuing.AnnotatedQueue() as q:
		low_rank_state_preparation(state, range(5), rank=1)
	ops = q.queue
	assert all(set(op.wires) <= {0, 1, 2} or set(op.wires) <= {3, 4} for op in ops)
	assert res.num_wires == 5


def test_bad_preparation_arguments():
	with pytest.raises(ValueError, match="method"):
		low_rank_state_preparation(np.ones(4), range(2), method="magic")
	with pytest.raises(ValueError, match="does not fit"):
		low_rank_state_preparation(np.ones(8), range(2))


# -------------------------------------------------------------- encoders

@pytest.mark.parametrize("make", ENCODERS, ids=IDS)
@pytest.mark.parametrize("image", [SMOOTH, ODD], ids=["8x8", "3x3"])
def test_target_state_matches_exact_circuit(make, image):
	encoder = make()
	assert not encoder.compressed
	assert _overlap(_state(encoder, image), encoder.target_state(image)) == pytest.approx(1.0)


@pytest.mark.parametrize("make", ENCODERS, ids=IDS)
@pytest.mark.parametrize("rank", [1, 2])
def test_compressed_encoder_prepares_low_rank_state(make, rank):
	encoder = make(rank=rank)
	approx = encoder.low_rank(SMOOTH)
	assert approx.rank == rank
	assert _overlap(_state(encoder, SMOOTH), approx.state) == pytest.approx(1.0)
	assert _overlap(approx.state, make().target_state(SMOOTH)) == pytest.approx(approx.fidelity)


@pytest.mark.parametrize("make", ENCODERS, ids=IDS)
def test_full_rank_round_trip(make):
	exact = make()
	encoder = make(rank=64)
	wires = list(range(encoder.num_wires(SMOOTH.shape)))

	@qml.qnode(qml.device("default.qubit", wires=wires))
	def circuit():
		encoder(SMOOTH, wires)
		return encoder.measure(wires)

	kwargs = {"norm": np.linalg.norm(SMOOTH)} if isinstance(exact, AmplitudeEncoder) else {}
	expected = np.rint(SMOOTH * 7) / 7 if isinstance(exact, NEQREncoder) else SMOOTH
	assert np.allclose(encoder.decode(circuit(), SMOOTH.shape, **kwargs), expected, atol=1e-6)


def test_fidelity_option_on_encoder():
	encoder = FRQIEncoder(fidelity=0.99)
	approx = encoder.low_rank(SMOOTH)
	assert approx.fidelity >= 0.99
	assert approx.rank < approx.max_rank


def test_compressed_encoder_flags_and_batching():
	encoder = FRQIEncoder(rank=2)
	assert encoder.compressed
	assert not encoder.differentiable and not encoder.supports_batching
	assert FRQIEncoder().differentiable and FRQIEncoder.supports_batching
	with pytest.raises(NotImplementedError):
		encoder(np.stack([SMOOTH, SMOOTH]), range(7), batched=True)


def test_compress_copies_settings():
	base = NEQREncoder(3, split=4)
	copy = base.compress(rank=2)
	assert copy is not base and copy.q == 3 and copy.rank == 2 and copy.split == 4
	assert not base.compressed and copy.compressed
	again = copy.compress()  # back to exact
	assert not again.compressed and again.supports_batching == NEQREncoder.supports_batching
	frqi = FRQIEncoder(rank=1).compress()
	assert frqi.differentiable and frqi.supports_batching


def test_split_option():
	encoder = FRQIEncoder(rank=1, split=2)
	assert encoder.low_rank(SMOOTH).split == 2


def test_encoder_rejects_bad_options():
	with pytest.raises(ValueError):
		FRQIEncoder(rank=1, fidelity=0.9)
	with pytest.raises(ValueError):
		NEQREncoder(rank=-1)
	with pytest.raises(ValueError):
		AmplitudeEncoder(fidelity=2.0)
	with pytest.raises(ValueError, match="non-zero"):
		AmplitudeEncoder(rank=1).target_state(np.zeros((2, 2)))


def test_compression_cuts_depth():
	exact = encoder_resources(FRQIEncoder(), SMOOTH)
	compressed = encoder_resources(FRQIEncoder(rank=1), SMOOTH)
	assert compressed.depth < 0.1 * exact.depth


# ------------------------------------------------------------- resources

def test_compression_tradeoff_defaults():
	points = compression_tradeoff(FRQIEncoder(), SMOOTH)
	assert isinstance(points[0], CompressionPoint)
	assert points[0].rank is None and points[0].mse == 0.0 and np.isinf(points[0].psnr)
	ranks = [p.rank for p in points[1:]]
	assert ranks[0] == 1 and ranks == sorted(ranks)
	fids = [p.fidelity for p in points[1:]]
	assert fids == sorted(fids)
	assert points[1].resources.depth < points[0].resources.depth
	assert points[-1].mse == pytest.approx(0.0, abs=1e-12)
	assert np.isfinite(points[1].psnr)


def test_compression_tradeoff_options():
	points = compression_tradeoff(
		AmplitudeEncoder(), SMOOTH, ranks=[1], fidelities=[0.999], include_exact=False,
		decode_kwargs={"norm": float(np.linalg.norm(SMOOTH))},
	)
	assert [p.rank is not None for p in points] == [True, True]
	assert points[1].fidelity >= 0.999
	assert compression_tradeoff(NEQREncoder(2), (4, 4), ranks=[2], include_exact=False)[0].rank == 2
	with pytest.raises(TypeError):
		compression_tradeoff(GQIREncoder(), SMOOTH)


def test_tradeoff_table():
	points = compression_tradeoff(FRQIEncoder(), (4, 4), ranks=[1])
	table = tradeoff_table(points)
	lines = table.strip().splitlines()
	assert lines[0].startswith("| Rank") and "Depth saved" in lines[0]
	assert lines[2].startswith("| exact") and lines[3].startswith("| 1 ")
	assert "%" in lines[3]
	assert "Depth saved" not in tradeoff_table(points[1:])
