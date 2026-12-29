"""Independent graph energies, exhaustive small cuts and offline sampler tests."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hanai.operations import qseg_qubo, qseg_segmentation, simulated_annealing


@pytest.mark.parametrize("connectivity", [4, 8])
def test_energy_matches_unsigned_edge_enumeration(connectivity):
	image = np.random.default_rng(42).random((3, 4))
	q = qseg_qubo(image, sigma=0.35, connectivity=connectivity)
	pairs = []
	for a in np.ndindex(image.shape):
		for b in np.ndindex(image.shape):
			dy, dx = abs(a[0] - b[0]), abs(a[1] - b[1])
			if a < b and (dy + dx == 1 or (connectivity == 8 and dy == dx == 1)):
				pairs.append((a, b))
	sim = np.array([np.exp(-((image[a] - image[b]) ** 2) / (2 * 0.35 ** 2)) for a, b in pairs])
	weights = 2 * (sim - sim.min()) / np.ptp(sim) - 1
	np.testing.assert_allclose(q, q.T)
	np.testing.assert_allclose(q.sum(axis=1), 0, atol=1e-14)
	for seed in range(10):
		x = np.random.default_rng(seed).integers(2, size=image.shape)
		energy = sum(w for w, (a, b) in zip(weights, pairs) if x[a] != x[b])
		assert x.ravel() @ q @ x.ravel() == pytest.approx(energy)
		assert (1 - x.ravel()) @ q @ (1 - x.ravel()) == pytest.approx(energy)


@pytest.mark.parametrize("side", [3, 4])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_exhaustive_minimum_up_to_label_swap(side, connectivity):
	image = np.zeros((side, side))
	image[:, side // 2:] = 1
	image += 0.02 * np.random.default_rng(side).normal(size=image.shape)
	image = np.clip(image, 0, 1)
	q = qseg_qubo(image, connectivity=connectivity)
	n = image.size
	candidates = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
	energies = np.sum((candidates @ q) * candidates, axis=1)
	truth = candidates[np.argmin(energies)].astype(bool).reshape(image.shape)
	mask = qseg_segmentation(image, connectivity=connectivity, seed=7)
	assert mask.dtype == bool
	assert mask.ravel() @ q @ mask.ravel() == pytest.approx(energies.min())
	assert np.array_equal(mask, truth) or np.array_equal(mask, ~truth)
	assert np.array_equal(mask, image > 0.5) or np.array_equal(~mask, image > 0.5)


def test_constant_contrasts_and_extreme_widths():
	np.testing.assert_array_equal(qseg_qubo([[1]]), [[0]])
	np.testing.assert_array_equal(simulated_annealing([[0]]), [0])
	np.testing.assert_array_equal(qseg_qubo([[0, 0]]), [[1, -1], [-1, 1]])
	assert qseg_qubo([[0, 1]])[0, 1] > 0
	assert np.ptp(qseg_segmentation(np.ones((3, 3))).astype(int)) == 0
	for sigma in (1e-300, 1e300):
		q = qseg_qubo([[0, 0.1, 0.4, 1]], sigma)
		assert np.isfinite(q).all()
		assert q[0, 1] == pytest.approx(-1)
		assert q[2, 3] == pytest.approx(1)


def test_seed_and_general_non_symmetric_qubo():
	q = np.array([[-4, 3, 2], [0, -2, 0], [0, 0, 2]])
	old = q.copy()
	x = simulated_annealing(q, seed=31)
	np.testing.assert_array_equal(x, [1, 0, 0])
	np.testing.assert_array_equal(q, old)
	rng = np.random.default_rng(912)
	matrix = rng.normal(size=(10, 10))
	kwargs = dict(seed=124, num_reads=3, sweeps=4)
	np.testing.assert_array_equal(simulated_annealing(matrix, **kwargs), simulated_annealing(matrix, **kwargs))


@pytest.mark.parametrize("matrix", [[], [[0, 1]], [[np.inf]], [[np.nan]], [[1j]], [[[]]]])
def test_invalid_qubo(matrix):
	with pytest.raises(ValueError):
		simulated_annealing(matrix)


@pytest.mark.parametrize("options", [dict(sigma=0), dict(sigma=np.nan), dict(connectivity=6),
									 dict(num_reads=0), dict(sweeps=0.5), dict(solver="unknown")])
def test_bad_options(options):
	with pytest.raises(ValueError):
		qseg_segmentation([[1]], **options)


def test_lazy_dwave_import(monkeypatch):
	monkeypatch.setitem(sys.modules, "dwave.system", None)
	assert qseg_segmentation([[0]]).shape == (1, 1)
	with pytest.raises(ImportError, match="dwave-system"):
		qseg_segmentation([[0]], solver="dwave")


def test_dwave_upper_triangle_and_label_order(monkeypatch):
	class MockSampler:
		def sample_qubo(self, terms, num_reads):
			assert num_reads == 12
			assert terms == {(0, 0): 1, (1, 1): 0, (2, 2): -1, (0, 1): -2, (1, 2): 2}
			return SimpleNamespace(first=SimpleNamespace(sample={2: 1, 1: 0, 0: 0}))

	module = SimpleNamespace(DWaveSampler=MockSampler, EmbeddingComposite=lambda child: child)
	monkeypatch.setitem(sys.modules, "dwave.system", module)
	result = qseg_segmentation([[0, 0, 1]], solver="dwave", num_reads=12)
	np.testing.assert_array_equal(result, [[False, False, True]])
