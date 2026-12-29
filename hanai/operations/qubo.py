"""Q-Seg on small grey images with local annealing or an optional D-Wave sampler.

S. M. Venkatesh, A. Macaluso, M. Nuske, M. Klusch and A. Dengel,
"Q-Seg: Quantum Annealing-Based Unsupervised Image Segmentation",
IEEE Comput. Graph. Appl. 44(5), 27–39 (2024), DOI 10.1109/MCG.2024.3455012,
arXiv:2311.12912. This adaptation uses the signed Gaussian weights of
equations 2–3 and a symmetric, undirected cut with one term per edge.
"""

import numpy as np

from ._analysis import _image


def qseg_qubo(image, sigma=0.2, *, connectivity=4) -> np.ndarray:
	"""Build the dense quadratic unconstrained binary optimisation matrix.

	Each neighbouring pair contributes ``w * (x_i - x_j)**2`` to ``x @ Q @ x``.
	Gaussian similarities are rescaled to [-1, 1] across the graph. If all
	contrasts are equal, use twice the similarity minus one instead. Labels
	are interchangeable. The graph has no terminal nodes or wrap-around.

	Args:
		image: Non-empty 2D grey image in [0, 1].
		sigma: Positive Gaussian width in normalised intensity units.
		connectivity: Four axial neighbours or eight including diagonals.

	Returns:
		Symmetric float matrix of shape (pixels, pixels) in row-major order.
		Storage grows quadratically with the pixel count.

	Example:
		>>> from hanai.operations import qseg_qubo
		>>> import numpy as np
		>>> expected = [[1, -1, 0], [-1, 0, 1], [0, 1, -1]]
		>>> np.testing.assert_allclose(qseg_qubo([[0, 0, 1]]), expected)
	"""
	pixels = _image(image)
	if not np.isfinite(sigma) or sigma <= 0:
		raise ValueError("sigma must be finite and positive.")
	if connectivity not in (4, 8):
		raise ValueError("connectivity must be 4 or 8.")
	grid = np.arange(pixels.size).reshape(pixels.shape)
	edges = [(grid[:, :-1], grid[:, 1:]), (grid[:-1], grid[1:])]
	if connectivity == 8:
		edges.extend([(grid[:-1, :-1], grid[1:, 1:]), (grid[:-1, 1:], grid[1:, :-1])])
	i, j = (np.concatenate([part.ravel() for part in group]) for group in zip(*edges))
	matrix = np.zeros((pixels.size, pixels.size))
	if not i.size:
		return matrix
	delta = (pixels.flat[i] - pixels.flat[j]) ** 2
	# Factor out the largest Gaussian and use expm1 to preserve small contrasts.
	with np.errstate(over="ignore"):
		if np.ptp(delta) == 0:
			weights = 2 * np.exp(-0.5 * delta / sigma / sigma) - 1
		else:
			distance = -np.expm1(-0.5 * (delta - delta.min()) / sigma / sigma)
			normalised = distance / distance.max() if distance.max() else (delta - delta.min()) / np.ptp(delta)
			weights = 1 - 2 * normalised
	matrix[i, j] = matrix[j, i] = -weights
	np.fill_diagonal(matrix, -matrix.sum(axis=1))
	return matrix


def _positive(value, name):
	if type(value) is not int or value < 1:
		raise ValueError(f"{name} must be a positive integer.")


def simulated_annealing(qubo, *, seed=0, num_reads=32, sweeps=100) -> np.ndarray:
	"""Minimise a binary quadratic energy with pure NumPy Metropolis sweeps.

	Independent starts share a shuffled variable order per sweep. Temperature
	decreases geometrically relative to the largest absolute row sum. Keep
	the best assignment seen, including the all-zero baseline. This heuristic
	has no general optimality guarantee.

	Args:
		qubo: Finite real square matrix Q for the energy ``x @ Q @ x``.
		seed: Seed for a local NumPy generator. None draws fresh randomness.
		num_reads: Positive number of parallel random starts.
		sweeps: Positive number of full passes through all variables.

	Returns:
		One flat integer vector of zeros and ones.

	Example:
		>>> from hanai.operations import simulated_annealing
		>>> simulated_annealing([[-1, 0], [0, 1]], seed=3).tolist()
		[1, 0]
	"""
	_positive(num_reads, "num_reads")
	_positive(sweeps, "sweeps")
	matrix = np.asarray(qubo)
	if matrix.ndim != 2 or not matrix.size or matrix.shape[0] != matrix.shape[1]:
		raise ValueError("Expected a non-empty square QUBO matrix.")
	if matrix.dtype.kind not in "biuf" or not np.isfinite(matrix).all():
		raise ValueError("QUBO coefficients must be real and finite.")
	matrix = matrix.astype(float)
	n = len(matrix)
	best = np.zeros(n, dtype=int)
	scale = np.max(np.abs(matrix))
	if scale == 0:
		return best
	matrix /= scale
	matrix = (matrix + matrix.T) / 2
	rng = np.random.default_rng(seed)
	states = rng.integers(2, size=(num_reads, n))
	energies = np.sum((states @ matrix) * states, axis=1)
	best_energy = 0.0
	index = energies.argmin()
	if energies[index] < best_energy:
		best_energy, best = energies[index], states[index].copy()
	temperatures = np.geomspace(1, 0.001, sweeps) * np.abs(matrix).sum(axis=1).max()
	for temperature in temperatures:
		for i in rng.permutation(n):
			change = 1 - 2 * states[:, i]
			delta = 2 * change * (states @ matrix[i]) + matrix[i, i]
			accept = rng.random(num_reads) < np.exp(-np.maximum(delta, 0) / temperature)
			states[accept, i] ^= 1
			energies[accept] += delta[accept]
			index = energies.argmin()
			if energies[index] < best_energy:
				best_energy, best = energies[index], states[index].copy()
	return best


def _dwave(matrix, num_reads):
	try:
		from dwave.system import DWaveSampler, EmbeddingComposite
	except ImportError as exc:
		raise ImportError("Install hanai[dwave] (dwave-system) and configure Ocean to use solver='dwave'.") from exc
	n = len(matrix)
	terms = {(i, i): float(matrix[i, i]) for i in range(n)}
	for i, j in zip(*np.nonzero(np.triu(matrix, 1))):
		terms[int(i), int(j)] = float(2 * matrix[i, j])
	sampler = EmbeddingComposite(DWaveSampler())
	answer = sampler.sample_qubo(terms, num_reads=num_reads).first.sample
	return np.array([answer[i] for i in range(n)], dtype=int)


def qseg_segmentation(image, sigma=0.2, *, connectivity=4, solver="numpy", seed=0,
					  num_reads=32, sweeps=100) -> np.ndarray:
	"""Partition a small image into two interchangeable labels with Q-Seg.

	Args:
		image: Non-empty 2D grey image in [0, 1].
		sigma: Gaussian width as in :func:`qseg_qubo`.
		connectivity: Four or eight neighbours.
		solver: "numpy" for local simulated annealing. Explicitly choosing
			"dwave" submits the QUBO to a configured remote QPU and may cost money.
		seed: Local sampler seed.
		num_reads: Number of starts or hardware reads.
		sweeps: Metropolis sweeps for the local solver only.

	Returns:
		Boolean mask of the input shape. Either side may be labelled True.

	Raises:
		ImportError: If the requested D-Wave package is missing.

	Example:
		>>> from hanai.operations import qseg_segmentation
		>>> mask = qseg_segmentation([[0, 0, 1, 1]])
		>>> bool(mask[0, 0] != mask[0, -1])
		True
	"""
	_positive(num_reads, "num_reads")
	if solver not in ("numpy", "dwave"):
		raise ValueError("solver must be 'numpy' or 'dwave'.")
	pixels = _image(image)
	matrix = qseg_qubo(pixels, sigma, connectivity=connectivity)
	if solver == "numpy":
		labels = simulated_annealing(matrix, seed=seed, num_reads=num_reads, sweeps=sweeps)
	else:
		labels = _dwave(matrix, num_reads)
	return labels.astype(bool).reshape(pixels.shape)
