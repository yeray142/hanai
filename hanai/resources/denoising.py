"""Stage-by-stage accounting for Lü and Wu (arXiv:2612.14749)."""

from dataclasses import dataclass
from math import ceil, isfinite, log, log1p, log2, sqrt

from hanai.operations import quantum_median3
from hanai.operations.denoising import _REGISTERS, _WORK, _window
from .counts import ResourceCount, circuit_resources


@dataclass(frozen=True)
class MedianCost:
	"""Costs of a full image under ideal independent NEQR sampling."""

	#: Address Hadamards and all three loads per shot.
	preparation: ResourceCount
	#: Reversible sorting gates per shot.
	network: ResourceCount
	#: Sufficient shots to see every address at the requested confidence.
	shots: int
	#: Position and median bits returned across all shots.
	measured_bits: int
	#: Number of output values to reconstruct.
	pixels: int

	@property
	def total_gates(self) -> int:
		"""Gates for independent runs, including re-preparation on every shot."""
		return self.shots * (self.preparation.num_gates + self.network.num_gates)

	@property
	def num_wires(self) -> int:
		"""Peak width including position, three data registers and workspace."""
		return 10 + self.pixels.bit_length() - 1


def median_resources(image, axis: int = 1, *, failure: float = 0.01,
                     decompose: bool = True) -> MedianCost:
	"""Count the circuit behind :func:`hanai.operations.neqr_median_filter`.

	One ideal shot returns a uniform address and its deterministic median.
	The probability any address is missing after S shots is at most
	``N * (1 - 1/N)**S`` by the union bound. Reconstruction scans S records
	and writes N output values. Classical oracle compilation is separate.

	Args:
		image: Two-dimensional normalised image as for the filter.
		axis: Vertical (0) or horizontal (1).
		failure: Upper bound on the chance of missing any address, in (0, 1).
		decompose: Count in Hanai's default basis or keep logical gates.

	Returns:
		Per-stage counts and a sufficient full-image sampling budget.
	"""
	if not 0 < failure < 1:
		raise ValueError("failure must be in (0, 1)")
	prepare, position, (height, width) = _window(image, axis)
	n = height * width
	shots = ceil((log(failure) - log(n)) / log1p(-1 / n))
	return MedianCost(
		circuit_resources(prepare, wires=[*range(6), *position], decompose=decompose),
		circuit_resources(quantum_median3, *_REGISTERS, _WORK, decompose=decompose),
		shots, shots * (len(position) + 2), n,
	)


def solver_costs(pixels: int, kappa: float = 5, epsilon: float = 1e-3,
                 sparsity: int = 5) -> dict[str, float]:
	"""Compare algorithm-only scaling proxies from Section 5.2 of Lü and Wu.

	All logarithms are base two, with unit prefactors. These estimates omit
	state preparation, oracle construction, readout and reconstruction.
	They do not represent runtimes or a simulated HHL circuit.

	Args:
		pixels: Linear system dimension, at least two.
		kappa: Finite condition number, at least one.
		epsilon: Target error in (0, 1).
		sparsity: Positive upper bound on nonzeros per row.

	Returns:
		Conjugate-gradient cost and three HHL conventions, including the
		sensitivity check that drops sparsity.
	"""
	if type(pixels) is not int or pixels < 2:
		raise ValueError("pixels must be an integer >= 2")
	if type(sparsity) is not int or sparsity < 1:
		raise ValueError("sparsity must be a positive integer")
	if not isfinite(kappa) or kappa < 1 or not 0 < epsilon < 1:
		raise ValueError("expected finite kappa >= 1 and epsilon in (0, 1)")
	base = kappa * log2(pixels) / epsilon
	return {
		"cg": pixels * sqrt(kappa) * -log2(epsilon),
		"hhl_without_sparsity": base,
		"hhl_improved": sparsity * base,
		"hhl_original": sparsity ** 2 * kappa * base,
	}
