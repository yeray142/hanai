"""Resource counts for quantum image circuits: qubits, depth and gate counts.

Use :func:`encoder_resources` to measure what an encoder costs for a given image,
:func:`circuit_resources` for any quantum function, and :func:`compare_encoders` with
:func:`resource_table` to put several encoders side by side.

By default circuits are first decomposed into a hardware-like basis (single-qubit
gates plus ``CNOT``, see :data:`DEFAULT_GATE_SET`), so the numbers are comparable
between encoders that are written with very different high-level gates. Pass
``decompose=False`` to count the gates as the encoder writes them.

:func:`compression_tradeoff` sweeps the rank of a low-rank (Schmidt-compressed)
encoder and reports depth, gates, fidelity and image error side by side;
:func:`tradeoff_table` formats it.
"""

from .counts import (
	DEFAULT_GATE_SET,
	ResourceCount,
	circuit_resources,
	compare_encoders,
	encoder_resources,
	resource_table,
)
from .denoising import MedianCost, median_resources, solver_costs
from .compression import CompressionPoint, compression_tradeoff, tradeoff_table

__all__ = [
	"MedianCost", "median_resources", "solver_costs",
	"DEFAULT_GATE_SET",
	"ResourceCount",
	"circuit_resources",
	"encoder_resources",
	"compare_encoders",
	"resource_table",
	"CompressionPoint",
	"compression_tradeoff",
	"tradeoff_table",
]
