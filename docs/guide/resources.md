# Resource counts

Loading an image is usually the most expensive part of a quantum image algorithm, and
the encoders differ by orders of magnitude in what they cost. `hanai.resources` counts
the qubits, depth and gates of an encoder or of any circuit, so you can choose a
representation before you run anything.

## Counting one encoder

{func}`~hanai.resources.encoder_resources` takes an encoder and an image (or just its
shape) and returns a {class}`~hanai.resources.ResourceCount`:

```python
from hanai.encoders import FRQIEncoder
from hanai.resources import encoder_resources

counts = encoder_resources(FRQIEncoder(), (4, 4))
print(counts.num_wires, counts.depth, counts.two_qubit_gates)
assert counts.num_wires == 5                     # 1 colour + 4 position qubits
assert counts.multi_qubit_gates == 0             # everything is 1- and 2-qubit gates
print(counts.gate_counts)                        # {'Hadamard': ..., 'CNOT': ..., ...}
```

| Field               | Meaning                                                          |
|---------------------|------------------------------------------------------------------|
| `num_wires`         | Qubits the circuit uses                                          |
| `depth`             | Longest chain of gates that share a wire                         |
| `num_gates`         | Total gates                                                      |
| `two_qubit_gates`   | Gates on exactly two qubits (`CNOT` after decomposition)         |
| `multi_qubit_gates` | Gates on three or more qubits (zero after decomposition)         |
| `gate_counts`       | Gates by PennyLane operation name                                |

`as_dict()` returns the same numbers as a plain dictionary, for logging or a
DataFrame.

### Decomposed or as written

By default the circuit is first decomposed into single-qubit gates and `CNOT`
({data}`~hanai.resources.DEFAULT_GATE_SET`), which is what a gate-based device runs and
the only fair way to compare an encoder built from multi-controlled rotations with one
built from a state-preparation template. Pass `decompose=False` to count the gates as
the encoder writes them (a template such as `AmplitudeEmbedding` then counts as one
gate), or `gate_set=` to decompose into another basis:

```python
from hanai.encoders import NEQREncoder

as_written = encoder_resources(NEQREncoder(intensity_bits=2), (2, 2), decompose=False)
print(as_written.gate_counts)                    # {'Hadamard': 2, 'MultiControlledX': ...}
assert as_written.decomposed is False
```

### Pixel values matter

Some circuits depend on the image, not only on its size: NEQR and BRQI add one
multi-controlled `X` per set intensity bit, and amplitude encoding skips rotations by
zero. Pass the actual image to count it exactly. A shape such as `(4, 4)` stands for a
fixed pseudo-random image with values in `[0.05, 0.95]`, a typical case:

```python
import numpy as np

black = encoder_resources(NEQREncoder(intensity_bits=2), np.zeros((2, 2)))
typical = encoder_resources(NEQREncoder(intensity_bits=2), (2, 2))
assert black.num_gates < typical.num_gates       # a black image only needs Hadamards
```

## Counting any circuit

{func}`~hanai.resources.circuit_resources` records any quantum function, so you can
count an encoder followed by an operation:

```python
from hanai.operations import frqi_position_registers, rotate_90
from hanai.resources import circuit_resources

image = np.random.rand(4, 4)
encoder = FRQIEncoder()
wires = list(range(encoder.num_wires(image.shape)))

def encode_and_rotate(img):
    encoder(img, wires)
    rows, cols = frqi_position_registers(wires)
    rotate_90(rows, cols)

total = circuit_resources(encode_and_rotate, image)
assert total.num_gates > encoder_resources(encoder, image).num_gates
```

## Comparing encoders

{func}`~hanai.resources.compare_encoders` runs several encoders on the same image, and
{func}`~hanai.resources.resource_table` formats the result as a Markdown table:

```python
from hanai.encoders import AmplitudeEncoder, AngleEncoder
from hanai.resources import compare_encoders, resource_table

results = compare_encoders(
    {"FRQI": FRQIEncoder(), "NEQR, 2 bits": NEQREncoder(2), "Amplitude": AmplitudeEncoder()},
    (2, 2),
)
print(resource_table(results))
```

The tables below compare every encoder on a typical grey-scale or colour image, after
decomposition into single-qubit gates and `CNOT`. The test suite regenerates them, so
they always match the code.

**4x4 image (16 pixels)**

<!-- resource-table:4x4 -->
| Encoder                 | Qubits | Depth | Gates | 2-qubit gates |
|-------------------------|--------|-------|-------|---------------|
| `FRQIEncoder()`         | 5      | 833   | 1220  | 384           |
| `NEQREncoder(8)`        | 12     | 8503  | 12948 | 4636          |
| `NEQREncoder(2)`        | 6      | 2010  | 2974  | 1064          |
| `BRQIEncoder(8)`        | 8      | 53619 | 84381 | 31720         |
| `BRQIEncoder(2)`        | 6      | 4396  | 6691  | 2464          |
| `GQIREncoder(8)`        | 12     | 8503  | 12948 | 4636          |
| `GQIREncoder(2)`        | 6      | 2010  | 2974  | 1064          |
| `QUALPIEncoder(8)`      | 12     | 8503  | 12948 | 4636          |
| `AmplitudeEncoder()`    | 4      | 26    | 29    | 14            |
| `RealKetEncoder()`      | 4      | 26    | 29    | 14            |
| `AngleEncoder()`        | 16     | 1     | 16    | 0             |
| `QubitLatticeEncoder()` | 16     | 1     | 16    | 0             |
<!-- /resource-table:4x4 -->

**8x8 image (64 pixels)**

<!-- resource-table:8x8 -->
| Encoder                 | Qubits | Depth  | Gates  | 2-qubit gates |
|-------------------------|--------|--------|--------|---------------|
| `FRQIEncoder()`         | 7      | 9796   | 16518  | 6144          |
| `NEQREncoder(8)`        | 14     | 133919 | 209484 | 78732         |
| `NEQREncoder(2)`        | 8      | 34394  | 53450  | 20088         |
| `BRQIEncoder(8)`        | 10     | 398763 | 674839 | 256608        |
| `BRQIEncoder(2)`        | 8      | 54498  | 85757  | 32240         |
| `GQIREncoder(8)`        | 14     | 133919 | 209484 | 78732         |
| `GQIREncoder(2)`        | 8      | 34394  | 53450  | 20088         |
| `QUALPIEncoder(8)`      | 14     | 133919 | 209484 | 78732         |
| `AmplitudeEncoder()`    | 6      | 120    | 125    | 62            |
| `RealKetEncoder()`      | 6      | 120    | 125    | 62            |
| `AngleEncoder()`        | 64     | 1      | 64     | 0             |
| `QubitLatticeEncoder()` | 64     | 1      | 64     | 0             |
<!-- /resource-table:8x8 -->

**5x3 image (15 pixels, not a power of two)**

<!-- resource-table:5x3 -->
| Encoder              | Qubits | Depth | Gates | 2-qubit gates |
|----------------------|--------|-------|-------|---------------|
| `FRQIEncoder()`      | 5      | 781   | 1148  | 360           |
| `NEQREncoder(8)`     | 12     | 7951  | 12116 | 4332          |
| `GQIREncoder(8)`     | 13     | 17439 | 27295 | 10032         |
| `AmplitudeEncoder()` | 4      | 26    | 29    | 14            |
<!-- /resource-table:5x3 -->

**4x4 RGB image (3 channels, 16 pixels)**, for the colour encoders of {doc}`colour`:

<!-- resource-table:rgb-4x4 -->
| Encoder          | Qubits | Depth | Gates | 2-qubit gates |
|------------------|--------|-------|-------|---------------|
| `MCQIEncoder()`  | 7      | 7364  | 12422 | 4608          |
| `NCQIEncoder(8)` | 28     | 26561 | 40494 | 14516         |
| `NCQIEncoder(2)` | 10     | 6817  | 10388 | 3724          |
| `QSMCEncoder()`  | 8      | 14570 | 24574 | 9120          |
<!-- /resource-table:rgb-4x4 -->

How to read them:

- **Amplitude encoding** is the cheapest by far, in qubits and in gates, but it loses
  the overall brightness and its state preparation must be recomputed classically for
  every image.
- **FRQI and NEQR** pay for one multi-controlled gate per pixel (FRQI) or per set bit
  (NEQR). Without ancilla qubits, each of those decomposes into a number of `CNOT`s
  that grows with the size of the position register, so depth grows faster than the
  number of pixels. NEQR's cost also grows with the bit depth, because every set
  intensity bit adds a gate: `NEQREncoder(2)` costs about a quarter of the default
  8-bit encoder.
- **GQIR** is NEQR with one position register per axis, so on `2^n x 2^n` images the
  two cost the same. On other sizes GQIR may use a position qubit more than NEQR's
  single padded register (5x3 needs 3 + 2 qubits instead of 4). Every
  multi-controlled gate then has one more control, which roughly doubles the
  decomposed cost in the 5x3 table; in exchange, geometric operations can act on the
  row and column registers separately.
- **Real Ket** prepares the same amplitudes as amplitude encoding in quadtree order,
  so on these images it costs the same.
- **Qubit lattice** stores one pixel per qubit, like angle encoding, with no
  entangling gates at all.
- **Colour encoders** trade qubits for depth: MCQI keeps the three channels as angles
  on three colour qubits, so it needs the fewest qubits, while NCQI stores each
  channel as a basis string, so its qubit count grows with the bit depth. QSMC also
  puts the coordinates in angles, so every pixel costs two controlled rotations.
- **Angle encoding** has depth 1 but needs one qubit per pixel, so it only fits small
  patches, as in {class}`~hanai.layers.QuanvolutionalLayer`.

## Low-rank encoders

FRQI, NEQR and amplitude (QPIE) encoders can prepare a low-rank Schmidt approximation
of their state instead of the exact one ({ref}`low-rank-encoders`). The cost of the
compressed circuit depends on the rank and the number of qubits, not on the number
of pixels. On the same typical 8x8 image as above:

<!-- resource-table:low-rank-8x8 -->
| Encoder                    | Qubits | Depth | Gates | 2-qubit gates |
|----------------------------|--------|-------|-------|---------------|
| `FRQIEncoder()`            | 7      | 9796  | 16518 | 6144          |
| `FRQIEncoder(rank=1)`      | 7      | 40    | 62    | 40            |
| `FRQIEncoder(rank=2)`      | 7      | 301   | 548   | 143           |
| `FRQIEncoder(rank=4)`      | 7      | 291   | 539   | 144           |
| `NEQREncoder(2)`           | 8      | 34394 | 53450 | 20088         |
| `NEQREncoder(2, rank=2)`   | 8      | 299   | 877   | 236           |
| `NEQREncoder(2, rank=4)`   | 8      | 298   | 885   | 241           |
| `AmplitudeEncoder()`       | 6      | 120   | 125   | 62            |
| `AmplitudeEncoder(rank=2)` | 6      | 62    | 190   | 45            |
<!-- /resource-table:low-rank-8x8 -->

A random image like this one is a hard case for accuracy (its Schmidt spectrum is
flat), so the counts say what a rank costs, not what it is worth. To see both,
{func}`~hanai.resources.compression_tradeoff` sweeps the rank on your image and
reports fidelity, decoded error and resources together;
{func}`~hanai.resources.tradeoff_table` formats it:

```python
import numpy as np
from hanai.encoders import FRQIEncoder
from hanai.resources import compression_tradeoff, tradeoff_table

y, x = np.mgrid[0:1:8j, 0:1:8j]
image = 0.5 + 0.4 * np.sin(3 * x) * np.cos(2 * y)   # a smooth 8x8 image

points = compression_tradeoff(FRQIEncoder(), image, ranks=[1, 2, 4])
print(tradeoff_table(points))
assert points[1].resources.depth < points[0].resources.depth  # rank 1 vs exact
```

Each row is a {class}`~hanai.resources.CompressionPoint` with `rank`, `fidelity`,
`mse`, `psnr` and the `resources` of the circuit; the first row is the exact
encoder. The {doc}`/tutorials/low_rank_compression` tutorial runs this sweep on a
32x32 image and adds a noise model.

These counts use PennyLane's default decompositions. They are a reproducible baseline
for comparing representations, not the best compilation possible: a compiler with
ancilla qubits or a native multi-controlled gate can do much better on FRQI and NEQR,
and so can low-rank compression, if an approximate image is acceptable.

## What does one denoised image cost?

[Lü and Wu (2026)](https://arxiv.org/abs/2612.14749) separate preparation,
processing, measurement and reconstruction. Try the exact circuit behind
{func}`~hanai.operations.neqr_median_filter` with logical gates first.

```python
from hanai.resources import median_resources, solver_costs

cost = median_resources([[0, 1], [1, 1]], decompose=False)
assert (cost.network.num_wires, cost.network.num_gates, cost.network.depth) == (10, 24, 22)
assert cost.preparation.num_gates == 20
assert cost.shots == 21 and cost.total_gates == 924
print(cost.num_wires, cost.measured_bits, cost.pixels)
```

1. **Prepare.** Compile three shifted intensity tables in linear classical time.
   Two Hadamards and 18 controlled writes load them over a shared address.
   The 12 wires include the two address bits. Loading varies with the image.
2. **Sort.** The 24 logical gates match Listing 2. Use the default
   `decompose=True` to count both stages in Hanai's elementary basis.
3. **Measure.** The simulator can inspect exact probabilities. On an ideal
   sampling device each shot reveals one uniform address and its two-bit median.
   After $S$ shots the probability of missing any of $N$ addresses is at most
   $N(1-1/N)^S$ by the union bound. The default failure budget is 1%.
   All 21 shots repeat both stages, returning 84 bits in total.
4. **Reconstruct.** Scan the records and fill one value per address. This costs
   $O(S+N)$ classical work and $O(N)$ storage. The bound assumes noiseless
   independent samples. It covers missing addresses only.

### Limits of larger windows

Table 7 estimates 21 compare-exchanges for a nine-value window. With eight
bits per intensity, the paper budgets 72 data wires and 22 helpers. Adding six
address wires and three shift controls for an 8 by 8 image gives 103 wires.
This is the paper's resource estimate. Hanai simulates only the three-value
two-bit network, and compiles shifted tables instead of using shift controls.

### Solver scaling and classical baselines

```python
costs = solver_costs(16384, kappa=5, epsilon=0.001, sparsity=5)
assert costs["hhl_improved"] < costs["cg"] < costs["hhl_original"]
```

For condition number $k$, sparsity $s$ and precision $e$, the CG proxy is
$N\sqrt{k}\log_2(1/e)$. The improved HHL proxy is $sk\log_2(N)/e$.
The original multiplies that by $sk$, while dropping sparsity divides it by $s$.
These unit-prefactor models use base two throughout, so rounding and constants
can differ from Table 5. Their crossings exclude loading and readout. They
cannot establish end-to-end speedup.

Run the companion experiments from a checkout with the optional dependencies.

```bash
python -m pip install -e ".[benchmarks]"
python examples/denoising.py results
```

The script draws the network, checks 4- and 8-bit NEQR recovery at 8192 shots,
solves five zero-boundary systems with SciPy CG and prints the first power-of-two
crossing for each HHL convention. It also writes a comparison panel, PSNR curves
and per-trial PSNR, SSIM and gain to `baseline_stats.csv`.

The benchmark centre-crops scikit-image's camera to 256 by 256 without resampling.
It uses seed 2024, three trials each at Gaussian noise levels 0.05, 0.10 and 0.20,
and clips pixels to [0, 1]. The seven classical filters include three-level Haar
BayesShrink and fast non-local means with known noise. Library defaults and
the crop can affect scores. These trials compare classical methods on one image.
The two-bit quantum experiment tests circuit correctness separately.
