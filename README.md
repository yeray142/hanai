<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/yeray142/hanai/master/docs/_static/logo-dark.svg">
    <img alt="Hanai: quantum computer vision" src="https://raw.githubusercontent.com/yeray142/hanai/master/docs/_static/logo.svg" width="480">
  </picture>
</p>

# Hanai

[![tests](https://github.com/yeray142/hanai/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/yeray142/hanai/actions/workflows/tests.yml)
[![docs](https://github.com/yeray142/hanai/actions/workflows/docs.yml/badge.svg?branch=master)](https://yeray142.github.io/hanai/)

Hanai is a Python library for quantum computer vision. It brings quantum computing and
classical machine learning together for images: quantum image encoders, quantum image
operations, and quantum neural network layers that plug into PyTorch models.

It is built on [PennyLane](https://pennylane.ai) and [PyTorch](https://pytorch.org).
Hanai is in beta (version 0.3.0): the API may still change between minor versions until 1.0. See the
[changelog](https://github.com/yeray142/hanai/blob/master/CHANGELOG.md) for what changed and the
[roadmap](https://yeray142.github.io/hanai/roadmap.html) for what comes next.

## Features

- **Quantum image encoders** (`hanai.encoders`): FRQI, NEQR, BRQI (bit planes), GQIR (any image size),
  QUALPI (log-polar), Real Ket, qubit lattice, angle and amplitude encoding, plus MCQI, NCQI and QSMC/QSNC
  for colour images, all behind one `ImageEncoder` interface that can also decode a measurement
  back into an image. FRQI, NEQR and amplitude (QPIE) encoders can also prepare a
  low-rank Schmidt approximation of the image (`rank=` or `fidelity=`), with circuits
  up to 99% shallower.
- **Quantum image operations** (`hanai.operations`): flips, transpose and rotations as
  qubit permutations, cyclic and full translation, scaling by powers of two, rotation
  by any angle and zoom of log-polar (QUALPI) images, intensity inversion, colour-qubit
  shifts and channel swaps, Fourier, Hadamard and Haar/D4 wavelet transforms,
  low-pass and high-pass filtering, [NEQR median denoising and its costs](https://yeray142.github.io/hanai/tutorials/median_denoising.html), and edge detection (QHED, Sobel, Laplacian, and fully quantum NEQR edge detection).
- **Image analysis and security** (`hanai.operations`): binary erosion and dilation,
  histogram thresholding, Q-Seg graph-cut segmentation as a QUBO, feature points,
  swap-test similarity, Grover pattern search, LSB and geometric watermarking, LSB
  steganography, and scrambling and geometric encryption. The last two are
  demonstrations, **not secure cryptography**.
- **Quantum neural networks** (`hanai.qnn`, `hanai.layers`): a `BaseQNN` class for
  building PyTorch-compatible circuits, and a batched `QuanvolutionalLayer`.
- **Resource counts** (`hanai.resources`): qubits, depth and gate counts of any encoder
  or circuit, before and after decomposition into one- and two-qubit gates, and the
  depth versus accuracy trade-off of low-rank encoders.

## Installation

Hanai needs Python 3.11 or newer. Install it from PyPI:

```bash
pip install hanai
```

To install from the repository:

```bash
git clone https://github.com/yeray142/hanai.git
cd hanai
pip install .
```

This pulls in the core dependencies: `numpy>=2.0`, `torch>=2.8` and `pennylane>=0.43`.
To get a CPU-only PyTorch build (smaller download), install it first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Optional extras, defined in `pyproject.toml`:

| Extra        | Adds                                     | Install with                   |
|--------------|------------------------------------------|--------------------------------|
| `lightning`  | `pennylane-lightning` (faster simulator) | `pip install ".[lightning]"`   |
| `examples`   | `torchvision`, `matplotlib`, for the examples | `pip install ".[examples]"` |
| `test`       | `pytest`, `pytest-cov`, `pennylane-lightning`, `matplotlib` | `pip install ".[test]"` |
| `docs`       | `sphinx`, `pydata-sphinx-theme`, `myst-parser`, `myst-nb` | `pip install ".[docs]"`     |
| `dev`        | `test`, `docs`, `lightning`, `build`, `twine` | `pip install -e ".[dev]"` |

`pennylane-lightning` must have the same minor version as `pennylane` (for example
0.45 with 0.45).

### Development setup

```bash
git clone https://github.com/yeray142/hanai.git
cd hanai
pip install -e ".[dev]"
pytest --cov       # coverage report; CI requires at least 90%
```

`requirements.txt` pins a known-good environment (PennyLane 0.45.1, PyTorch 2.15) if you
want to reproduce the tested versions exactly: `pip install -r requirements.txt -e .`

## Quick start

### Encode and decode an image

Every encoder follows the same contract: `num_wires(shape)` gives the wires it needs,
`encoder(image, wires)` queues the gates inside a QNode, `measure(wires)` returns the
measurement, and `decode(result, shape)` rebuilds the image.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import FRQIEncoder

image = np.random.rand(4, 4)          # values must be in [0, 1]
encoder = FRQIEncoder()
wires = range(encoder.num_wires(image.shape))   # 1 colour + 4 position qubits

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

restored = encoder.decode(circuit(image), image.shape)
assert np.allclose(restored, image)
```

| Encoder            | Wires for N pixels         | Notes                                                             |
|--------------------|----------------------------|-------------------------------------------------------------------|
| `FRQIEncoder`      | `1 + ceil(log2 N)`         | Pixel `x` becomes angle `(pi/2) x` on one colour qubit            |
| `NEQREncoder(q)` | `q + ceil(log2 N)`         | Intensity quantised to `q` bits in a basis register (MSB first)   |
| `BRQIEncoder(q)` | `1 + ceil(log2 q) + ceil(log2 N)` | One bit per (bit plane, position) address: `2n + 4` qubits for an 8-bit `2^n x 2^n` image |
| `AngleEncoder`     | `N`                        | One qubit per pixel, rotated by `pi x` (`rotation="Y"` or `"X"`)   |
| `AmplitudeEncoder` | `ceil(log2 N)`             | L2-normalised pixels as amplitudes; pass `norm` to `decode`       |
| `GQIREncoder(q)` | `q + ceil(log2 H) + ceil(log2 W)` | NEQR for any size: separate row and column registers      |
| `QUALPIEncoder(q)` | `q + m + n` (`2^m` radii, `2^n` angles) | NEQR on a log-polar grid: rotation and zoom are shifts |
| `RealKetEncoder`   | `ceil(log2 H) + ceil(log2 W)` | Amplitudes in quadtree order (coarse to fine qubit pairs)      |
| `QubitLatticeEncoder(copies=1)` | `copies * N`  | One qubit per pixel at angle `(pi/2) x`, depth-1 circuit          |
| `MCQIEncoder`      | `1 + ceil(log2 C) + ceil(log2 N)` | Colour: one angle per channel, `(C, H, W)` input            |
| `NCQIEncoder(q)` | `C q + ceil(log2 N)`       | Colour: `q` bits per channel, RGB side by side (NEQR for colour)  |
| `QSMCEncoder`      | `2 + ceil(log2 N)`         | Colour angle plus a coordinate angle per pixel (QSMC & QSNC)      |

`q` is the encoder's `intensity_bits` argument, 8 by default.

Images can have any shape (`(H, W)`, `(C, H, W)`, ...). They are flattened in row-major
order, and the position register is big-endian, so for a square image the first half of
the position wires holds the row and the second half the column. Each encoder also has
a functional shortcut: `frqi_embedding`, `neqr_embedding`, `brqi_embedding`,
`angle_embedding`, `amplitude_embedding`, `gqir_embedding`, `qualpi_embedding`,
`real_ket_embedding`, `qubit_lattice_embedding`, `mcqi_embedding`, `ncqi_embedding` and
`qsmc_embedding`. Encoders take one image at a time; those with `supports_batching` also
take a stack of images with `batched=True`.

### Image operations

Geometric transformations act only on the position qubits, so they work on FRQI, NEQR
and amplitude-encoded images. The register helpers split the wires into row and column
registers:

```python
from hanai.encoders import FRQIEncoder
from hanai.operations import frqi_position_registers, rotate_90

@qml.qnode(qml.device("default.qubit"))
def rotated(img):
    encoder(img, wires)
    rows, cols = frqi_position_registers(list(wires))
    rotate_90(rows, cols)                 # counter-clockwise; clockwise=True for the other way
    return encoder.measure(wires)

out = encoder.decode(rotated(image), image.shape)
assert np.allclose(out, np.rot90(image))
```

Available: `flip_horizontal`, `flip_vertical`, `transpose`, `rotate_90`, `rotate_180`,
`rotate`, `translate` (cyclic, like `np.roll`), `translate_full` (black fill),
`scale_up` and `scale_down` (powers of two, nearest neighbour), `qualpi_rotate` and
`qualpi_scale` (on QUALPI images), `invert` (image negative), `colour_transform` and
`swap_channels` (FRQI, MCQI and NCQI colour), `image_qft`, `hadamard_transform`,
`haar_wavelet` and `d4_wavelet` (transforms), `low_pass` and `high_pass` (frequency
filters), `convolve`, `qsobel` and `laplacian_edge_detection` (small-kernel
convolutions on amplitude-encoded images), plus `frqi_position_registers` and
`neqr_position_registers`.

Edge detection uses QHED (Yao et al., 2017). `qhed(position_wires, ancilla)` applies the
circuit to any register, and `frqi_edge_detection` runs the whole pipeline on a square
`2^n x 2^n` image:

```python
import torch
from hanai.operations import frqi_edge_detection

img = torch.zeros(8, 8)
img[:, 4:] = 1.0
edges = frqi_edge_detection(img, direction="both")   # "horizontal", "vertical" or "both"
```

Edge strengths are differences of `sin(pi x / 2)`, the amplitude FRQI stores per pixel,
so a black to white step gives exactly 1.

`neqr_edge_detection` is the fully quantum alternative on NEQR images (Sun,
arXiv:2604.23535): cyclic shifts load each neighbour's intensity, an exact subtractor
takes the difference, and an in-place threshold (`quantum_partition`) marks the darker
pixel of every step in one output qubit. The result is a binary edge map:

```python
import numpy as np
from hanai.operations import neqr_edge_detection

img = np.array([[0.0, 0.0, 1.0, 1.0]] * 2)
edges = neqr_edge_detection(img, threshold=0.5, intensity_bits=2)  # True at column 1
```

### Image analysis and security

These functions take an image array, simulate the circuit exactly and return the result,
so keep the images small:

```python
from hanai.operations import (
    grover_pattern_search, lsb_watermark_embed, lsb_watermark_extract, neqr_threshold,
)

cover = np.random.default_rng(0).random((4, 4))
mask = neqr_threshold(cover, 0.5, intensity_bits=4)          # True where bright

mark = np.eye(4, dtype=int)
marked = lsb_watermark_embed(cover, mark)                    # one hidden bit per pixel
assert np.array_equal(lsb_watermark_extract(marked), mark)   # no original image needed

scene = np.zeros((4, 4), dtype=int)
scene[1:3, 2:4] = 1
assert grover_pattern_search(scene, np.ones((2, 2), dtype=int)) == [(1, 2)]  # (row, column)
```

| Family | Functions |
|--------|-----------|
| Morphology | `neqr_erosion`, `neqr_dilation`, and the gates `binary_erode`, `binary_dilate` |
| Segmentation | `neqr_threshold`, `histogram_segmentation`, `qseg_segmentation`, `qseg_qubo`, `simulated_annealing` |
| Features and matching | `neqr_feature_points`, `swap_test`, `image_similarity`, `grover_pattern_search` |
| Watermarking | `lsb_watermark_embed`, `lsb_watermark_extract`, `geometric_watermark_embed`, `geometric_watermark_extract` |
| Steganography | `lsb_stego_embed`, `lsb_stego_extract` |
| Scrambling and geometric encryption | `scramble`, `unscramble`, `geometric_encrypt`, `geometric_decrypt` |

Q-Seg is solved locally by simulated annealing unless you pick the optional D-Wave solver.
Scrambling and geometric encryption only move pixels around: they are demonstrations and
are **not cryptographically secure**. The [operations guide](https://yeray142.github.io/hanai/guide/operations.html) explains
each method and cites the papers.

### Quantum neural networks

`BaseQNN` is an abstract `torch.nn.Module`. A subclass describes the circuit in three
stages (`_encoding_layer`, `_variational_layer`, `_measurement_layer`). The base class
builds the QNode once and wraps it in a `qml.qnn.TorchLayer`, and the whole batch runs in
one broadcast circuit call. Inputs arrive batched, so index features with `x[..., i]`.

```python
import torch
import pennylane as qml
from hanai.qnn import BaseQNN

class SimpleQNN(BaseQNN):
    def _encoding_layer(self, x):
        qml.AngleEmbedding(x, wires=range(self.n_qubits))

    def _variational_layer(self, params):
        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                qml.Rot(*params[layer, q], wires=q)

    def _measurement_layer(self):
        return qml.expval(qml.PauliZ(0))

model = SimpleQNN(n_qubits=4, n_layers=2)
print(model(torch.rand(8, 4)).shape)   # torch.Size([8])
```

The default trainable weights have shape `(n_layers, n_qubits, 3)`. Override
`weight_shapes()` for a different layout.

`QuanvolutionalLayer` (Henderson et al., 2019) slides a small quantum circuit over the
image like a convolution kernel. Each `k x k` patch is angle-encoded on one qubit per
pixel, so the layer outputs `in_channels * k * k` channels:

```python
from hanai.layers import QuanvolutionalLayer

layer = QuanvolutionalLayer(in_channels=1, kernel_size=2, n_layers=1)
out = layer(torch.rand(4, 1, 14, 14))   # (4, 4, 7, 7), values in [-1, 1]
```

Options: `stride` (defaults to `kernel_size`), `ansatz` (`"strongly_entangling"` or
`"basic_entangler"`), `trainable=False` to freeze the circuit as a fixed random feature
map as in the original paper, `input_scale`, `device_name` and `diff_method`.

## Example: MNIST with a quanvolutional front end

`examples/quanvolution_mnist.py` trains a small classifier: MNIST is pooled to 14x14,
passed through a 2x2 `QuanvolutionalLayer` (4 qubits), and classified by a linear head.

```bash
pip install -e ".[examples]"
python examples/quanvolution_mnist.py                # frozen random circuit
python examples/quanvolution_mnist.py --trainable    # train the circuit end to end
python examples/quanvolution_mnist.py --classical    # classical baseline on raw pixels
```

Other flags: `--n-train`, `--n-test`, `--epochs`, `--batch-size`, `--lr`, `--n-layers`,
`--seed`, `--data`. With the default subset sizes a run takes seconds on a CPU.

## Documentation

The documentation at <https://yeray142.github.io/hanai/> has installation notes, a
quick start, a user guide for each subpackage, a gallery of
[tutorials](https://yeray142.github.io/hanai/tutorials/index.html) (Jupyter notebooks
rendered on the site, from your first quantum image to quanvolutional networks), the full
API reference, the roadmap, the changelog and the release process. To build it locally:

```bash
pip install -e ".[docs]"
cd docs
make html        # output in docs/_build/html
```

## Continuous integration

- `tests.yml` runs `pytest` with coverage on Python 3.11 and 3.13 for every push to
  `master` and the `release/*` branches and for every pull request. The coverage table goes to the job
  summary, and the run fails below 90%.
- `docs.yml` builds the Sphinx docs with warnings as errors on every push and pull
  request, and deploys them to the `gh-pages` branch on pushes to `master`.
- `release.yml` runs on `v*` tags: it builds the package, uploads it to TestPyPI and
  checks that the TestPyPI install runs the quanvolution example; final versions
  tagged on `master` then go to PyPI. See the
  [release process](https://yeray142.github.io/hanai/releasing.html).

## Project layout

```
hanai/
├── encoders/     grey-scale and colour encoders (ImageEncoder interface), state_to_image
├── operations/   geometric, colour, Fourier/wavelet transforms, filters, edge detection,
│                 morphology, segmentation, matching, watermarking, scrambling
├── qnn/          BaseQNN
├── layers/       QuanvolutionalLayer
└── resources/    qubit, depth and gate counts
examples/         quanvolution_mnist.py
tests/            pytest suite (including API, docs-snippet, docstring and tutorial checks)
docs/             Sphinx sources; docs/tutorials/ holds the tutorial notebooks
```

## Roadmap

Each version has one theme (full plan in the
[docs](https://yeray142.github.io/hanai/roadmap.html)):

| Version | Theme |
|---------|-------|
| 0.0.2 | Tidy the alpha: public API, docs, changelog, TestPyPI, coverage |
| 0.1 | More image representations (MCQI, NCQI, GQIR, Real Ket, ...), colour and batches, resource counts; first PyPI release |
| 0.2 | Quantum image processing, including transforms, edge detection and median denoising |
| 0.3 (this release) | Image analysis and security: BRQI encoder, morphology, segmentation, feature points, matching, watermarking, steganography, scrambling |
| 0.4 | Quantum neural layers: QCNN, QCCNN, re-uploading, tensor-network classifiers |
| 0.5 | Qiskit export, IBM hardware, noise models and error mitigation |
| 0.6 | Quantum GANs, autoencoders, attention, quantum kernels |
| 0.7 | Datasets and a reproducible benchmark suite |
| 0.8, 0.9 | Hardening and release candidates |
| 1.0.0 | Stable API |

**Qiskit support is not available yet**: every circuit runs on PennyLane devices until
v0.5.

## Contributing

Contributions are welcome. Fork the repository and work on a short-lived branch named
after the change:

| Branch | Use it for | Start from, and open the pull request into |
|--------|------------|--------------------------------------------|
| `feature/<feature_name>` | New functionality | the open `release/vX.Y` branch |
| `hotfix/<hotfix_name>` | Fixes to the released version | `master` |

Other changes follow the same pattern, such as `docs/<topic>`. If no `release/vX.Y`
branch is open, start from `master`. Please add tests, make sure `pytest --cov` passes,
and add a line under **Unreleased** in
[CHANGELOG.md](https://github.com/yeray142/hanai/blob/master/CHANGELOG.md). See the
[release process](https://yeray142.github.io/hanai/releasing.html) for how branches
become releases.

## License

Hanai is released under the MIT License. See [LICENSE](https://github.com/yeray142/hanai/blob/master/LICENSE) for details.
