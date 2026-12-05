<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
    <img alt="Hanai: quantum computer vision" src="docs/_static/logo.svg" width="480">
  </picture>
</p>

# Hanai

[![tests](https://github.com/yeray142/hanai/actions/workflows/tests.yml/badge.svg?branch=dev)](https://github.com/yeray142/hanai/actions/workflows/tests.yml)

Hanai is a Python library for quantum computer vision. It brings quantum computing and
classical machine learning together for images: quantum image encoders, quantum image
operations, and quantum neural network layers that plug into PyTorch models.

It is built on [PennyLane](https://pennylane.ai) and [PyTorch](https://pytorch.org).
Hanai is in early development (version 0.0.1, alpha): the API may still change.

## Features

- **Quantum image encoders** (`hanai.encoders`): FRQI, NEQR, angle and amplitude
  encoding, all behind one `ImageEncoder` interface that can also decode a measurement
  back into an image.
- **Quantum image operations** (`hanai.operations`): flips, transpose and rotations as
  qubit permutations, and Quantum Hadamard Edge Detection (QHED).
- **Quantum neural networks** (`hanai.qnn`, `hanai.layers`): a `BaseQNN` class for
  building PyTorch-compatible circuits, and a batched `QuanvolutionalLayer`.

## Installation

Hanai needs Python 3.11 or newer. It is not on PyPI yet, so install it from the
repository:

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
| `examples`   | `torchvision`, for the MNIST example     | `pip install ".[examples]"`    |
| `test`       | `pytest`, `pennylane-lightning`          | `pip install ".[test]"`        |
| `docs`       | `sphinx`, `sphinx-rtd-theme`             | `pip install ".[docs]"`        |
| `dev`        | everything in `test`, `docs`, `lightning`| `pip install -e ".[dev]"`      |

`pennylane-lightning` must have the same minor version as `pennylane` (for example
0.45 with 0.45).

### Development setup

```bash
git clone https://github.com/yeray142/hanai.git
cd hanai
pip install -e ".[dev]"
pytest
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
| `NEQREncoder(q=8)` | `q + ceil(log2 N)`         | Intensity quantised to `q` bits in a basis register (MSB first)   |
| `AngleEncoder`     | `N`                        | One qubit per pixel, rotated by `pi x` (`rotation="Y"` or `"X"`)   |
| `AmplitudeEncoder` | `ceil(log2 N)`             | L2-normalised pixels as amplitudes; pass `norm` to `decode`       |

Images can have any shape (`(H, W)`, `(C, H, W)`, ...). They are flattened in row-major
order, and the position register is big-endian, so for a square image the first half of
the position wires holds the row and the second half the column. Each encoder also has
a functional shortcut: `frqi_embedding`, `neqr_embedding`, `angle_embedding`,
`amplitude_embedding`. Encoders take one unbatched image.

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
`rotate`, plus `frqi_position_registers` and `neqr_position_registers`.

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

### Quantum neural networks

`BaseQNN` is an abstract `torch.nn.Module`. A subclass describes the circuit in three
stages (`_encoding_layer`, `_variational_layer`, `_measurement_layer`). The base class
builds the QNode once and wraps it in a `qml.qnn.TorchLayer`, and the whole batch runs in
one broadcast circuit call. Inputs arrive batched, so index features with `x[..., i]`.

```python
import torch
import pennylane as qml
from hanai.qnn.base import BaseQNN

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

API documentation is built with Sphinx from the docstrings (pages for encoders,
operations and layers) and published at <https://yeray142.github.io/hanai/>. To build it
locally:

```bash
pip install -e ".[docs]"
cd docs
make html        # output in docs/_build/html
```

## Continuous integration

- `tests.yml` runs `pytest` on Python 3.11 and 3.13 for every push to `master` and `dev`
  and for every pull request.
- `docs.yml` builds the Sphinx docs and deploys them to the `gh-pages` branch on every
  push to `master`.

## Project layout

```
hanai/
├── encoders/     FRQI, NEQR, angle and amplitude encoders (ImageEncoder interface)
├── operations/   geometric transformations, QHED edge detection, register helpers
├── qnn/          BaseQNN
└── layers/       QuanvolutionalLayer
examples/         quanvolution_mnist.py
tests/            pytest suite
docs/             Sphinx sources
```

## Roadmap

- **Qiskit support is not available yet.** Every circuit currently runs on PennyLane
  devices. A Qiskit backend is planned.
- More quantum layers and complete model architectures.

## Contributing

Contributions are welcome. Fork the repository, branch off `dev`, and open a pull request
into `dev`. Please add tests and make sure `pytest` passes.

## License

Hanai is released under the MIT License. See [LICENSE](LICENSE) for details.
