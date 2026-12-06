# Quick start

Hanai has five subpackages. Import everything from them, never from the module files
inside:

| Subpackage          | What it holds                                                  |
|---------------------|----------------------------------------------------------------|
| `hanai.encoders`    | Load a classical image into a quantum state, and decode it back |
| `hanai.operations`  | Quantum image operations: geometric transforms, edge detection  |
| `hanai.qnn`         | `BaseQNN`, the base class for PyTorch quantum models            |
| `hanai.layers`      | Ready-made layers: `QuanvolutionalLayer`                        |
| `hanai.resources`   | Qubit, depth and gate counts of encoders and circuits           |

## 1. Encode and decode an image

Every encoder follows one contract: `num_wires(shape)` gives the wires it needs,
`encoder(image, wires)` queues the gates inside a QNode, `measure(wires)` returns the
measurement, and `decode(result, shape)` rebuilds the image.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import FRQIEncoder

image = np.random.rand(4, 4)                     # values must be in [0, 1]
encoder = FRQIEncoder()
wires = range(encoder.num_wires(image.shape))    # 1 colour + 4 position qubits

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

restored = encoder.decode(circuit(image), image.shape)
assert np.allclose(restored, image)
```

## 2. Transform the encoded image

Geometric operations permute the position qubits, so they work on FRQI, NEQR and
amplitude-encoded images alike:

```python
from hanai.operations import frqi_position_registers, rotate_90

@qml.qnode(qml.device("default.qubit"))
def rotated(img):
    encoder(img, wires)
    rows, cols = frqi_position_registers(list(wires))
    rotate_90(rows, cols)                         # counter-clockwise
    return encoder.measure(wires)

assert np.allclose(encoder.decode(rotated(image), image.shape), np.rot90(image))
```

## 3. Detect edges

```python
import torch
from hanai.operations import frqi_edge_detection

img = torch.zeros(8, 8)
img[:, 4:] = 1.0
edges = frqi_edge_detection(img, direction="both")   # 1.0 along column 3, 0 elsewhere
```

## 4. Put a quantum layer in a PyTorch model

```python
import torch
import torch.nn as nn
from hanai.layers import QuanvolutionalLayer

model = nn.Sequential(
    QuanvolutionalLayer(in_channels=1, kernel_size=2),   # (B, 1, 8, 8) -> (B, 4, 4, 4)
    nn.Flatten(),
    nn.Linear(4 * 4 * 4, 10),
)
logits = model(torch.rand(16, 1, 8, 8))                  # (16, 10)
logits.sum().backward()                                  # gradients reach the circuit
```

Next: the user guide pages explain each subpackage in detail, and the {doc}`tutorials/index`
walk through complete projects; the {doc}`quanvolution tutorial <tutorials/quanvolution>`
trains this kind of model end to end.
