# Image operations

{mod}`hanai.operations` holds quantum image processing that involves no learning:
circuits that act on an image already loaded by an encoder.

## Finding the row and column registers

Operations take the wires they act on, so first split the encoder's wires into the row
and column registers. The helpers assume a square `2^n x 2^n` image and raise
`ValueError` otherwise:

| Encoding  | Helper                                             | Returns                |
|-----------|----------------------------------------------------|------------------------|
| FRQI      | `frqi_position_registers(wires)`                   | `(row_wires, col_wires)` |
| NEQR      | `neqr_position_registers(wires, intensity_qubits)` | `(row_wires, col_wires)` |
| Amplitude | none needed: `wires[:n]` are rows, `wires[n:]` columns | |

## Geometric transformations

All of these are permutations of the position basis states built from `X` and `SWAP`
gates, so their depth is `O(n)` with no ancillas (Le et al., 2011). They work on any
encoding that stores positions in basis states.

| Function                                 | Effect                                        |
|------------------------------------------|-----------------------------------------------|
| `flip_horizontal(col_wires)`             | mirror left-right                             |
| `flip_vertical(row_wires)`               | mirror top-bottom                             |
| `transpose(row_wires, col_wires)`        | reflect across the main diagonal              |
| `rotate_90(rows, cols, clockwise=False)` | quarter turn (counter-clockwise by default), same as `np.rot90` |
| `rotate_180(rows, cols)`                 | half turn                                     |
| `rotate(rows, cols, quarter_turns)`      | `quarter_turns * 90` degrees counter-clockwise (negative turns clockwise) |

`transpose` and the 90 degree rotations need a square image.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import NEQREncoder
from hanai.operations import neqr_position_registers, flip_horizontal

image = np.array([[0.0, 1/3], [2/3, 1.0]])
encoder = NEQREncoder(intensity_bits=2)
wires = list(range(encoder.num_wires(image.shape)))

@qml.qnode(qml.device("default.qubit"))
def mirrored(img):
    encoder(img, wires)
    rows, cols = neqr_position_registers(wires, intensity_qubits=2)
    flip_horizontal(cols)
    return encoder.measure(wires)

assert np.allclose(encoder.decode(mirrored(image), image.shape), np.fliplr(image))
```

## Translation and inversion

`translate(row_wires, col_wires, rows=0, cols=0)` shifts the image cyclically, exactly
like `np.roll(image, (rows, cols), axis=(0, 1))`: pixels that leave one edge come back
on the other. Each register gets one QFT-based `qml.Adder`, with no work wires, so the
image may be any `2^m x 2^n` size. `invert(wires)` takes the image negative with one `X`
per intensity wire: pass the colour qubit for FRQI or the intensity qubits for NEQR and
GQIR, and every pixel `x` becomes `1 - x`.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import NEQREncoder
from hanai.operations import neqr_position_registers, translate, invert

image = np.array([[0.0, 1/3], [2/3, 1.0]])
encoder = NEQREncoder(intensity_bits=2)
wires = list(range(encoder.num_wires(image.shape)))

@qml.qnode(qml.device("default.qubit"))
def shifted_negative(img):
    encoder(img, wires)
    rows, cols = neqr_position_registers(wires, intensity_qubits=2)
    translate(rows, cols, cols=1)
    invert(wires[:2])
    return encoder.measure(wires)

expected = 1.0 - np.roll(image, 1, axis=1)
assert np.allclose(encoder.decode(shifted_negative(image), image.shape), expected)
```

## Edge detection with QHED

Quantum Hadamard Edge Detection (Yao et al., Phys. Rev. X 7, 031041, 2017) puts an
ancilla in `|+>` as the least significant bit of a position register, decrements the
combined register by one, and applies a Hadamard to the ancilla again. On the
`ancilla = 1` branch, the amplitude at position `k` is `(c_k - c_{k+1}) / 2`, the
difference between neighbouring pixels along that register (wrapping around at the
end of each line).

`qhed(position_wires, ancilla)` applies that circuit. Pass the column register for
horizontal differences (vertical edges) or the row register for vertical differences.
`decrement(wires)` is the cyclic `|k> -> |k-1>` it uses, exposed for reuse.

### On an amplitude-encoded image

```python
from hanai.encoders import AmplitudeEncoder
from hanai.operations import qhed

image = np.zeros((4, 4))
image[:, 2:] = 1.0
encoder = AmplitudeEncoder()
wires = list(range(encoder.num_wires(image.shape)))
rows, cols = wires[:2], wires[2:]
ancilla = len(wires)

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    qhed(cols, ancilla)
    return qml.probs(wires=[ancilla, *wires])

probs = circuit(image).reshape(2, 4, 4)            # [ancilla, row, col]
edges = np.sqrt(probs[1]) * 2 * np.linalg.norm(image)
# |x[y, x] - x[y, x+1]|: 1.0 in columns 1 (0 -> 1) and 3 (wrap-around 1 -> 0)
```

### On an FRQI image

{func}`~hanai.operations.frqi_edge_detection` runs the whole pipeline for a square
grayscale image: FRQI encoding, QHED along one or both axes, exact simulation, and
reconstruction from the `colour = 1, ancilla = 1` probabilities.

```python
import torch
from hanai.operations import frqi_edge_detection

img = torch.zeros(8, 8)
img[:, 4:] = 1.0
edges = frqi_edge_detection(img, direction="both", wrap=False)
```

- `direction`: `"horizontal"`, `"vertical"` or `"both"` (the maximum of the two).
- `wrap=False` (default) zeroes the cyclic difference between the last and first pixel
  of each line.
- Edge strengths are differences of `s = sin(pi x / 2)`, the amplitude FRQI stores for
  each pixel. `s` is monotone and equals `x` at 0 and 1, so a black-to-white step gives
  exactly 1.
