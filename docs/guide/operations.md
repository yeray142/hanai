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

## Full translation

`translate` wraps pixels round the edges. `translate_full(row_wires, col_wires,
pixel_wires, work_wires, rows=0, cols=0)` drops them instead and fills the uncovered
band with black, the non-cyclic translation of Wang et al. (2015). After the cyclic
shift, one flag wire per axis marks the positions that wrapped (at most `log2 N`
multi-controlled `X` gates, from a binary comparison with the shift), and the pixel
wires are swapped into fresh garbage wires there. Pass the colour qubit (FRQI) or the
intensity register (NEQR, GQIR, QUALPI) as `pixel_wires`, and `len(pixel_wires) + 2`
fresh `work_wires`. Measure only the encoder's wires: the work wires are traced out.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import FRQIEncoder
from hanai.operations import frqi_position_registers, translate_full

image = np.arange(16).reshape(4, 4) / 15
encoder = FRQIEncoder()
wires = list(range(5))
work = [5, 6, 7]  # row flag, column flag, garbage for the colour qubit

@qml.qnode(qml.device("default.qubit"))
def shifted():
    encoder(image, wires)
    translate_full(*frqi_position_registers(wires), wires[:1], work, rows=1, cols=-2)
    return encoder.measure(wires)

expected = np.zeros_like(image)
expected[1:, :2] = image[:3, 2:]
assert np.allclose(encoder.decode(shifted(), image.shape), expected)
```

Amplitude encodings have no pixel wires to blank, so they only support `translate`.

## Scaling by powers of two

Position registers are big-endian, so the low-order qubits of an axis pick a pixel
inside a block of neighbours.

- `scale_up(new_row_wires, new_col_wires)` puts fresh wires in `|+>` with one Hadamard
  each. Read the image back with the new wires appended to their axis (after the old
  register): each pixel becomes a `2^a x 2^b` block, the same as
  `np.kron(image, np.ones((2**a, 2**b)))`. No post-selection is needed.
- `scale_down(row_wires, col_wires, rows=2, cols=2, offset=(0, 0))` measures the
  low-order qubits with post-selection on `offset`, keeping
  `image[oy::rows, ox::cols]`, and returns the kept registers. It succeeds on a fraction
  `1 / (rows * cols)` of the shots; PennyLane renormalises on a simulator, and
  `qml.state()` is not available after post-selection, so return probabilities.

Both work on FRQI, NEQR, GQIR, QUALPI and amplitude encodings.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import NEQREncoder
from hanai.operations import neqr_position_registers, scale_down, scale_up

image = np.array([[0.0, 1/3], [2/3, 1.0]])
encoder = NEQREncoder(intensity_bits=2)
wires = list(range(encoder.num_wires(image.shape)))  # intensity 0-1, row 2, column 3

@qml.qnode(qml.device("default.qubit"))
def enlarged():
    encoder(image, wires)
    scale_up([4], [5])
    return encoder.measure([0, 1, 2, 4, 3, 5])  # old row bit, new row bit, then columns

big = encoder.decode(enlarged(), (4, 4))
assert np.allclose(big, np.kron(image, np.ones((2, 2))))

@qml.qnode(qml.device("default.qubit"))
def shrunk():
    encoder(big, list(range(6)))
    rows, cols = scale_down(*neqr_position_registers(range(6), 2), offset=(1, 1))
    return encoder.measure([0, 1, *rows, *cols])

assert np.allclose(encoder.decode(shrunk(), (2, 2)), image)
```

## Arbitrary rotation and zoom of QUALPI images

On a {class}`~hanai.encoders.QUALPIEncoder` image (see {ref}`the QUALPI section of the
encoder guide <qualpi-log-polar-images>`), `qualpi_rotate(theta_wires, steps)` turns the
image counter-clockwise by `steps * 360 / 2^n` degrees with one adder on the angle
register, so any multiple of the angular step costs the same. `qualpi_scale(rho_wires,
steps, pixel_wires, work_wires)` zooms by the grid's radial ratio to the power `steps`
by shifting the radius register, filling the uncovered rings with black like
`translate_full` (it needs `len(pixel_wires) + 1` work wires).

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
