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

## Colour and channel operations

FRQI and MCQI store each pixel (each channel of a pixel, for MCQI) as an angle
`theta = (pi/2) x` on one colour qubit, so a rotation of that qubit changes every pixel
at once. `colour_transform(colour_wire, shift)` applies `RY(pi * shift)`, mapping `x` to
`x + shift` while the result stays in `[0, 1]` (past an end the angle folds back). For
MCQI, pass one shift per channel and the channel register: each rotation is controlled
on its channel index.

`swap_channels(channel_wires, permutation)` reorders channels like `image[permutation]`.
Give the MCQI channel register (one small permutation unitary) or the list of NCQI
channel registers (`SWAP` gates only).

```python
import numpy as np
import pennylane as qml
from hanai.encoders import MCQIEncoder
from hanai.operations import colour_transform, swap_channels

image = 0.25 + 0.5 * np.random.default_rng(0).random((3, 2, 2))  # RGB, 2x2
encoder = MCQIEncoder()
wires = list(range(encoder.num_wires(image.shape)))  # colour, 2 channel, 2 position
channels = wires[1:3]

@qml.qnode(qml.device("default.qubit"))
def recoloured():
    encoder(image, wires)
    colour_transform(wires[0], [0.2, 0.0, -0.2], channel_wires=channels)  # warmer
    swap_channels(channels, [2, 1, 0])                                     # RGB -> BGR
    return encoder.measure(wires)

expected = (image + np.array([0.2, 0.0, -0.2])[:, None, None])[[2, 1, 0]]
assert np.allclose(encoder.decode(recoloured(), image.shape), expected)
```

## Fourier, Hadamard and wavelet transforms

A unitary `U` on the row register and `V` on the column register turn the matrix of
amplitudes `A` into `U A V^T`. On an amplitude-encoded image (`AmplitudeEncoder`, or
`qml.AmplitudeEmbedding`) that is a 2D image transform:

| Function                                   | Result on the amplitudes                             |
|--------------------------------------------|------------------------------------------------------|
| `image_qft(rows, cols, inverse=False)`     | `np.fft.fft2(A, norm="ortho")` (`ifft2` when inverse) |
| `hadamard_transform(rows, cols)`           | Walsh-Hadamard, `H A H^T`                             |
| `haar_wavelet(rows, cols, levels=1)`       | orthonormal 2D Haar transform, Mallat order          |
| `d4_wavelet(rows, cols, levels=1)`         | Daubechies D4 with periodic edges, Mallat order      |

Each wavelet level is one gate on the least significant qubit (a Hadamard for Haar;
two rotations around a cyclic decrement for D4, after Fijany and Williams, 1998) and a
cyclic rotation of the qubits that moves the averages to the first half of the axis.
Further levels act on the approximation block, controlled on the leading qubits being
0. Pass an empty register to transform one axis only; images need not be square.

```python
import numpy as np
import pennylane as qml
from hanai.operations import haar_wavelet

image = np.random.default_rng(1).random((4, 4))

@qml.qnode(qml.device("default.qubit"))
def coefficients():
    qml.AmplitudeEmbedding(image.ravel(), wires=range(4), normalize=True)
    haar_wavelet([0, 1], [2, 3])
    return qml.state()

w = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1]]) / np.sqrt(2)
expected = w @ (image / np.linalg.norm(image)) @ w.T
assert np.allclose(coefficients().reshape(4, 4), expected)
```

## Low-pass and high-pass filtering

`low_pass(rows, cols, cutoff, work_wires)` keeps the frequencies with `|f_y| <= cutoff`
and `|f_x| <= cutoff` (a box; pass `(row_cutoff, col_cutoff)` for a rectangle);
`high_pass` keeps the rest. The circuit is a 2D QFT, two flags marking the pass band
along each axis (a few multi-controlled `X` gates from binary comparisons), a Toffoli
into a result wire that is post-selected, the flags uncomputed, and the inverse QFT.
Pass three fresh work wires. The state is proportional to
`np.fft.ifft2(np.fft.fft2(image) * mask)` and post-selection keeps the share of the
energy in the kept band, so return probabilities.

```python
import numpy as np
import pennylane as qml
from hanai.operations import low_pass

image = np.random.default_rng(2).random((8, 8))

@qml.qnode(qml.device("default.qubit"))
def smooth():
    qml.AmplitudeEmbedding(image.ravel(), wires=range(6), normalize=True)
    low_pass([0, 1, 2], [3, 4, 5], cutoff=1, work_wires=[6, 7, 8])
    return qml.probs(wires=range(6))

keep = np.abs(np.fft.fftfreq(8, 1 / 8)) <= 1
ref = np.fft.ifft2(np.fft.fft2(image) * np.outer(keep, keep)).real
assert np.allclose(smooth(), (ref ** 2 / np.sum(ref ** 2)).ravel())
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

## Fully quantum edge detection on NEQR

NEQR stores every pixel value exactly in its intensity register, so edges can be found
with reversible arithmetic instead of amplitude interference. This follows Sun, "A Fully
Quantum Algorithm for Image Edge Detection" (arXiv:2604.23535, 2026). For each axis and
each of the two neighbours `p + e` along it, the circuit

1. loads `I(p + e)` into a second register: a cyclic shift of the position register,
   the NEQR oracle, and the inverse shift;
2. subtracts `I(p)` exactly with a two's-complement Cuccaro ripple-carry adder, keeping
   the sign in its own qubit;
3. thresholds in place with the **Quantum Partitioning Algorithm**
   ({func}`~hanai.operations.quantum_partition`): an ancilla in `|+>` gets a phase flip
   from one multi-controlled `Z` per block of values `>= T`, then a Hadamard;
4. uncomputes the difference and the neighbour register.

A pixel is an edge when a neighbour is brighter by at least `T` grey levels, so edges
sit on the darker side of every step, as with the paper's direction-aware shift. The
flags are ORed into one output qubit; positions measured with `output = 1` are the edges.

```python
import numpy as np
from hanai.operations import neqr_edge_detection

img = np.zeros((4, 4))
img[1:3, 1:3] = 1.0  # a bright square
edges = neqr_edge_detection(img, threshold=0.5, intensity_bits=2)
assert edges.sum() == 8 and not edges[1:3, 1:3].any()  # the dark ring around it
```

- `threshold` is a fraction of full scale, rounded up to whole grey levels.
- `direction` and `wrap` work as in `frqi_edge_detection`; with `wrap=False` a boundary
  qubit switches off comparisons across the border.
- {func}`~hanai.operations.neqr_edge_detector` is the circuit itself, to use after your
  own `NEQREncoder` call; it needs `neqr_edge_num_work_wires(q, direction, wrap)` fresh
  wires (`q + 8` for both axes without wrapping) and returns the output wire.
- The result is binary and exact, unlike QHED's amplitude-based strengths, but the
  circuit needs `log2(H W) + 2q + 8` qubits, so simulate small images with small `q`.

## Sobel and Laplacian edge detection

`convolve(rows, cols, kernel, work_wires)` correlates an amplitude-encoded image with a
small kernel, with cyclic borders: a linear combination of unitaries over one
controlled `translate` per non-zero entry. An index register of `ceil(log2 T)` work
wires is prepared with `sqrt(|w_t| / W)`, negative weights get a sign flip, and the
index is post-selected on `|0...0>`. The probabilities on the position wires are
`G**2 / sum(G**2)`, with `G` the correlation.

`qsobel(rows, cols, work_wires)` applies both Sobel kernels at once with a direction
qubit (`work_wires[0]`, then three index wires): its `0` branch holds `Gx`, its `1`
branch `Gy`, so summing over it gives the squared gradient magnitude. The original
QSobel (Zhang et al., 2015) works on NEQR with eight shifted copies of the image and
quantum arithmetic; with the image in the amplitudes the same operator needs only four
extra qubits. `laplacian_edge_detection(rows, cols, work_wires, diagonals=False)` uses
the 4-neighbour Laplacian (three work wires) or the 8-neighbour one (four).

```python
import numpy as np
import pennylane as qml
from hanai.operations import qsobel

image = np.zeros((8, 8))
image[2:6, 2:6] = 1.0  # a bright square

@qml.qnode(qml.device("default.qubit"))
def sobel():
    qml.AmplitudeEmbedding(image.ravel(), wires=range(6), normalize=True)
    qsobel([0, 1, 2], [3, 4, 5], work_wires=[6, 7, 8, 9])
    return qml.probs(wires=[6, *range(6)])

magnitude = sobel().reshape(2, 8, 8).sum(axis=0)
assert np.isclose(magnitude[4, 4], 0.0) and magnitude[1, 3] > 0  # flat inside, edge outside
```

## Median denoising on NEQR

{func}`~hanai.operations.neqr_median_filter` rounds to four grey levels and takes a
three-pixel median along one axis. Each endpoint wraps to the opposite end.

```python
import numpy as np
from hanai.operations import neqr_median_filter

image = np.array([[0, 1, 0, 0], [1, 1, 0, 1]], dtype=float)
filtered = neqr_median_filter(image, axis=1)
np.testing.assert_equal(filtered, [[0, 0, 0, 0], [1, 1, 1, 1]])
```

This small simulator example uses a line of three pixels. A full 3 by 3
neighbourhood would need nine values. Even running the filter along both axes
usually gives a different result from that nine-value median.

For a custom circuit, {func}`~hanai.operations.quantum_median3` sorts three
big-endian two-bit registers with three compare-exchanges. Each checks the
leading bits, breaks ties with the low bits and swaps on a strict inversion.
The four clean work wires hold a reusable scratch bit and three swap flags.
Keep the flags until you reverse the computation. See the
{doc}`worked example </tutorials/median_denoising>` for a superposition test.
