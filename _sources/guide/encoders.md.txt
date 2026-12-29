# Encoding images

An encoder loads a classical image into a quantum state. Hanai's encoders all
implement {class}`hanai.encoders.ImageEncoder`, so you can swap one for another
without changing the rest of the circuit.

## The encoder contract

| Step | Call                              | What it does                                              |
|------|-----------------------------------|-----------------------------------------------------------|
| 1    | `encoder.num_wires(image.shape)`  | Number of wires the encoding needs                        |
| 2    | `encoder(image, wires)`           | Validates the input and queues the gates (inside a QNode) |
| 3    | `encoder.measure(wires)`          | The measurement `decode` understands (`qml.probs` by default) |
| 4    | `encoder.decode(result, shape)`   | Rebuilds an image from that measurement                   |

Conventions shared by every encoder:

- **Input**: one unbatched image with values in `[0, 1]`, as a NumPy array, a torch
  tensor or a nested list. Any shape works (`(H, W)`, `(C, H, W)`, a flat vector);
  `__call__` raises `ValueError` for values outside `[0, 1]` or a wrong wire count.
- **Pixel order**: the image is flattened row-major (C order). Pixel `k` of the
  flattened image is "position `k`".
- **Position register**: big-endian, so the first position wire is the most
  significant bit. For a square `2^n x 2^n` image, the first `n` position wires hold
  the row and the last `n` the column. Image sizes that are not a power of two are
  padded: positions past the last pixel stay empty.
- **Functional shortcuts**: `frqi_embedding(image, wires)` and friends build the
  encoder and call it once, when you do not need `decode`.
- **Batches**: `encoder(images, wires, batched=True)` encodes a stack of images in one
  circuit (see [Batches](#batches)).

For channel-aware colour encoders (MCQI, NCQI, QSMC/QSNC), see {doc}`colour`.

## Choosing an encoder

For an image of `N` pixels:

| Encoder              | Wires              | Stores a pixel as                          | Differentiable | Paper |
|----------------------|--------------------|--------------------------------------------|----------------|-------|
| `FRQIEncoder`        | `1 + ceil(log2 N)` | angle `(pi/2) x` on one colour qubit       | yes | Le, Dong, Hirota, 2011 |
| `NEQREncoder(q)`     | `q + ceil(log2 N)` | `q`-bit basis string, MSB first            | no  | Zhang, Lu, Gao, Wang, 2013 |
| `BRQIEncoder(q)`     | `1 + ceil(log2 q) + ceil(log2 N)` | one bit per (bit plane, position) address | no | [Li et al., 2018](https://doi.org/10.1109/ACCESS.2018.2871691) |
| `AngleEncoder`       | `N`                | rotation `pi x` on its own qubit           | yes | standard QML feature map |
| `AmplitudeEncoder`   | `ceil(log2 N)`     | amplitude `x / ||x||`                      | yes | QPIE, Yao et al., 2017 |
| `GQIREncoder(q)`     | `q + ceil(log2 H) + ceil(log2 W)` | `q`-bit basis string at its true `(y, x)` | no | Jiang, Abd-El-Atty, Wang, 2015 |
| `QUALPIEncoder(q)`   | `q + m + n` for `2^m` radii and `2^n` angles | `q`-bit basis string on a log-polar grid | no | Zhang, Lu, Gao, Xu, 2013 |
| `RealKetEncoder`     | `ceil(log2 H) + ceil(log2 W)` | amplitude `x / ||x||`, quadtree order | yes | Latorre, 2005 |
| `QubitLatticeEncoder(c)` | `c N`          | angle `(pi/2) x` on its own qubit, `c` copies | yes | Venegas-Andraca, Bose, 2003 |

Rules of thumb: amplitude encoding uses the fewest qubits but loses the overall
brightness (pass `norm` to `decode`); FRQI adds one qubit and keeps each pixel's value
independent; NEQR is exact and suits algorithms that compare or copy pixel values;
BRQI holds the same bits as NEQR in fewer qubits, with a deeper loading circuit;
angle encoding needs a qubit per pixel, so use it for patches or pooled features, as
{class}`~hanai.layers.QuanvolutionalLayer` does. GQIR is NEQR for images whose sides
are not powers of two, and QUALPI is GQIR on a log-polar resampling of the image, where
rotations and zooms become single shifts; Real Ket is amplitude encoding in an order that makes image
detail show up as entanglement between scales; the qubit lattice is the shallowest
circuit of all (depth 1) when you can afford a qubit per pixel.

State preparation is the expensive part of most quantum image algorithms: these
reference circuits use one multi-controlled gate per pixel (FRQI) or per set bit
(NEQR and BRQI), so circuit depth grows with the number of pixels. {doc}`resources` measures
that cost and compares every encoder on 4x4 and 8x8 images, and
{ref}`low-rank-encoders` trades a little accuracy for much shallower FRQI, NEQR and
amplitude circuits.

## FRQI

```{math}
|I\rangle = \frac{1}{\sqrt{2^n}} \sum_k \left(\cos\theta_k|0\rangle + \sin\theta_k|1\rangle\right)|k\rangle,
\qquad \theta_k = \frac{\pi}{2}x_k
```

Wire layout: `wires[0]` is the colour qubit, `wires[1:]` the position register.
The mapping is smooth, so gradients flow back to the pixels:

```python
import pennylane as qml
import torch
from hanai.encoders import FRQIEncoder

image = torch.rand(2, 2, requires_grad=True)
encoder = FRQIEncoder()
wires = range(encoder.num_wires(image.shape))     # 3 wires

@qml.qnode(qml.device("default.qubit"), interface="torch")
def circuit(x):
    encoder(x, wires)
    return qml.expval(qml.PauliZ(0))              # <Z> on the colour qubit

circuit(image).backward()
print(image.grad)                                  # d<Z>/d pixel
```

## NEQR

```{math}
|I\rangle = \frac{1}{\sqrt{2^n}} \sum_k |v_k\rangle|k\rangle,
\qquad v_k = \mathrm{round}\left(x_k (2^q - 1)\right)
```

Wire layout: `wires[:q]` is the intensity register (most significant bit first),
`wires[q:]` the position register. `intensity_bits=q` sets the number of grey levels
(default 8 bits, 256 levels). Decoding takes the most likely intensity at each
position, so it is exact on a simulator and on hardware needs only enough shots to see
each position once.

```python
import numpy as np
from hanai.encoders import NEQREncoder

image = np.array([[0.0, 1/3], [2/3, 1.0]])         # four grey levels
encoder = NEQREncoder(intensity_bits=2)
wires = range(encoder.num_wires(image.shape))       # 2 intensity + 2 position

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

assert np.allclose(encoder.decode(circuit(image), image.shape), image)
```

## BRQI (bit planes)

```{math}
|I\rangle = \frac{1}{\sqrt{2^{p+n}}} \sum_{l}\sum_{k} |b_{lk}\rangle|l\rangle|k\rangle,
\qquad p = \lceil\log_2 q\rceil
```

BRQI ([Li, Chen, Xia, Liang and Zhou, 2018](https://doi.org/10.1109/ACCESS.2018.2871691))
splits the image into its `q` bit planes and stores the bit `b_lk` of plane `l` at
position `k` on a single value qubit. An 8-bit `2^n x 2^n` image takes `2n + 4` qubits:
one value, three plane and `2n` position qubits. NEQR takes `2n + 8`.

Wire layout: `wires[0]` is the value qubit, the next `ceil(log2 q)` wires select the
plane (plane 0 is the most significant bit), and the rest is the position register.
Grey levels are rounded as in NEQR.

```python
from hanai.encoders import BRQIEncoder

image = np.array([[0.0, 1/3], [2/3, 1.0]])
encoder = BRQIEncoder(intensity_bits=2)
wires = range(encoder.num_wires(image.shape))       # 1 value + 1 plane + 2 position

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

assert np.allclose(encoder.decode(circuit(image), image.shape), image)
assert BRQIEncoder(8).num_wires((8, 8)) == 10       # 2n + 4 with n = 3
```

The saving in qubits is paid for elsewhere. Each shot returns one bit of one pixel, so
a full readout must see `q` times as many addresses as NEQR, and a bit that was never
observed decodes as 0. Loading is also deeper, because every gate is controlled on the
plane as well as the position: {doc}`resources` lists both encoders side by side.

## Angle encoding

Each pixel rotates its own qubit by `pi x` (`rotation="Y"` by default, or `"X"`), so
`<Z> = cos(pi x)`. `measure` returns one `PauliZ` expectation per wire and `decode`
inverts the cosine.

## Amplitude encoding

The L2-normalised, zero-padded image becomes the state's amplitudes. The norm is lost
in the state, so pass it back when decoding:

```python
from hanai.encoders import AmplitudeEncoder

image = np.random.rand(4, 4)
encoder = AmplitudeEncoder()
wires = range(encoder.num_wires(image.shape))       # 4 wires for 16 pixels

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

restored = encoder.decode(circuit(image), image.shape, norm=np.linalg.norm(image))
assert np.allclose(restored, image)
```

An all-black image cannot be amplitude-encoded (there is nothing to normalise) and
raises `ValueError`.

(low-rank-encoders)=
## Low-rank compression (FRQI, NEQR, QPIE)

Following *Schmidt Decomposition-Based Methods for Efficient Quantum Image Encoding*
([arXiv:2606.10874](https://arxiv.org/abs/2606.10874)), `FRQIEncoder`, `NEQREncoder`
and `AmplitudeEncoder` (QPIE) can prepare the closest **rank-`r`** approximation of
their state instead of the exact one. Cut the wires in two halves `A` and `B`; the
Schmidt decomposition of the state across the cut is

```{math}
|I\rangle = \sum_{i=1}^{R} \lambda_i |u_i\rangle_A |v_i\rangle_B ,
```

and keeping the `r` largest terms (renormalised) gives fidelity
`sum(lambda_i**2 for i <= r)` with the exact state. For FRQI the default cut separates
the colour qubit and row bits from the column bits, so the Schmidt coefficients are
essentially the singular values of the image, which fall off quickly for natural
images. The low-rank state is prepared with a circuit whose size depends on `r` and
the number of qubits, not on the number of pixels: FRQI depth drops by 95 to 99% at
ranks that keep the image recognisable.

```python
from hanai.encoders import FRQIEncoder

y, x = np.mgrid[0:1:8j, 0:1:8j]
image = 0.5 + 0.4 * np.sin(3 * x) * np.cos(2 * y)    # a smooth 8x8 image

encoder = FRQIEncoder(rank=2)                        # or FRQIEncoder(fidelity=0.99)
wires = range(encoder.num_wires(image.shape))        # same 7 wires as exact FRQI

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

approx = encoder.low_rank(image)                     # what will be prepared
print(approx.rank, approx.fidelity)                  # 2 terms, fidelity > 0.999
restored = encoder.decode(circuit(image), image.shape)
assert np.abs(restored - image).max() < 0.05
```

- `rank=r` keeps at most `r` terms; `fidelity=f` keeps the fewest terms that reach
  fidelity `f`; `split=` sets how many wires (from `wires[0]`) go into part `A`
  (default: half, rounded up). `encoder.compress(rank=r)` returns a compressed copy of
  an existing encoder, and `encoder.low_rank(image)` returns the
  {class}`~hanai.encoders.LowRankApproximation` (rank, fidelity, Schmidt
  coefficients, approximate state) without building a circuit.
- Wires, `measure` and `decode` are unchanged, so a compressed encoder is a drop-in
  replacement. NEQR still decodes the most likely grey level per pixel, so a moderate
  rank often decodes exactly.
- The circuit is computed from a classical SVD of the full state: compressed
  encoders are not differentiable with respect to the pixels and cannot batch.
- {func}`~hanai.encoders.low_rank_state_preparation` prepares a low-rank
  approximation of any statevector, and {func}`~hanai.resources.compression_tradeoff`
  measures depth against accuracy ({doc}`resources`).

The {doc}`/tutorials/low_rank_compression` tutorial walks through the spectrum, the
depth versus accuracy trade-off and why shallow circuits survive noise.

## GQIR (any image size)

```{math}
|I\rangle = \frac{1}{\sqrt{2^{h+w}}} \sum_{y=0}^{H-1}\sum_{x=0}^{W-1} |v_{yx}\rangle|y\rangle|x\rangle,
\qquad h = \lceil\log_2 H\rceil,\; w = \lceil\log_2 W\rceil
```

NEQR flattens the image into a single position register, so for a `3 x 5` image the
row and column are mixed together. GQIR gives each axis its own register, so `|y>`
and `|x>` are always the true coordinates, and positions outside the image stay
black. On `2^m x 2^n` images this is INEQR; on `2^n x 2^n` images it prepares exactly
the NEQR state. Images with more axes, such as `(C, H, W)`, get one register per axis.

Wire layout: `wires[:q]` is the intensity register, then one big-endian register per
axis. `registers(wires, shape)` splits a wire list for you:

```python
from hanai.encoders import GQIREncoder

image = np.random.rand(3, 5)                        # 3 rows, 5 columns
encoder = GQIREncoder(intensity_bits=4)
wires = range(encoder.num_wires(image.shape))       # 4 + 2 row + 3 column = 9
intensity, (rows, cols) = encoder.registers(wires, image.shape)

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

restored = encoder.decode(circuit(image), image.shape)
assert np.allclose(restored, np.round(image * 15) / 15)
```

(qualpi-log-polar-images)=
## QUALPI (log-polar images)

QUALPI (Zhang, Lu, Gao and Xu, 2013) stores an image sampled on a log-polar grid around
its centre: a `q`-bit intensity register, then an `m`-qubit log-radius register `|rho>`
and an `n`-qubit angle register `|theta>`. Radius `i` is
`min_radius * (max_radius / min_radius) ** (i / (radii - 1))` and angle `j` is
`2 pi j / angles`, counter-clockwise from the right. Because a rotation about the centre
only changes `theta` and a zoom only changes `log r`, both become one shift of a register:
{func}`~hanai.operations.qualpi_rotate` and {func}`~hanai.operations.qualpi_scale`.

The resampling is classical. {func}`~hanai.encoders.log_polar_sample` maps a Cartesian
`(H, W)` image to the `(radii, angles)` grid that `QUALPIEncoder` encodes (both powers of
two), and {func}`~hanai.encoders.log_polar_to_cartesian` maps a decoded log-polar image
back. The encoder round trip on the log-polar image is exact; the resampling is lossy
far from the centre.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import QUALPIEncoder, log_polar_sample
from hanai.operations import qualpi_rotate

image = np.zeros((15, 15))
image[:7, 8:] = 1.0  # top-right quadrant
log_polar = log_polar_sample(image, radii=4, angles=8, max_radius=7)

encoder = QUALPIEncoder(intensity_bits=1)
wires = list(range(encoder.num_wires(log_polar.shape)))  # 1 + 2 + 3

@qml.qnode(qml.device("default.qubit"))
def rotated():
    encoder(log_polar, wires)
    _, rho, theta = encoder.registers(wires, log_polar.shape)
    qualpi_rotate(theta, steps=2)  # 2 of 8 angular steps = 90 degrees
    return encoder.measure(wires)

turned = encoder.decode(rotated(), log_polar.shape)
assert np.allclose(turned, log_polar_sample(np.rot90(image), 4, 8, max_radius=7))
```

## Real Ket

Real Ket stores the normalised pixels as amplitudes, like amplitude encoding, but in
quadtree order: for a `2^n x 2^n` image, wires `2i` and `2i + 1` hold the row and
column bit of level `i`, so each pair of qubits chooses a quadrant and the next pair
zooms into it. The entanglement across the cut after the first `2i` wires measures
how much detail lies below that scale, which is the basis of Latorre's image
compression. Other sizes are padded per axis, and `wire_bits(shape)` lists which
`(axis, bit)` each wire holds. As with amplitude encoding, pass `norm` to `decode`:

```python
from hanai.encoders import RealKetEncoder

image = np.random.rand(4, 4)
encoder = RealKetEncoder()
print(encoder.wire_bits(image.shape))               # [(0, 1), (1, 1), (0, 0), (1, 0)]
wires = range(encoder.num_wires(image.shape))

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

restored = encoder.decode(circuit(image), image.shape, norm=np.linalg.norm(image))
assert np.allclose(restored, image)
```

## Qubit lattice

Each pixel gets its own qubit in the state `cos(pi x/2)|0> + sin(pi x/2)|1>`, the same
state as FRQI's colour qubit but with no position register. Preparation is one `RY`
per qubit. One qubit only gives its pixel statistically, so `copies=c` stores `c`
copies of the lattice and `decode` averages them: `c` copies at `s` shots behave like
`c * s` shots. `lattice(wires, shape)` returns the wires shaped like the image, so
neighbouring pixels are easy to address:

```python
from hanai.encoders import QubitLatticeEncoder

image = np.random.rand(2, 3)
encoder = QubitLatticeEncoder(copies=2)
wires = range(encoder.num_wires(image.shape))       # 2 copies x 6 pixels = 12
grid = encoder.lattice(wires, image.shape)          # grid[copy, y, x] -> wire

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)                   # one qml.probs per wire

assert np.allclose(encoder.decode(circuit(image), image.shape), image)
```

## Batches

Encoders whose circuit has the same gates for every image (only the angles change)
encode a whole batch at once with `batched=True`. The first axis of the input is the
batch, the wires are the wires of one image, and PennyLane's
[parameter broadcasting](https://docs.pennylane.ai/en/stable/introduction/circuits.html#parameter-broadcasting-in-qnodes)
runs the circuit once per image and stacks the results. `decode_batch` splits them
again:

```python
images = np.random.rand(8, 4, 4)                     # a batch of eight 4x4 images
encoder = FRQIEncoder()
wires = range(encoder.num_wires(images.shape[1:]))   # wires for one image: 5

@qml.qnode(qml.device("default.qubit"))
def batch_circuit(x):
    encoder(x, wires, batched=True)
    return encoder.measure(wires)

restored = encoder.decode_batch(batch_circuit(images), images.shape[1:])
assert restored.shape == (8, 4, 4) and np.allclose(restored, images)
```

`decode_batch` passes keyword arguments to `decode`; a list or 1-D array with one value
per image is split, as for the norms of an amplitude encoding:
`decode_batch(result, shape, norm=np.linalg.norm(images.reshape(8, -1), axis=1))`.

| Batches (`supports_batching`)                                     | One image at a time    |
|-------------------------------------------------------------------|------------------------|
| FRQI, MCQI, QSMC/QSNC, amplitude, Real Ket, angle, qubit lattice  | NEQR, BRQI, GQIR, NCQI |

The basis encodings place one multi-controlled gate per set bit, so their circuits
differ from image to image and `batched=True` raises `NotImplementedError`: loop over
the images instead.

## Reading an image from a statevector

On a simulator, {func}`~hanai.encoders.state_to_image` turns a `qml.state()` result
back into an image, using the encoder's own `measure` and `decode`. That is handy to
check what an operation did to an encoded image:

```python
from hanai.encoders import state_to_image
from hanai.operations import frqi_position_registers, rotate_90

image = np.random.rand(4, 4)
encoder = FRQIEncoder()
wires = list(range(encoder.num_wires(image.shape)))

@qml.qnode(qml.device("default.qubit"))
def rotated(img):
    encoder(img, wires)
    rotate_90(*frqi_position_registers(wires))
    return qml.state()

assert np.allclose(state_to_image(encoder, rotated(image), image.shape), np.rot90(image))
```

Extra keyword arguments go to `decode`, such as `norm=` for amplitude and Real Ket
encodings.

## Writing a new encoder

Subclass {class}`~hanai.encoders.ImageEncoder` and implement `num_wires`, `encode` and
`decode`; override `measure` if `qml.probs` is not what `decode` needs, and set
`differentiable = False` for basis encodings. `__call__` already validates the image
and the wire count. The helper `_position_qubits(shape)` returns
`ceil(log2(num_pixels))` (at least 1).

To support batches, set `supports_batching = True` and, in `encode`, read the pixels
with `self._pixels(image)` and the shape of one image with `self._image_shape(image)`.
For a batch, `self._pixels(image)` has shape `(num_pixels, batch)`, so
`self._pixels(image)[k]` is a broadcast parameter that any rotation gate accepts.
