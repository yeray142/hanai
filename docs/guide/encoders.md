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

For channel-aware colour encoders (MCQI, NCQI, QSMC/QSNC), see {doc}`colour`.

## Choosing an encoder

For an image of `N` pixels:

| Encoder              | Wires              | Stores a pixel as                          | Differentiable | Paper |
|----------------------|--------------------|--------------------------------------------|----------------|-------|
| `FRQIEncoder`        | `1 + ceil(log2 N)` | angle `(pi/2) x` on one colour qubit       | yes | Le, Dong, Hirota, 2011 |
| `NEQREncoder(q)`     | `q + ceil(log2 N)` | `q`-bit basis string, MSB first            | no  | Zhang, Lu, Gao, Wang, 2013 |
| `AngleEncoder`       | `N`                | rotation `pi x` on its own qubit           | yes | standard QML feature map |
| `AmplitudeEncoder`   | `ceil(log2 N)`     | amplitude `x / ||x||`                      | yes | QPIE, Yao et al., 2017 |

Rules of thumb: amplitude encoding uses the fewest qubits but loses the overall
brightness (pass `norm` to `decode`); FRQI adds one qubit and keeps each pixel's value
independent; NEQR is exact and suits algorithms that compare or copy pixel values;
angle encoding needs a qubit per pixel, so use it for patches or pooled features, as
{class}`~hanai.layers.QuanvolutionalLayer` does.

State preparation is the expensive part of most quantum image algorithms: these
reference circuits use one multi-controlled gate per pixel (FRQI) or per set bit
(NEQR), so circuit depth grows with the number of pixels. {doc}`resources` measures
that cost and compares every encoder on 4x4 and 8x8 images.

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

## Writing a new encoder

Subclass {class}`~hanai.encoders.ImageEncoder` and implement `num_wires`, `encode` and
`decode`; override `measure` if `qml.probs` is not what `decode` needs, and set
`differentiable = False` for basis encodings. `__call__` already validates the image
and the wire count. The helper `_position_qubits(shape)` returns
`ceil(log2(num_pixels))` (at least 1).
