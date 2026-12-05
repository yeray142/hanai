# Encoding colour images

The encoders in {doc}`encoders` take an image of any shape and flatten it, so a colour
image works with them too, but each channel sample becomes an independent pixel. The
colour encoders below know about channels: they keep the channel axis apart from the
pixel position, the way the colour representations in the literature do.

They follow the same {class}`~hanai.encoders.ImageEncoder` contract
(`num_wires`, `__call__`, `measure`, `decode`), with two extra conventions:

- **Channel-first input**: `MCQIEncoder` and `NCQIEncoder` expect shape `(C, H, W)`
  (or `(C, N)`), values in `[0, 1]`, like a torch image tensor. Use
  `np.moveaxis(image, -1, 0)` on an `(H, W, C)` array. A shape without a channel axis
  raises `ValueError`.
- **Any number of channels**: RGB (`C = 3`) and RGBa (`C = 4`) are the usual cases, but
  any `C` works. A one-channel MCQI image is exactly FRQI, and a one-channel NCQI image
  is exactly NEQR.

## Choosing a colour encoder

For an image of `C` channels and `N` pixels per channel, with `n = ceil(log2 N)`:

| Encoder            | Wires                      | Stores a pixel as                                   | Differentiable | Paper |
|--------------------|----------------------------|-----------------------------------------------------|----------------|-------|
| `MCQIEncoder`      | `1 + ceil(log2 C) + n`     | one angle `(pi/2) x` per channel, selected by a channel register | yes | Sun, Iliyasu, Yan, Dong, Hirota, 2011 |
| `NCQIEncoder(q)`   | `C q + n`                  | `q` bits per channel, all channels side by side     | no  | Sang, Wang, Niu, 2017 |
| `QSMCEncoder`      | `2 + ceil(log2 (C N))`     | colour angle plus a coordinate angle                | yes | Li et al., 2014 |

For an RGB `4 x 4` image that is 7 wires for MCQI, `3q + 4` for NCQI (10 with
`q = 2`, 28 with the default `q = 8`) and 8 for QSMC/QSNC. MCQI is the compact,
differentiable choice and the one to use inside a trainable model. NCQI is exact, and
suits algorithms that compare, copy or threshold colour values, but 8-bit RGB needs 24
colour qubits, more than a statevector simulator handles: simulate with a small
`intensity_bits`.

## MCQI

```{math}
|I\rangle = \frac{1}{\sqrt{2^{c+n}}} \sum_k \sum_j
\left(\cos\theta_{jk}|0\rangle + \sin\theta_{jk}|1\rangle\right)|j\rangle|k\rangle,
\qquad \theta_{jk} = \frac{\pi}{2}x_{jk}
```

Wire layout: `wires[0]` is the colour qubit, the next `ceil(log2 C)` wires the channel
register `|j>`, the rest the position register `|k>` (row then column). For RGB the
fourth channel slot (alpha in the original RGBa paper) stays at angle 0.

```python
import numpy as np
import pennylane as qml
from hanai.encoders import MCQIEncoder

image = np.random.rand(3, 4, 4)                      # RGB, channel first
encoder = MCQIEncoder()
wires = range(encoder.num_wires(image.shape))        # 1 colour + 2 channel + 4 position

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

assert np.allclose(encoder.decode(circuit(image), image.shape), image)
```

## NCQI

```{math}
|I\rangle = \frac{1}{\sqrt{2^n}} \sum_k |R_k\rangle|G_k\rangle|B_k\rangle|k\rangle,
\qquad R_k = \mathrm{round}\left(x_{0k}(2^q - 1)\right), \dots
```

Wire layout: `wires[:C*q]` is the colour register, channel 0 (red) first and each
channel's bits most significant first; `wires[C*q:]` is the position register. As with
NEQR, decoding takes the most likely colour word at each position:

```python
from hanai.encoders import NCQIEncoder

image = np.random.rand(3, 4, 4)
encoder = NCQIEncoder(intensity_bits=2)              # 4 levels per channel
wires = range(encoder.num_wires(image.shape))        # 6 colour + 4 position

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

levels = 2 ** 2 - 1
assert np.allclose(encoder.decode(circuit(image), image.shape), np.rint(image * levels) / levels)
```

## QSMC and QSNC

```{math}
|I\rangle = \frac{1}{\sqrt{2^n}} \sum_k
\left(\cos\varphi_k|0\rangle + \sin\varphi_k|1\rangle\right)
\left(\cos\theta_k|0\rangle + \sin\theta_k|1\rangle\right)|k\rangle,
\qquad \varphi_k = \frac{\pi}{2}x_k,\quad \theta_k = \frac{\pi}{2}\frac{k}{N-1}
```

QSMC stores the colour as an angle, QSNC stores the pixel's coordinate as a second
angle, so each colour comes with its own coordinate. Wire layout: `wires[0]` is the
colour qubit, `wires[1]` the coordinate qubit, `wires[2:]` the position register. The
image is flattened like FRQI, so a `(C, H, W)` colour image gets one coordinate per
channel sample. `decode` returns the colours and `decode_coordinates` the coordinates:

```python
from hanai.encoders import QSMCEncoder

image = np.random.rand(4, 4)
encoder = QSMCEncoder()
wires = range(encoder.num_wires(image.shape))        # 1 colour + 1 coordinate + 4 position

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

probs = circuit(image)
assert np.allclose(encoder.decode(probs, image.shape), image)
assert (encoder.decode_coordinates(probs, image.shape).ravel() == np.arange(16)).all()
```

The paper does not fix how colours and coordinates map to angles; Hanai uses the linear
maps above, which put both in `[0, pi/2]`.
