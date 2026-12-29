---
html_theme.sidebar_secondary.remove: true
---

# Hanai

```{raw} html
<div class="hn-hero">
  <div class="hn-hero__text">
    <span class="hn-hero__badge">Beta · built on PennyLane and PyTorch</span>
    <h2 class="hn-hero__title">Quantum computer vision, <span class="hn-gradient">in PyTorch</span></h2>
    <p class="hn-hero__lead">
      Hanai brings quantum computing and classical machine learning together for images:
      quantum image encoders, quantum image operations, and quantum neural network layers
      that plug straight into your PyTorch models.
    </p>
    <div class="hn-hero__actions">
      <a class="hn-btn hn-btn--primary" href="getting-started.html">Get started</a>
      <a class="hn-btn hn-btn--ghost" href="tutorials/index.html">Tutorials</a>
      <a class="hn-btn hn-btn--ghost" href="guide/index.html">User guide</a>
      <a class="hn-btn hn-btn--ghost" href="api/index.html">API reference</a>
    </div>
    <div class="hn-install"><span class="hn-install__prompt">$</span> pip install hanai</div>
  </div>
  <div class="hn-hero__art" aria-hidden="true">
    <div class="hn-hero__glow"></div>
    <img class="dark-light" src="_static/logo-mark.svg" alt="">
  </div>
</div>
```

## What's inside

::::{grid} 1 2 3 3
:gutter: 3
:class-container: hn-features

:::{grid-item-card} {octicon}`image;1.4em` Image encoders
:link: guide/encoders
:link-type: doc

Load classical images into quantum states and decode them back: FRQI, NEQR, BRQI, GQIR,
Real Ket, qubit lattice, angle and amplitude encoding, with one shared contract.
:::

:::{grid-item-card} {octicon}`paintbrush;1.4em` Colour images
:link: guide/colour
:link-type: doc

Encode RGB and multi-channel images with MCQI, NCQI and QSMC, channel-first like
PyTorch tensors.
:::

:::{grid-item-card} {octicon}`sync;1.4em` Quantum image operations
:link: guide/operations
:link-type: doc

Geometric transforms, filtering and edge detection on encoded images, plus
segmentation, pattern search and watermarking on small images.
:::

:::{grid-item-card} {octicon}`cpu;1.4em` Quantum neural networks
:link: guide/qnn
:link-type: doc

`BaseQNN` turns a variational circuit into a `torch.nn.Module` with broadcast,
batched forward passes and autograd.
:::

:::{grid-item-card} {octicon}`apps;1.4em` Quanvolutional layers
:link: guide/layers
:link-type: doc

A drop-in quantum convolution: small circuits slide over the image like kernels,
inside any `nn.Sequential`.
:::

:::{grid-item-card} {octicon}`graph;1.4em` Resource estimates
:link: guide/resources
:link-type: doc

Count qubits, depth and two-qubit gates of every encoder and circuit before you run
it, and compare encoders side by side.
:::
::::

## Get started in a minute

`````{tab-set}
:class: hn-quickstart

````{tab-item} Install
```bash
pip install hanai
```

Hanai needs Python 3.11 or newer. See {doc}`installation` for pre-releases and
installing from source.
````

````{tab-item} Encode an image
```python
import numpy as np
import pennylane as qml
from hanai.encoders import FRQIEncoder

image = np.random.rand(4, 4)
encoder = FRQIEncoder()
wires = range(encoder.num_wires(image.shape))

@qml.qnode(qml.device("default.qubit"))
def circuit(img):
    encoder(img, wires)
    return encoder.measure(wires)

assert np.allclose(encoder.decode(circuit(image), image.shape), image)
```
````

````{tab-item} Train a quantum layer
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
````
`````

## Keep exploring

::::{grid} 1 2 4 4
:gutter: 3
:class-container: hn-links

:::{grid-item-card} {octicon}`rocket` Quick start
:link: quickstart
:link-type: doc

A tour of the five subpackages.
:::

:::{grid-item-card} {octicon}`mortar-board` Tutorials
:link: tutorials/index
:link-type: doc

Runnable notebooks, from your first quantum image to research experiments.
:::

:::{grid-item-card} {octicon}`milestone` Roadmap
:link: roadmap
:link-type: doc

What each version adds, up to 1.0.
:::

:::{grid-item-card} {octicon}`history` Changelog
:link: changelog
:link-type: doc

Every change, release by release.
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

getting-started
guide/index
tutorials/index
api/index
project
```
