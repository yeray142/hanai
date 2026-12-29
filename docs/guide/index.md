# User guide

Each page explains one part of Hanai, with runnable examples. Every code block on these
pages is executed by the test suite, so it matches the current release.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {octicon}`image;1.4em` Encoding images
:link: encoders
:link-type: doc

The encoder contract and the grey-scale encoders: FRQI, NEQR, BRQI, GQIR, Real Ket, qubit
lattice, angle and amplitude.
:::

:::{grid-item-card} {octicon}`paintbrush;1.4em` Encoding colour images
:link: colour
:link-type: doc

MCQI, NCQI and QSMC for multi-channel images.
:::

:::{grid-item-card} {octicon}`sync;1.4em` Image operations
:link: operations
:link-type: doc

Geometric transforms, edge detection, image analysis, watermarking and scrambling.
:::

:::{grid-item-card} {octicon}`cpu;1.4em` Quantum neural networks
:link: qnn
:link-type: doc

Build PyTorch models on `BaseQNN`.
:::

:::{grid-item-card} {octicon}`apps;1.4em` Quanvolutional layer
:link: layers
:link-type: doc

A quantum convolution layer for image models.
:::

:::{grid-item-card} {octicon}`graph;1.4em` Resource counts
:link: resources
:link-type: doc

Qubits, depth and gate counts of encoders and circuits.
:::
::::

```{toctree}
:hidden:

encoders
colour
operations
qnn
layers
resources
```
