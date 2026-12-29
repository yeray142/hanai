# API reference

Every public class and function of Hanai, organised by subpackage. Each name has
exactly **one import path**: import from the subpackage, as in
`from hanai.encoders import FRQIEncoder`, never from the module that defines it.
Module files may move between releases; subpackage exports will not without a
changelog entry.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {octicon}`image;1.4em` hanai.encoders
:link: encoders
:link-type: doc

The `ImageEncoder` contract, nine grey-scale and three colour encoders, functional
shortcuts and `state_to_image`.
:::

:::{grid-item-card} {octicon}`sync;1.4em` hanai.operations
:link: operations
:link-type: doc

Geometric transforms, filtering, edge detection, morphology, segmentation, matching,
watermarking and register helpers.
:::

:::{grid-item-card} {octicon}`cpu;1.4em` hanai.qnn
:link: qnn
:link-type: doc

`BaseQNN`: describe a circuit in three stages and get a batched, differentiable
`torch.nn.Module`.
:::

:::{grid-item-card} {octicon}`apps;1.4em` hanai.layers
:link: layers
:link-type: doc

Ready-made quantum layers for PyTorch models, starting with `QuanvolutionalLayer`.
:::

:::{grid-item-card} {octicon}`graph;1.4em` hanai.resources
:link: resources
:link-type: doc

Qubits, depth and gate counts of encoders and circuits, and comparison tables.
:::
::::

## Conventions used throughout

| Topic | Convention |
|-------|------------|
| Pixel values | Floats in `[0, 1]`; encoders raise `ValueError` outside that range. |
| Image layout | Any shape for grey-scale encoders; colour encoders take channel-first `(C, H, W)`, as PyTorch does. Images are flattened row-major. |
| Wire order | Registers are big-endian (most significant bit on the first wire), matching PennyLane's basis-state order. Each encoder's page lists its wire layout. |
| Arrays | NumPy arrays, PyTorch tensors or anything PennyLane accepts. Decoders return NumPy arrays. |
| Batches | Encoders with `supports_batching` take `batched=True`, a batch axis first, and run the batch in one broadcast circuit execution. |

```{toctree}
:hidden:
:maxdepth: 2

encoders
operations
qnn
layers
resources
```
