# Quanvolutional layer

{class}`hanai.layers.QuanvolutionalLayer` is the quanvolutional layer of Henderson,
Shakya, Pradhan and Cook, "Quanvolutional Neural Networks: Powering Image Recognition
with Quantum Circuits" (2019, arXiv:1904.04767), built on {class}`~hanai.qnn.BaseQNN`.

A small quantum circuit slides over the image like a convolution kernel:

1. Each `k x k` patch, over all input channels, is angle-encoded with one qubit per
   pixel: pixel `p` becomes `RY(input_scale * p)`, so `C * k * k` qubits in all.
2. A variational block (`StronglyEntanglingLayers` or `BasicEntanglerLayers`) mixes
   the qubits.
3. `PauliZ` is measured on every qubit, so the layer outputs `C * k * k` channels with
   values in `[-1, 1]`.

All patches of all images go through the circuit in one broadcast call (patches are
extracted with `F.unfold`), not one circuit call per patch.

## Shapes

- Input: `(B, C, H, W)` with values in `[0, 1]`.
- Output: `(B, C * k * k, H_out, W_out)` with
  `H_out = (H - k) // stride + 1` (as `nn.Conv2d` with no padding), and the same for
  `W_out`. `layer.out_channels` holds `C * k * k`.

## Parameters

| Argument       | Default                | Meaning                                                              |
|----------------|------------------------|----------------------------------------------------------------------|
| `in_channels`  | `1`                    | input channels `C`                                                   |
| `kernel_size`  | `2`                    | patch side `k`                                                       |
| `stride`       | `kernel_size`          | window stride (non-overlapping patches, as in the paper)             |
| `n_layers`     | `1`                    | variational layers                                                   |
| `ansatz`       | `"strongly_entangling"`| or `"basic_entangler"` (1 angle per qubit per layer, closer to the paper's random circuits) |
| `trainable`    | `True`                 | `False` freezes the random circuit: a fixed quantum feature map, the paper's setting |
| `input_scale`  | `pi`                   | encoding angle per unit of pixel value                               |
| `device_name`  | `"default.qubit"`      | any PennyLane device, e.g. `"lightning.qubit"`                       |
| `diff_method`  | `"best"`               | QNode differentiation method                                         |

Qubit count grows as `C * k * k`: a 2x2 kernel on a grayscale image needs 4 qubits, a
3x3 kernel on RGB needs 27, which is slow to simulate.

## Usage

```python
import torch
import torch.nn as nn
from hanai.layers import QuanvolutionalLayer

layer = QuanvolutionalLayer(in_channels=1, kernel_size=2)
print(layer)
# QuanvolutionalLayer(in_channels=1, out_channels=4, kernel_size=2, stride=2,
#                     n_layers=1, ansatz='strongly_entangling') ...
layer(torch.rand(2, 1, 8, 8)).shape            # (2, 4, 4, 4)

# Overlapping windows and a frozen circuit
frozen = QuanvolutionalLayer(kernel_size=2, stride=1, ansatz="basic_entangler",
                             n_layers=2, trainable=False)
frozen(torch.rand(2, 1, 6, 6)).shape           # (2, 4, 5, 5)
```

With `trainable=False` the outputs never change, so compute the quantum features once
(under `torch.no_grad()`) and train only the classical head on them. That is what
the MNIST example script in {doc}`/tutorials/index` does by default, and it is much faster than recomputing the circuit
every epoch.

For speed, use `device_name="lightning.qubit", diff_method="adjoint"`.

## Roadmap

Planned for Beta v0.4: padding and multi-channel options, QCCNN and QCNN layers, and a
generalised `BaseQNN` so that any encoder plus ansatz becomes a module (see the
{doc}`/roadmap`).
