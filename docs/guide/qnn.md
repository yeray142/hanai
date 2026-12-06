# Quantum neural networks with BaseQNN

{class}`hanai.qnn.BaseQNN` turns a circuit description into a `torch.nn.Module`. You
describe the circuit in three stages and the base class does the rest: it builds one
QNode, wraps it in `qml.qnn.TorchLayer`, registers the circuit weights as PyTorch
parameters, and evaluates a whole batch in a single broadcast circuit execution.

## The three stages

| Method you implement          | Receives                          | Does                                          |
|-------------------------------|-----------------------------------|-----------------------------------------------|
| `_encoding_layer(x)`          | batched input, `(batch, n_features)` | loads the data (angle embedding, ...)       |
| `_variational_layer(params)`  | the trainable weights             | the parameterised ansatz                      |
| `_measurement_layer()`        | nothing                           | returns one measurement or a list of them     |

`weight_shapes()` declares the weight tensor. The default is
`{"weights": (n_layers, n_qubits, 3)}`, one `qml.Rot` worth of angles per qubit per
layer, which matches `qml.StronglyEntanglingLayers`.

The constructor takes `n_qubits`, `n_layers`, `device_name` (default
`"default.qubit"`), `diff_method` (default `"best"`) and `interface` (default
`"torch"`).

## A minimal model

```python
import pennylane as qml
import torch
from hanai.qnn import BaseQNN

class TinyClassifier(BaseQNN):
    def _encoding_layer(self, x):
        qml.AngleEmbedding(x, wires=range(self.n_qubits), rotation="Y")

    def _variational_layer(self, params):
        qml.StronglyEntanglingLayers(params, wires=range(self.n_qubits))

    def _measurement_layer(self):
        return qml.expval(qml.PauliZ(0))

model = TinyClassifier(n_qubits=4, n_layers=2)     # 2 * 4 * 3 = 24 parameters
out = model(torch.rand(8, 4))                      # shape (8,)
out.sum().backward()                               # gradients on model.quantum_layer.weights
```

One measurement gives an output of shape `(batch,)`; a list of `m` measurements gives
`(batch, m)`.

## Rules for subclasses

- **Index features along the last axis.** Inputs arrive batched, so write `x[..., i]`,
  not `x[i]`, and use operations that support PennyLane parameter broadcasting
  (`qml.RX`, `qml.RY`, `qml.AngleEmbedding`, ...).
- **Set attributes before calling `super().__init__`** if `weight_shapes()` or the
  circuit needs them: the base constructor builds the QNode and calls
  `weight_shapes()` straight away.
- **Keep the argument names** `inputs` and `weights` if you override `_circuit`:
  `TorchLayer` passes the data by the name `inputs`, and every other argument must be a
  key of `weight_shapes()`.

## Custom weight shapes

Override `weight_shapes()` when the ansatz needs another layout:

```python
class ReuploadingQNN(BaseQNN):
    def weight_shapes(self):
        return {"weights": (self.n_layers, self.n_qubits)}    # one angle per qubit per layer

    def _encoding_layer(self, x):
        for i in range(self.n_qubits):
            qml.RX(x[..., i], wires=i)                       # x[..., i], not x[i]

    def _variational_layer(self, params):
        qml.BasicEntanglerLayers(params, wires=range(self.n_qubits))

    def _measurement_layer(self):
        return [qml.expval(qml.PauliZ(w)) for w in range(self.n_qubits)]

ReuploadingQNN(n_qubits=3, n_layers=2)(torch.rand(5, 3)).shape   # (5, 3)
```

## Hybrid models

A `BaseQNN` is an ordinary module, so it composes with classical layers and any
PyTorch optimiser:

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(16, 4),
    nn.Tanh(),                            # keep angles in a bounded range
    TinyClassifier(n_qubits=4, n_layers=2),
)
optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
```

## Simulators and gradients

`device_name="lightning.qubit"` (from the `lightning` extra) is a faster C++
simulator; pair it with `diff_method="adjoint"` for cheap exact gradients. The default
`"best"` picks backpropagation on `default.qubit`. Parameter-shift
(`diff_method="parameter-shift"`) is what you would use on hardware, which Hanai
supports from v0.5 (see the {doc}`/roadmap`).
