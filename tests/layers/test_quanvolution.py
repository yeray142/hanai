import math

import pennylane as qml
import pytest
import torch
import torch.nn as nn

from hanai.layers import QuanvolutionalLayer


def reference_patch_output(layer: QuanvolutionalLayer, patch: torch.Tensor) -> torch.Tensor:
    """Run one flattened patch through an independent, unbatched QNode."""
    dev = qml.device("default.qubit", wires=layer.n_qubits)
    weights = layer.quantum_layer.weights.detach()

    @qml.qnode(dev, interface="torch")
    def circuit(p):
        for i in range(layer.n_qubits):
            qml.RY(layer.input_scale * p[i], wires=i)
        if layer.ansatz == "basic_entangler":
            qml.BasicEntanglerLayers(weights, wires=range(layer.n_qubits))
        else:
            qml.StronglyEntanglingLayers(weights, wires=range(layer.n_qubits))
        return [qml.expval(qml.PauliZ(w)) for w in range(layer.n_qubits)]

    return torch.stack(circuit(patch)).to(torch.float32)


class TestQuanvolutionalLayer:

    @pytest.mark.parametrize("in_channels,k,stride,h,w", [
        (1, 2, None, 14, 14),
        (1, 3, 1, 6, 5),
        (2, 2, 1, 4, 4),
    ])
    def test_output_shape(self, in_channels, k, stride, h, w):
        layer = QuanvolutionalLayer(in_channels=in_channels, kernel_size=k, stride=stride)
        x = torch.rand(3, in_channels, h, w)
        conv = nn.Conv2d(in_channels, layer.out_channels, k, stride=layer.stride)
        out = layer(x)
        assert out.shape == conv(x).shape
        assert out.shape[1] == in_channels * k * k
        assert torch.all(out >= -1 - 1e-6) and torch.all(out <= 1 + 1e-6)

    @pytest.mark.parametrize("ansatz", ["strongly_entangling", "basic_entangler"])
    def test_matches_per_patch_reference(self, ansatz):
        """The batched forward must equal running each patch through the circuit."""
        torch.manual_seed(0)
        layer = QuanvolutionalLayer(in_channels=1, kernel_size=2, stride=2, ansatz=ansatz)
        x = torch.rand(2, 1, 4, 4)
        out = layer(x)

        for b in range(2):
            for i in range(2):
                for j in range(2):
                    patch = x[b, 0, 2 * i:2 * i + 2, 2 * j:2 * j + 2].reshape(-1)
                    expected = reference_patch_output(layer, patch)
                    assert torch.allclose(out[b, :, i, j], expected, atol=1e-5)

    def test_channel_order_multichannel(self):
        """Patch flattening follows F.unfold order: channel, then row, then column."""
        torch.manual_seed(1)
        layer = QuanvolutionalLayer(in_channels=2, kernel_size=2, stride=2)
        x = torch.rand(1, 2, 2, 2)
        expected = reference_patch_output(layer, x[0].reshape(-1))
        assert torch.allclose(layer(x)[0, :, 0, 0], expected, atol=1e-5)

    def test_gradients_flow(self):
        layer = QuanvolutionalLayer()
        x = torch.rand(2, 1, 4, 4, requires_grad=True)
        layer(x).sum().backward()
        assert layer.quantum_layer.weights.grad is not None
        assert torch.any(layer.quantum_layer.weights.grad != 0)
        assert x.grad is not None and x.grad.shape == x.shape

    def test_frozen_layer(self):
        layer = QuanvolutionalLayer(trainable=False)
        assert not any(p.requires_grad for p in layer.parameters())
        assert layer(torch.rand(1, 1, 4, 4)).shape == (1, 4, 2, 2)

    def test_in_a_model(self):
        model = nn.Sequential(QuanvolutionalLayer(), nn.Flatten(), nn.Linear(4 * 2 * 2, 3))
        assert model(torch.rand(5, 1, 4, 4)).shape == (5, 3)

    def test_default_input_scale(self):
        assert QuanvolutionalLayer().input_scale == pytest.approx(math.pi)

    @pytest.mark.parametrize("shape", [(1, 4, 4), (1, 2, 4, 4)])
    def test_bad_input_shape(self, shape):
        with pytest.raises(ValueError):
            QuanvolutionalLayer(in_channels=1)(torch.rand(*shape))

    @pytest.mark.parametrize("kwargs", [
        {"in_channels": 0},
        {"kernel_size": 0},
        {"ansatz": "nope"},
        {"n_layers": 0},
    ])
    def test_invalid_arguments(self, kwargs):
        with pytest.raises(ValueError):
            QuanvolutionalLayer(**kwargs)
