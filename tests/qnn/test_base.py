from abc import ABC

import pennylane_lightning.lightning_qubit
import pytest
import torch
import pennylane as qml
from pennylane.measurements import ExpectationMP

from hanai.qnn.base import BaseQNN


class DummyQNN(BaseQNN):
    """Simple implementation of BaseQNN for testing purposes."""

    def _encoding_layer(self, x: torch.Tensor) -> None:
        qml.RX(x[..., 0], wires=0)

    def _variational_layer(self, params: torch.Tensor) -> None:
        for layer in range(self.n_layers):
            for qubit in range(self.n_qubits):
                qml.Rot(*params[layer, qubit], wires=qubit)

    def _measurement_layer(self) -> ExpectationMP:
        return qml.expval(qml.PauliZ(0))


class TestBaseQNN:
    """Test suite for BaseQNN class."""

    @pytest.fixture
    def valid_qnn(self):
        """Fixture for a valid QNN instance."""
        return DummyQNN(n_qubits=2, n_layers=3)

    def test_initialization(self, valid_qnn):
        """Test proper initialization of BaseQNN."""
        assert valid_qnn.n_qubits == 2
        assert valid_qnn.n_layers == 3
        assert isinstance(valid_qnn.dev, qml.devices.DefaultQubit)
        assert isinstance(valid_qnn.quantum_layer, qml.qnn.TorchLayer)

    def test_abstract_methods(self):
        """Test that abstract methods raise NotImplementedError."""
        class InvalidQNN(BaseQNN, ABC):
            pass

        with pytest.raises(TypeError):
            InvalidQNN(n_qubits=2, n_layers=2)

    def test_forward_pass(self, valid_qnn):
        """Test forward pass with batch processing."""
        batch_size = 3
        x = torch.rand(batch_size, 4)  # random input batch
        output = valid_qnn(x)

        assert isinstance(output, torch.Tensor)
        assert output.shape == (batch_size,)
        assert torch.all(output >= -1) and torch.all(output <= 1)

    def test_different_device(self):
        """Test initialization with different devices."""
        qnn = DummyQNN(n_qubits=2, n_layers=2, device_name="lightning.qubit")
        assert isinstance(qnn.dev, pennylane_lightning.lightning_qubit.LightningQubit)

        qnn2 = DummyQNN(n_qubits=2, n_layers=2, device_name="default.qubit")
        assert isinstance(qnn2.dev, qml.devices.DefaultQubit)

    def test_parameter_shapes(self, valid_qnn):
        """Test that parameters are initialized with correct shapes."""
        weights = next(valid_qnn.quantum_layer.parameters())
        assert weights.shape == (3, 2, 3)  # n_layers, n_qubits, 3

    @pytest.mark.parametrize("n_qubits,n_layers", [
        (0, 2),
        (2, 0),
        (-1, 2),
        (2, -1),
    ])
    def test_invalid_parameters(self, n_qubits, n_layers):
        """Test initialization with invalid parameters."""
        with pytest.raises((ValueError, RuntimeError)):
            DummyQNN(n_qubits=n_qubits, n_layers=n_layers)
    def test_batched_forward_matches_single_samples(self, valid_qnn):
        """Batched (broadcast) execution must equal per-sample execution."""
        x = torch.rand(4, 4)
        batched = valid_qnn(x)
        single = torch.stack([valid_qnn.quantum_layer(x[i]) for i in range(4)])
        assert torch.allclose(batched, single.to(batched.dtype), atol=1e-6)

    def test_qnode_built_once(self, valid_qnn):
        """TorchLayer wraps the QNode created in __init__, not a second copy."""
        assert valid_qnn.quantum_layer.qnode is valid_qnn.qnode

    def test_forward_is_differentiable(self, valid_qnn):
        valid_qnn(torch.rand(3, 4)).sum().backward()
        assert valid_qnn.quantum_layer.weights.grad is not None
