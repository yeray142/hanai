import torch
import torch.nn as nn
import pennylane as qml
from typing import Literal
from abc import ABC, abstractmethod

from pennylane.math import Interface


class BaseQNN(nn.Module, ABC):
    def __init__(
            self,
            n_qubits: int,
            n_layers: int,
            device_name: str = "default.qubit",
            diff_method: Literal[
                "best", "device", "backprop", "adjoint", "parameter-shift", "hadamard", "finite-diff", "spsa"] = "best",
            interface: str | Interface = "torch",
    ):
        """
        Base class for Quantum Neural Networks.

        Args:
            n_qubits: Number of qubits in the circuit
            n_layers: Number of layers in the variational circuit
            device_name: Name of the PennyLane device
            diff_method: Differentiation method for the quantum circuit
            interface: Interface for the quantum device
        """
        super().__init__()

        # Validate input parameters
        if not isinstance(n_qubits, int) or n_qubits <= 0:
            raise ValueError("n_qubits must be a positive integer")
        if not isinstance(n_layers, int) or n_layers <= 0:
            raise ValueError("n_layers must be a positive integer")

        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Initialize quantum device
        self.dev = qml.device(device_name, wires=n_qubits)

        # Create the quantum node
        self.qnode = qml.QNode(
            self._circuit,
            self.dev,
            interface=interface,
            diff_method=diff_method
        )

        # Initialize trainable parameters
        self._init_parameters()

    def _init_parameters(self):
        """Initialize the trainable parameters of the quantum circuit."""
        # Initialize parameters for the variational circuit
        weight_shapes = {"weights": (self.n_layers, self.n_qubits, 3)}
        self.qlayer = qml.QNode(self._circuit, self.dev)
        self.quantum_layer = qml.qnn.TorchLayer(self.qlayer, weight_shapes)

    @abstractmethod
    def _encoding_layer(self, x: torch.Tensor) -> None:
        """
        Implement the encoding layer for the input data.

        Should be implemented in the derived class.

        Args:
            x: Input tensor to be encoded into the quantum circuit
        """
        raise NotImplementedError

    @abstractmethod
    def _variational_layer(self, params: torch.Tensor) -> None:
        """
        Implement the variational layer with trainable parameters.

        Should be implemented in the derived class.

        Args:
            params: Trainable parameters for the variational circuit
        """
        raise NotImplementedError

    @abstractmethod
    def _measurement_layer(self) -> qml.operation.Operation:
        """
        Implement the measurement strategy.

        Should be implemented in the derived class.

        Returns:
            PennyLane measurement operation
        """
        raise NotImplementedError

    def _circuit(self, x: torch.Tensor, weights: torch.Tensor):
        """
        Quantum circuit implementation.

        Args:
            x: Input data
            weights: Trainable parameters

        Returns:
            Circuit measurement results
        """
        # Encoding layer
        self._encoding_layer(x)

        # Variational layers
        self._variational_layer(weights)

        # Measurement layer
        return self._measurement_layer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the quantum neural network.

        Args:
            x: Input tensor

        Returns:
            Output tensor after quantum processing
        """
        batch_size = x.shape[0]
        output = torch.zeros(batch_size)

        # Process each sample in the batch
        for i in range(batch_size):
            output[i] = self.quantum_layer(x[i])

        return output