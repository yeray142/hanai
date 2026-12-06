import torch
import torch.nn as nn
import pennylane as qml
from typing import Literal, Sequence
from abc import ABC, abstractmethod

from pennylane.math import Interface
from pennylane.measurements import MeasurementProcess


class BaseQNN(nn.Module, ABC):
    """
    Base class for Quantum Neural Networks.

    Subclasses describe a circuit as three stages (encoding, variational block and
    measurement). The base class builds the QNode once, wraps it in a
    ``qml.qnn.TorchLayer`` and runs the whole batch through it in one call using
    PennyLane parameter broadcasting.

    Because inputs arrive batched, ``_encoding_layer`` must index features along the
    last axis (``x[..., i]``) rather than the first (``x[i]``), and use operations
    that support broadcasting (``qml.RX``, ``qml.AngleEmbedding``, ...).
    """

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

        # Build the quantum node once and wrap it as a torch module
        self.qnode = qml.QNode(
            self._circuit,
            self.dev,
            interface=interface,
            diff_method=diff_method,
        )
        self.quantum_layer = qml.qnn.TorchLayer(self.qnode, self.weight_shapes())

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        """
        Shapes of the trainable circuit parameters, keyed by ``_circuit`` argument name.

        Override together with ``_circuit`` if the variational block needs a different
        parameter layout. The default is one ``qml.Rot`` (3 angles) per qubit per layer.
        """
        return {"weights": (self.n_layers, self.n_qubits, 3)}

    @abstractmethod
    def _encoding_layer(self, x: torch.Tensor) -> None:
        """
        Implement the encoding layer for the input data.

        Args:
            x: Input tensor, either one sample of shape ``(n_features,)`` or a batch of
                shape ``(batch, n_features)``. Index features with ``x[..., i]``.
        """
        raise NotImplementedError

    @abstractmethod
    def _variational_layer(self, params: torch.Tensor) -> None:
        """
        Implement the variational layer with trainable parameters.

        Args:
            params: Trainable parameters for the variational circuit
        """
        raise NotImplementedError

    @abstractmethod
    def _measurement_layer(self) -> MeasurementProcess | Sequence[MeasurementProcess]:
        """
        Implement the measurement strategy.

        Returns:
            A PennyLane measurement, or a sequence of measurements (stacked by
            TorchLayer into the last output dimension)
        """
        raise NotImplementedError

    def _circuit(self, inputs: torch.Tensor, weights: torch.Tensor):
        """
        Quantum circuit implementation.

        The first argument must be called ``inputs``: that is the name
        ``qml.qnn.TorchLayer`` uses to pass the data.

        Args:
            inputs: Input data (single sample or batch)
            weights: Trainable parameters

        Returns:
            Circuit measurement results
        """
        self._encoding_layer(inputs)
        self._variational_layer(weights)
        return self._measurement_layer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the quantum neural network.

        The whole batch is evaluated in a single broadcast circuit execution.

        Args:
            x: Input tensor of shape ``(batch, n_features)``

        Returns:
            Output tensor of shape ``(batch,)`` for one measurement, or
            ``(batch, n_measurements)`` for several
        """
        return self.quantum_layer(x)
