import math
from typing import Literal

import pennylane as qml
import torch
import torch.nn.functional as F

from hanai.qnn import BaseQNN


class QuanvolutionalLayer(BaseQNN):
    """
    Batched quanvolutional layer (Henderson et al., 2019, arXiv:1904.04767).

    A small quantum circuit is slid over the image like a convolution kernel. Each
    ``kernel_size x kernel_size`` patch (over all input channels) is angle-encoded
    onto one qubit per pixel, passed through a variational block and measured with
    ``PauliZ`` on every qubit, so the layer outputs ``n_qubits`` channels.

    All patches of the whole batch are extracted with ``F.unfold`` and evaluated in a
    single broadcast circuit execution, instead of one circuit call per patch.

    Shape:
        - Input: ``(B, C, H, W)`` with values in ``[0, 1]``
        - Output: ``(B, C * k * k, H_out, W_out)``, with ``H_out``/``W_out`` as for
          ``nn.Conv2d`` without padding or dilation. Values lie in ``[-1, 1]``.

    Args:
        in_channels: Number of input channels ``C``.
        kernel_size: Side ``k`` of the square patch.
        stride: Stride of the sliding window (defaults to ``kernel_size``, as in the
            original paper).
        n_layers: Number of variational layers.
        ansatz: ``"strongly_entangling"`` (``qml.StronglyEntanglingLayers``, 3 angles
            per qubit per layer) or ``"basic_entangler"`` (``qml.BasicEntanglerLayers``,
            1 angle per qubit per layer, closer to the paper's random circuits).
        trainable: If ``False`` the circuit parameters are frozen at their random
            initialisation, which turns the layer into a fixed quantum feature map
            (the setting of the original paper).
        input_scale: Pixel ``p`` is encoded as ``RY(input_scale * p)``. The default
            ``pi`` maps ``[0, 1]`` onto ``[0, pi]``.
        device_name: PennyLane device name.
        diff_method: Differentiation method for the QNode.

    Example:
        >>> import torch
        >>> import torch.nn as nn
        >>> from hanai.layers import QuanvolutionalLayer
        >>> model = nn.Sequential(
        ...     QuanvolutionalLayer(in_channels=1, kernel_size=2),   # (B, 1, 8, 8) -> (B, 4, 4, 4)
        ...     nn.Flatten(),
        ...     nn.Linear(4 * 4 * 4, 10),
        ... )
        >>> model(torch.rand(16, 1, 8, 8)).shape
        torch.Size([16, 10])
    """

    def __init__(
            self,
            in_channels: int = 1,
            kernel_size: int = 2,
            stride: int | None = None,
            n_layers: int = 1,
            ansatz: Literal["strongly_entangling", "basic_entangler"] = "strongly_entangling",
            trainable: bool = True,
            input_scale: float = math.pi,
            device_name: str = "default.qubit",
            diff_method: str = "best",
    ):
        if not isinstance(in_channels, int) or in_channels <= 0:
            raise ValueError("in_channels must be a positive integer")
        if not isinstance(kernel_size, int) or kernel_size <= 0:
            raise ValueError("kernel_size must be a positive integer")
        if ansatz not in ("strongly_entangling", "basic_entangler"):
            raise ValueError(f"Unknown ansatz: {ansatz!r}")

        # Needed by weight_shapes(), which BaseQNN.__init__ calls
        self.ansatz = ansatz
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride
        self.input_scale = input_scale

        super().__init__(
            n_qubits=in_channels * kernel_size * kernel_size,
            n_layers=n_layers,
            device_name=device_name,
            diff_method=diff_method,
        )

        self.out_channels = self.n_qubits
        if not trainable:
            self.quantum_layer.requires_grad_(False)

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        """Parameter shape for the chosen ansatz.

        ``(n_layers, n_qubits, 3)`` for ``"strongly_entangling"`` and
        ``(n_layers, n_qubits)`` for ``"basic_entangler"``.
        """
        if self.ansatz == "basic_entangler":
            return {"weights": (self.n_layers, self.n_qubits)}
        return {"weights": (self.n_layers, self.n_qubits, 3)}

    def _encoding_layer(self, x: torch.Tensor) -> None:
        qml.AngleEmbedding(self.input_scale * x, wires=range(self.n_qubits), rotation="Y")

    def _variational_layer(self, params: torch.Tensor) -> None:
        if self.ansatz == "basic_entangler":
            qml.BasicEntanglerLayers(params, wires=range(self.n_qubits))
        else:
            qml.StronglyEntanglingLayers(params, wires=range(self.n_qubits))

    def _measurement_layer(self):
        return [qml.expval(qml.PauliZ(w)) for w in range(self.n_qubits)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the quantum kernel to every patch of every image in the batch.

        Args:
            x: Tensor of shape ``(B, in_channels, H, W)`` with values in ``[0, 1]``.

        Returns:
            Tensor of shape ``(B, out_channels, H_out, W_out)`` with values in
            ``[-1, 1]``, where ``out_channels = in_channels * kernel_size**2``.

        Raises:
            ValueError: If ``x`` is not 4-D or its channel count differs from
                ``in_channels``.
        """
        if x.dim() != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected input of shape (B, {self.in_channels}, H, W), got {tuple(x.shape)}"
            )
        b, _, h, w = x.shape
        k, s = self.kernel_size, self.stride
        h_out = (h - k) // s + 1
        w_out = (w - k) // s + 1

        # (B, C*k*k, L) -> (B*L, C*k*k): every patch of every image is one circuit input
        patches = F.unfold(x, kernel_size=k, stride=s)
        patches = patches.transpose(1, 2).reshape(-1, self.n_qubits)

        out = self.quantum_layer(patches)  # (B*L, n_qubits)
        out = out.to(x.dtype).reshape(b, h_out * w_out, self.n_qubits).transpose(1, 2)
        return out.reshape(b, self.n_qubits, h_out, w_out)

    def extra_repr(self) -> str:
        """Summary shown by ``print(layer)``."""
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, n_layers={self.n_layers}, "
            f"ansatz={self.ansatz!r}"
        )
