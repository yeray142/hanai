"""Quantum neural network building blocks for PyTorch.

:class:`BaseQNN` turns a three-stage circuit description (encoding, variational
block, measurement) into a ``torch.nn.Module`` that runs a whole batch in one
broadcast circuit execution. Ready-made layers built on it live in
:mod:`hanai.layers`.
"""

from .base import BaseQNN

__all__ = ["BaseQNN"]
