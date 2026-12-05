"""Hanai: quantum-enhanced layers and encoders for computer vision.

Every public class and function has exactly one import path, in one of five
subpackages:

- :mod:`hanai.encoders`: load classical images into quantum states
  (``FRQIEncoder``, ``NEQREncoder``, ``AngleEncoder``, ``AmplitudeEncoder``).
- :mod:`hanai.operations`: non-learning quantum image operations (geometric
  transforms, QHED edge detection, register helpers).
- :mod:`hanai.qnn`: the ``BaseQNN`` base class for PyTorch quantum models.
- :mod:`hanai.layers`: ready-made quantum layers (``QuanvolutionalLayer``).
- :mod:`hanai.resources`: qubit, depth and gate counts of encoders and circuits.

``import hanai`` imports all five, so ``hanai.encoders.FRQIEncoder`` works
without a separate import.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hanai")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"

from . import encoders, layers, operations, qnn, resources  # noqa: E402

__all__ = ["encoders", "layers", "operations", "qnn", "resources", "__version__"]
