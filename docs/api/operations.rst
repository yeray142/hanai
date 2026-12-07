hanai.operations
================

.. currentmodule:: hanai.operations

.. automodule:: hanai.operations
   :no-members:

Operations take the wires they act on, so you apply them inside your own QNode after an
encoder. See :doc:`/guide/operations` and the :doc:`/tutorials/image_transforms` and
:doc:`/tutorials/edge_detection` tutorials.

Register helpers
----------------

Split an encoder's wires into the row and column registers that the operations act on.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   frqi_position_registers
   neqr_position_registers

Geometric transformations
-------------------------

Permutations of the position basis states, built from ``X`` and ``SWAP`` gates only:
:math:`O(\log N)` gates, no ancillas.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   flip_horizontal
   flip_vertical
   transpose
   rotate_90
   rotate_180
   rotate

Translation
-----------

Cyclic shifts of the position registers (``np.roll``), one QFT-based adder per axis.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   translate

Pixel operations
----------------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   invert

Edge detection
--------------

Quantum Hadamard Edge Detection (QHED, Yao et al., 2017) and its building blocks.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   frqi_edge_detection
   qhed
   decrement
