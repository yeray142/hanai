hanai.encoders
==============

.. currentmodule:: hanai.encoders

.. automodule:: hanai.encoders
   :no-members:

Load classical images into quantum states and read them back. Every encoder shares the
:class:`ImageEncoder` contract, so encoders are interchangeable inside a circuit. The
:doc:`/guide/encoders` and :doc:`/guide/colour` guides explain each wire layout with
worked examples, and :doc:`/tutorials/encoder_gallery` compares them.

Base class
----------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst
   :nosignatures:

   ImageEncoder

Grey-scale encoders
-------------------

Encoders for single-channel images of any shape (``(H, W)``, ``(N,)``, ...).

.. list-table::
   :header-rows: 1
   :widths: 22 20 58
   :class: hn-api-table

   * - Encoder
     - Qubits for :math:`N` pixels
     - Stores a pixel as
   * - :class:`FRQIEncoder`
     - :math:`1 + \lceil\log_2 N\rceil`
     - an angle on one colour qubit
   * - :class:`NEQREncoder`
     - :math:`q + \lceil\log_2 N\rceil`
     - :math:`q` bits, in a basis state
   * - :class:`BRQIEncoder`
     - :math:`1 + \lceil\log_2 q\rceil + \lceil\log_2 N\rceil`
     - :math:`q` bits, one per bit-plane address
   * - :class:`GQIREncoder`
     - :math:`q + \lceil\log_2 H\rceil + \lceil\log_2 W\rceil`
     - :math:`q` bits, with one register per axis
   * - :class:`QUALPIEncoder`
     - :math:`q + m + n` for :math:`2^m` radii, :math:`2^n` angles
     - :math:`q` bits, on a log-polar grid
   * - :class:`RealKetEncoder`
     - :math:`\lceil\log_2 H\rceil + \lceil\log_2 W\rceil`
     - an amplitude, positions in quadtree order
   * - :class:`AmplitudeEncoder`
     - :math:`\lceil\log_2 N\rceil`
     - an amplitude
   * - :class:`AngleEncoder`
     - :math:`N`
     - a rotation on its own qubit
   * - :class:`QubitLatticeEncoder`
     - :math:`N \times` copies
     - a rotation on its own qubit(s)

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst
   :nosignatures:

   FRQIEncoder
   NEQREncoder
   BRQIEncoder
   GQIREncoder
   QUALPIEncoder
   RealKetEncoder
   AmplitudeEncoder
   AngleEncoder
   QubitLatticeEncoder

Colour encoders
---------------

Encoders for channel-first images, ``(C, H, W)`` as in PyTorch.

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst
   :nosignatures:

   MCQIEncoder
   NCQIEncoder
   QSMCEncoder

Functional shortcuts
--------------------

Each function builds the encoder with its default arguments and calls it once, for use
inside a QNode when you do not need :meth:`~ImageEncoder.decode`.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   frqi_embedding
   neqr_embedding
   brqi_embedding
   gqir_embedding
   qualpi_embedding
   real_ket_embedding
   amplitude_embedding
   angle_embedding
   qubit_lattice_embedding
   mcqi_embedding
   ncqi_embedding
   qsmc_embedding

Low-rank compression
--------------------

:class:`FRQIEncoder`, :class:`NEQREncoder` and :class:`AmplitudeEncoder` (QPIE) take
``rank=`` or ``fidelity=`` to prepare a low-rank Schmidt approximation of their state
(arXiv:2606.10874); see :ref:`low-rank-encoders`. These functions do the work and also
apply to any statevector.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   low_rank_approximation
   low_rank_state_preparation

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst
   :nosignatures:

   LowRankApproximation

Log-polar sampling
------------------

Classical resampling for :class:`QUALPIEncoder`: from a Cartesian image to the
``(radii, angles)`` grid and back.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   log_polar_grid
   log_polar_sample
   log_polar_to_cartesian

Reading states
--------------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   state_to_image
