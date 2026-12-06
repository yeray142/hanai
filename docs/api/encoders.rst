hanai.encoders
==============

.. automodule:: hanai.encoders
   :no-members:

See :doc:`/guide/encoders` for the wire layouts and worked examples.

Shared interface
----------------

.. autoclass:: hanai.encoders.ImageEncoder
   :members: num_wires, encode, measure, decode, decode_batch, __call__, differentiable, supports_batching

Encoders
--------

.. autoclass:: hanai.encoders.FRQIEncoder
   :members: num_wires, encode, decode

.. autoclass:: hanai.encoders.NEQREncoder
   :members: num_wires, encode, decode

.. autoclass:: hanai.encoders.AngleEncoder
   :members: num_wires, encode, measure, decode

.. autoclass:: hanai.encoders.AmplitudeEncoder
   :members: num_wires, encode, decode

.. autoclass:: hanai.encoders.GQIREncoder
   :members: num_wires, registers, encode, decode

.. autoclass:: hanai.encoders.RealKetEncoder
   :members: num_wires, wire_bits, encode, decode

.. autoclass:: hanai.encoders.QubitLatticeEncoder
   :members: num_wires, lattice, encode, measure, decode

Functional shortcuts
--------------------

Each shortcut builds the encoder and calls it once, for use inside a QNode when you do
not need :meth:`~hanai.encoders.ImageEncoder.decode`.

.. autofunction:: hanai.encoders.frqi_embedding
.. autofunction:: hanai.encoders.neqr_embedding
.. autofunction:: hanai.encoders.angle_embedding
.. autofunction:: hanai.encoders.amplitude_embedding
.. autofunction:: hanai.encoders.gqir_embedding
.. autofunction:: hanai.encoders.real_ket_embedding
.. autofunction:: hanai.encoders.qubit_lattice_embedding

Reading states
--------------

.. autofunction:: hanai.encoders.state_to_image
