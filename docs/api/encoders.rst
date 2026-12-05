hanai.encoders
==============

.. automodule:: hanai.encoders
   :no-members:

See :doc:`/guide/encoders` for the wire layouts and worked examples.

Shared interface
----------------

.. autoclass:: hanai.encoders.ImageEncoder
   :members: num_wires, encode, measure, decode, __call__, differentiable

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

Functional shortcuts
--------------------

Each shortcut builds the encoder and calls it once, for use inside a QNode when you do
not need :meth:`~hanai.encoders.ImageEncoder.decode`.

.. autofunction:: hanai.encoders.frqi_embedding
.. autofunction:: hanai.encoders.neqr_embedding
.. autofunction:: hanai.encoders.angle_embedding
.. autofunction:: hanai.encoders.amplitude_embedding
