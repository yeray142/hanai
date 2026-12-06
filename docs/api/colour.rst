Colour encoders
===============

Channel-aware encoders, also exported from :mod:`hanai.encoders`. See
:doc:`/guide/colour` for the wire layouts and worked examples.

.. autoclass:: hanai.encoders.MCQIEncoder
   :members: num_wires, encode, decode

.. autoclass:: hanai.encoders.NCQIEncoder
   :members: num_wires, encode, decode

.. autoclass:: hanai.encoders.QSMCEncoder
   :members: num_wires, encode, decode, decode_coordinates, coordinate_angles

Functional shortcuts
--------------------

.. autofunction:: hanai.encoders.mcqi_embedding
.. autofunction:: hanai.encoders.ncqi_embedding
.. autofunction:: hanai.encoders.qsmc_embedding
