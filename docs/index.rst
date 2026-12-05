.. image:: _static/logo.svg
   :alt: Hanai: quantum computer vision
   :width: 420px
   :align: center

Hanai
=====

Hanai is a Python library for quantum computer vision. It brings quantum computing and
classical machine learning together for images: quantum image encoders, quantum image
operations, and quantum neural network layers that plug into PyTorch models. It is
built on `PennyLane <https://pennylane.ai>`_ and `PyTorch <https://pytorch.org>`_.

.. note::

   Hanai is in alpha (version |release|). The API may change between releases until
   1.0; every change is listed in the :doc:`changelog`. See the :doc:`roadmap` for
   what each version adds.

.. code-block:: python

   import numpy as np
   import pennylane as qml
   from hanai.encoders import FRQIEncoder

   image = np.random.rand(4, 4)
   encoder = FRQIEncoder()
   wires = range(encoder.num_wires(image.shape))

   @qml.qnode(qml.device("default.qubit"))
   def circuit(img):
       encoder(img, wires)
       return encoder.measure(wires)

   assert np.allclose(encoder.decode(circuit(image), image.shape), image)

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   guide/encoders
   guide/colour
   guide/operations
   guide/qnn
   guide/layers
   guide/resources
   examples

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Project

   roadmap
   changelog
   releasing

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
