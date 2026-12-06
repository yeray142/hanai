hanai.layers
============

.. currentmodule:: hanai.layers

.. automodule:: hanai.layers
   :no-members:

Every layer is a :class:`torch.nn.Module` built on :class:`hanai.qnn.BaseQNN`, so it
composes with classical layers inside any model. See :doc:`/guide/layers` and the
:doc:`/tutorials/quanvolution` tutorial.

Convolutional layers
--------------------

.. autosummary::
   :toctree: generated/
   :template: autosummary/torch_class.rst
   :nosignatures:

   QuanvolutionalLayer
