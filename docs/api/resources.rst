hanai.resources
===============

.. currentmodule:: hanai.resources

.. automodule:: hanai.resources
   :no-members:

See :doc:`/guide/resources` for reference tables and
:doc:`/tutorials/resource_estimation` for scaling studies.

Counting
--------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   encoder_resources
   circuit_resources
   compare_encoders

Results
-------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst
   :nosignatures:

   ResourceCount

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   resource_table

Low-rank trade-off
------------------

Depth against accuracy for compressed encoders (``rank=``/``fidelity=``).

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   compression_tradeoff
   tradeoff_table

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst
   :nosignatures:

   CompressionPoint

Constants
---------

.. autodata:: DEFAULT_GATE_SET
   :no-value:

Denoising
---------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   median_resources
   solver_costs

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst
   :nosignatures:

   MedianCost
