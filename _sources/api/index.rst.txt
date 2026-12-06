API reference
=============

Every public class and function has one import path, listed here. Import from the
subpackage (``from hanai.encoders import FRQIEncoder``), not from the module that
defines it: module files may move between releases, subpackage exports will not
without a changelog entry.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Subpackage
     - Public names
   * - :doc:`hanai.encoders <encoders>`
     - ``ImageEncoder``, ``FRQIEncoder``, ``NEQREncoder``, ``AngleEncoder``,
       ``AmplitudeEncoder``, ``GQIREncoder``, ``RealKetEncoder``,
       ``QubitLatticeEncoder``, ``frqi_embedding``, ``neqr_embedding``,
       ``angle_embedding``, ``amplitude_embedding``, ``gqir_embedding``,
       ``real_ket_embedding``, ``qubit_lattice_embedding``, ``state_to_image``; colour encoders
       (:doc:`colour`): ``MCQIEncoder``, ``NCQIEncoder``, ``QSMCEncoder``,
       ``mcqi_embedding``, ``ncqi_embedding``, ``qsmc_embedding``
   * - :doc:`hanai.operations <operations>`
     - ``flip_horizontal``, ``flip_vertical``, ``transpose``, ``rotate_90``,
       ``rotate_180``, ``rotate``, ``qhed``, ``decrement``, ``frqi_edge_detection``,
       ``frqi_position_registers``, ``neqr_position_registers``
   * - :doc:`hanai.qnn <qnn>`
     - ``BaseQNN``
   * - :doc:`hanai.layers <layers>`
     - ``QuanvolutionalLayer``
   * - :doc:`hanai.resources <resources>`
     - ``ResourceCount``, ``encoder_resources``, ``circuit_resources``,
       ``compare_encoders``, ``resource_table``, ``DEFAULT_GATE_SET``

.. toctree::
   :maxdepth: 2

   encoders
   colour
   operations
   qnn
   layers
   resources
