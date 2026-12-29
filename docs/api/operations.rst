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

Cyclic shifts of the position registers (``np.roll``), one QFT-based adder per axis,
and the full (non-cyclic) translation that fills the uncovered band with black.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   translate
   translate_full

Scaling
-------

Nearest-neighbour scaling by powers of two: new low-order position qubits in ``|+>`` to
enlarge, post-selected low-order qubits to shrink.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   scale_up
   scale_down

Log-polar (QUALPI) rotation and zoom
------------------------------------

On a :class:`~hanai.encoders.QUALPIEncoder` image, rotation by any multiple of the
angular step and zoom by any power of the radial ratio are single shifts.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   qualpi_rotate
   qualpi_scale

Pixel operations
----------------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   invert

Colour and channel operations
-----------------------------

Rotations of the FRQI or MCQI colour qubit (per channel for MCQI) and permutations of the
MCQI channel register or the NCQI channel registers.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   colour_transform
   swap_channels

Transforms
----------

Unitaries on the position registers: on an amplitude-encoded image these are the 2D
Fourier, Walsh-Hadamard, Haar and Daubechies D4 transforms.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   image_qft
   hadamard_transform
   haar_wavelet
   d4_wavelet

Filtering and convolution
-------------------------

Post-selected circuits on amplitude-encoded images: a box filter in the Fourier basis,
and small-kernel correlations as linear combinations of cyclic shifts.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   low_pass
   high_pass
   convolve

Edge detection
--------------

Quantum Hadamard Edge Detection (QHED, Yao et al., 2017) and its building blocks, the
Sobel and Laplacian operators on amplitude-encoded images, and fully quantum edge
detection on NEQR images with exact arithmetic (Sun, 2026).

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   qsobel
   laplacian_edge_detection
   frqi_edge_detection
   qhed
   decrement
   neqr_edge_detection
   neqr_edge_detector
   neqr_edge_num_work_wires
   quantum_partition

Median denoising
----------------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   quantum_median3
   neqr_median_filter

Morphology
----------

Erosion and dilation of binary images with wrap-around borders (Yuan et al., 2015).
``binary_erode`` and ``binary_dilate`` are the circuits on one neighbourhood; the
``neqr_*`` functions simulate a whole image.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   binary_erode
   binary_dilate
   neqr_erosion
   neqr_dilation

Segmentation
------------

Thresholding on the NEQR intensity register (after Caraiman and Manta, 2014), and Q-Seg,
a graph cut written as a QUBO (Venkatesh et al., 2024). The QUBO is solved locally by
simulated annealing unless you choose the D-Wave solver.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   neqr_threshold
   histogram_segmentation
   qseg_qubo
   simulated_annealing
   qseg_segmentation

Features and matching
---------------------

Local extrema from exact NEQR differences (after Zhang et al., 2015), the swap test
(Buhrman et al., 2001) and exact binary pattern search with Grover's algorithm
(Grover, 1997; Jiang, Dang and Wang, 2016).

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   neqr_feature_points
   swap_test
   image_similarity
   grover_pattern_search

Watermarking and steganography
------------------------------

Blind embedding and extraction: no original cover is needed to read the mark or the
payload. Based on Heidari and Naseri (2016), Iliyasu et al. (2012) and Jiang, Zhao and
Wang (2016).

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   lsb_watermark_embed
   lsb_watermark_extract
   geometric_watermark_embed
   geometric_watermark_extract
   lsb_stego_embed
   lsb_stego_extract

Encryption and scrambling
-------------------------

Reversible pixel permutations, after Zhou et al. (2013).

.. warning::

   These are quantum image processing demonstrations and are **not cryptographically
   secure**. Every pixel value survives unchanged. Do not use them to protect data.

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst
   :nosignatures:

   scramble
   unscramble
   geometric_encrypt
   geometric_decrypt
