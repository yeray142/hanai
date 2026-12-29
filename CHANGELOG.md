# Changelog

All notable changes to Hanai are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0.0, a minor release may break
the API; every break is listed with a migration note.

Each pull request into the version branch (`release/vX.Y`) adds its line under
**Unreleased**. At release time that section becomes the new version, and the release is
tagged `vX.Y.Z`.

## [Unreleased]

## [0.3.0] - 2026-12-29

Beta v0.3, "image analysis and security": a bit-plane encoder and eight new groups of
operations. No breaking changes. The array-in, array-out functions simulate their
circuits exactly, so they suit small images.

### Added

- `hanai.encoders.BRQIEncoder` and `brqi_embedding`: the bit-plane representation of
  [Li et al. (2018)](https://doi.org/10.1109/ACCESS.2018.2871691). An 8-bit `2^n x 2^n`
  image takes `2n + 4` qubits, against `2n + 8` for NEQR, with a deeper loading circuit.
- Morphology: `neqr_erosion` and `neqr_dilation` on binary images with any odd-sized
  footprint and wrap-around borders, and their gates `binary_erode` and `binary_dilate`.
- Segmentation: `neqr_threshold`, and `histogram_segmentation` with an automatic Otsu
  split or fixed thresholds.
- Q-Seg ([Venkatesh et al., 2024](https://doi.org/10.1109/MCG.2024.3455012)):
  `qseg_qubo`, `simulated_annealing` and `qseg_segmentation`. The default solver is pure
  NumPy; `solver="dwave"` needs the separate `dwave-system` package and an account.
- Features: `neqr_feature_points` marks strict local maxima and minima from exact NEQR
  differences.
- Matching: `swap_test`, `image_similarity` (the fraction of pixels with equal grey
  levels) and `grover_pattern_search` for exact binary patterns.
- Watermarking: `lsb_watermark_embed` and `lsb_watermark_extract` (one bit per pixel),
  `geometric_watermark_embed` and `geometric_watermark_extract` (one bit per block).
  Both recover the mark exactly without the original image. Symmetric blocks, which
  cannot hold a geometric bit, raise `ValueError`.
- Steganography: `lsb_stego_embed` and `lsb_stego_extract` for a bit sequence with an
  optional offset.
- Scrambling: `scramble`, `unscramble`, `geometric_encrypt` and `geometric_decrypt`.
  These are demonstrations and are **not cryptographically secure**.
- Guide sections, API reference pages and resource-table rows for all of the above.

### Changed

- Contributing: the `dev` branch is gone. New work goes on `feature/<feature_name>` from
  the open `release/vX.Y` branch, and fixes on `hotfix/<hotfix_name>` from `master`.

### Fixed

- Roadmap: BRQI needs `2n + 4` qubits for 8-bit images, not `2n + 3`; the v0.3 papers are
  now linked; 0.1.1 is no longer listed as untagged.

## [0.2.2] - 2026-12-23

### Added

- Reversible two-bit `quantum_median3` and cyclic `neqr_median_filter` in
  `hanai.operations`, based on [Lü and Wu](https://arxiv.org/abs/2612.14749).
- `hanai.resources.median_resources` reports preparation, sorting and full-image
  readout costs in `MedianCost`. `solver_costs` compares CG and HHL scaling.
- A worked median tutorial and `examples/denoising.py` with seven classical
  baselines, NEQR readout, circuit drawing and sparse solver experiments.

## [0.2.1] - 2026-12-20

Patch release: fully quantum edge detection on NEQR images, next to QHED. No breaking
changes.

### Added

- `hanai.operations.neqr_edge_detection`, `neqr_edge_detector` and
  `neqr_edge_num_work_wires`: the fully quantum edge detector of Sun, "A Fully Quantum
  Algorithm for Image Edge Detection" (arXiv:2604.23535, 2026). Neighbour intensities are
  loaded with cyclic shifts and the NEQR oracle, differenced exactly with a
  two's-complement Cuccaro subtractor, and thresholded in place; edges sit on the darker
  side of each step and the flags of both axes are ORed into one output qubit. Works on
  `(2^a, 2^b)` images, with or without cyclic borders, and uses `2q + O(1)` work-side
  qubits (the paper's absolute-value step and pixel duplication are not needed).
- `hanai.operations.quantum_partition`: the paper's Quantum Partitioning Algorithm, an
  in-place threshold `value >= T` with one multi-controlled `Z` per block of values and
  no comparator register.
- `tests/operations/test_neqr_edge_detection.py`: the subtractor on every input pair, QPA
  on every threshold, uncomputation of the work wires, and the edge maps against NumPy.

## [0.2.0] - 2026-12-15

Beta v0.2, "quantum image processing": geometric, colour, transform, filtering and
edge-detection operations on quantum images, each checked against a NumPy reference,
plus the QUALPI log-polar encoder. No breaking changes to the v0.1 API.

### Added

- `hanai.operations.translate`: cyclic translation of a quantum image, matching
  `np.roll`, with one QFT-based `qml.Adder` per position register. Works on FRQI, NEQR,
  GQIR and amplitude-encoded images, square or not.
- `hanai.operations.invert`: the image negative (`x -> 1 - x`) with one `X` per colour
  or intensity qubit.
- `hanai.operations.translate_full`: non-cyclic translation (Wang et al., 2015). Pixels
  that leave the image are dropped and the uncovered band becomes black; one flag qubit
  per moving axis marks the wrapped positions with at most `log2 N` multi-controlled `X`
  gates, and the colour or intensity qubits are swapped into fresh work wires there.
  Works on FRQI, NEQR, GQIR, QUALPI and the colour encoders.
- `hanai.operations.scale_up` and `scale_down`: nearest-neighbour scaling by powers of
  two. `scale_up` puts new low-order position qubits in `|+>` (`np.kron` with a block of
  ones); `scale_down` post-selects low-order position qubits on an offset
  (`image[oy::rows, ox::cols]`). Both work on every basis-position encoding, amplitude
  included.
- `hanai.encoders.QUALPIEncoder` and `qualpi_embedding`: QUALPI, quantum images in
  log-polar coordinates (Zhang, Lu, Gao and Xu, 2013), with `registers()` returning
  `(intensity, rho, theta)`. `log_polar_grid`, `log_polar_sample` and
  `log_polar_to_cartesian` resample Cartesian images onto the grid and back.
- `hanai.operations.qualpi_rotate` (rotation by any multiple of `2 pi / 2^n` with one
  adder) and `qualpi_scale` (zoom by powers of the radial ratio, black-filled).
- Tutorial *Rotate and zoom with log-polar images (QUALPI)*, guide sections on full
  translation, scaling and QUALPI, and `tests/operations/test_v02_geometric.py`, which
  checks every new operation against NumPy on FRQI, NEQR, GQIR, amplitude and QUALPI
  images.
- `tests/operations/test_v02_operations.py`: the v0.2 release gate. Every v0.2 operation
  is checked against a NumPy reference on FRQI and NEQR images; operations still to
  build are listed there and skipped.
- `hanai.operations.colour_transform`: add a value to every pixel of an FRQI or MCQI
  image with one `RY` on the colour qubit; for MCQI, one shift per channel through
  rotations controlled on the channel register (Le et al., 2011; Sun et al., 2013).
- `hanai.operations.swap_channels`: reorder colour channels (`image[perm]`), with one
  permutation unitary on the MCQI channel register or `SWAP`s between NCQI channel
  registers.
- `hanai.operations.image_qft` (2D QFT, matching `np.fft.fft2(norm="ortho")`, and its
  inverse), `hadamard_transform` (2D Walsh-Hadamard), `haar_wavelet` and `d4_wavelet`
  (multi-level 2D Haar and Daubechies D4 transforms in Mallat order, after Fijany and
  Williams, 1998). One-axis transforms and non-square images are supported.
- `hanai.operations.low_pass` and `high_pass`: box filters in the Fourier basis of an
  amplitude-encoded image, with three work wires and one post-selected flag, matching
  `ifft2(fft2(image) * mask)`.
- `hanai.operations.convolve`, `qsobel` and `laplacian_edge_detection`: cyclic
  small-kernel correlation of an amplitude-encoded image as a linear combination of
  controlled translations, post-selected on the index register. `qsobel` returns both
  Sobel gradients at once on a direction qubit, so summing over it gives the squared
  gradient magnitude; `laplacian_edge_detection` uses the 4- or 8-neighbour Laplacian.
- `tests/operations/test_v02_processing.py`: the colour, transform, filtering and
  edge-detection part of the v0.2 gate, against NumPy references on 4x4, 8x8 and 4x8
  images. Every operation on the v0.2 roadmap is now built.
- Tutorial *Filter and find edges in the frequency domain* and guide sections on colour
  operations, transforms, filtering and Sobel/Laplacian edge detection.

### Changed

- CI and the docs build also run on pushes to `release/**` branches, where each version
  is now developed.

### Fixed

- `tests/resources/test_docs_tables.py` failed on CI for the low-rank rows: their gate
  counts come from a numerical unitary decomposition and shift by a few percent between
  NumPy/SciPy builds. Those rows now match within 5%; every other row stays exact.

## [0.1.1] - 2026-12-07

Patch release of Beta v0.1: low-rank compression for the FRQI, NEQR and amplitude
(QPIE) encoders, after *Schmidt Decomposition-Based Methods for Efficient Quantum Image
Encoding* (arXiv:2606.10874, 2026), plus the documentation work merged into `master`
since 0.1.0. No breaking changes: every encoder behaves as before unless you pass the
new arguments.

### Added

- Low-rank encoders: `FRQIEncoder`, `NEQREncoder` and `AmplitudeEncoder` (QPIE) take
  `rank=` (keep at most `r` Schmidt terms) or `fidelity=` (keep the fewest terms that
  reach it), and `split=` for the cut between the two halves of the wires. They then
  prepare the closest rank-`r` approximation of their state with low-rank state
  preparation (Mottonen preparation of the Schmidt coefficients, CNOT copies, and
  Householder or general-unitary isometries, whichever has fewer CNOTs). Wires,
  `measure` and `decode` are unchanged. On a 32x32 image FRQI depth falls from
  484,356 to 5,297 at rank 8 (MSE 0.004). Compressed encoders are not differentiable
  and cannot batch.
- `encoder.compress(rank=..., fidelity=...)` returns a compressed copy of an encoder,
  `encoder.low_rank(image)` the `LowRankApproximation` it prepares (rank, fidelity,
  Schmidt coefficients, approximate state), and `encoder.target_state(image)` the
  exact statevector.
- `hanai.encoders.low_rank_approximation` and `low_rank_state_preparation`: truncate the
  Schmidt decomposition of, and prepare, any statevector.
- `hanai.resources.compression_tradeoff` sweeps ranks or fidelities and returns
  `CompressionPoint`s (rank, fidelity, MSE, PSNR and `ResourceCount`);
  `tradeoff_table` formats them as Markdown. The resource guide has a low-rank table
  next to the exact encoders.
- Tutorial "Shallower encoders: low-rank compression": Schmidt spectra, choosing a rank
  or fidelity, the depth versus accuracy trade-off for FRQI, QPIE and NEQR, and why
  shallow circuits survive depolarising noise. The encoders guide has a new
  "Low-rank compression" section.
- Tutorials gallery on the docs site: Jupyter notebooks in `docs/tutorials/` are rendered
  as pages (myst-nb) with a filterable card gallery, level badges, and "Run in Colab",
  "Download notebook" and "View on GitHub" buttons. Nine tutorials, beginner to
  advanced: your first quantum image, reading images back (shots, `state_to_image`,
  batches), geometric transforms, comparing encoders, colour images, QHED edge
  detection, training a `BaseQNN` classifier, quanvolutional networks, and resource
  estimation. Adding one takes a notebook and a few lines of metadata
  (`docs/tutorials/contributing.md`); the test suite runs every tutorial and checks its
  metadata and saved outputs.
- Runnable `Example:` sections in the docstrings of `ImageEncoder`, `BaseQNN`,
  `QuanvolutionalLayer`, `ResourceCount`, `rotate_90`, `qhed`, `frqi_edge_detection` and
  `frqi_position_registers`, checked by `tests/docs/test_docstring_examples.py`.

### Changed

- API reference rebuilt with autosummary: one page per class and function, grouped by
  subpackage and section (base class, grey-scale and colour encoders, functional
  shortcuts, geometric transforms, edge detection, ...), each class page with method and
  attribute summary tables. The colour encoders moved into the `hanai.encoders` page.
- Docstrings use Google style throughout, with `Args`, `Returns` and `Raises` on every
  public function (`hanai.operations` used NumPy style before).
- `examples/encoder_gallery.ipynb` moved to `docs/tutorials/encoder_gallery.ipynb`; the
  Examples page became the Tutorials page. The `docs` extra adds `myst-nb`, the `dev`
  extra adds `nbconvert` and `ipykernel` (for `make tutorials`).

- New documentation site design: the PyData Sphinx theme with Hanai's pink-to-violet
  palette, light and dark mode, a landing page (hero, feature cards, tabbed quick start),
  section pages with cards, and copy buttons on code blocks. The `docs` extra now
  installs `pydata-sphinx-theme`, `sphinx-design` and `sphinx-copybutton` instead of
  `sphinx-rtd-theme`. Repository links in the docs and README point at `master`.

### Fixed

- The docs workflow can now push to `gh-pages`: it asks for `contents: write`, since the
  repository's default `GITHUB_TOKEN` is read-only and the first deploy from master failed with 403.

## [0.1.0] - 2026-12-05

Beta v0.1, "representations and core API": the first beta, the first release on PyPI
and the first merge of `dev` into `master`. Ten encoders now share one interface
(seven of them encode batches), with resource counts and a release gate: every encoder
round-trips on 4x4 and 8x8 images. No breaking changes from 0.0.2.

### Added

- Encoders `GQIREncoder` (NEQR for any image size, one position register per axis;
  INEQR on `2^m x 2^n` images), `RealKetEncoder` (quadtree-ordered amplitude encoding)
  and `QubitLatticeEncoder` (one qubit per pixel, optional copies), with functional
  shortcuts `gqir_embedding`, `real_ket_embedding` and `qubit_lattice_embedding`.
- Colour image encoders in `hanai.encoders`: `MCQIEncoder` (MCQI), `NCQIEncoder` (NCQI)
  and `QSMCEncoder` (QSMC & QSNC), with functional shortcuts, round-trip tests on
  4x4 and 8x8 RGB images, and a colour guide (`docs/guide/colour.md`).
- `hanai.resources`: qubit, depth and gate counts for any encoder
  (`encoder_resources`) or quantum function (`circuit_resources`), decomposed into
  single-qubit gates and `CNOT` by default; `compare_encoders` and `resource_table`
  for side-by-side Markdown tables.
- Docs: a "Resource counts" guide with comparison tables of every encoder on 4x4,
  8x8 and 5x3 grey-scale images and a 4x4 RGB image, kept in sync with the code by
  `tests/resources/test_docs_tables.py`.
- Batched encoding: `encoder(images, wires, batched=True)` encodes a stack of images
  in one broadcast circuit, and `ImageEncoder.decode_batch` splits the result. FRQI,
  MCQI, QSMC, amplitude, Real Ket, angle and qubit-lattice encoders support it
  (`supports_batching`); NEQR, GQIR and NCQI raise `NotImplementedError`.
- `hanai.encoders.state_to_image(encoder, state, shape)`: decode an image from a
  simulator statevector with the encoder's own `measure` and `decode`.
- Release-gate test (`tests/encoders/test_release_gate.py`): every exported encoder
  round-trips on 4x4 and 8x8 images (3x4x4 and 3x8x8 for colour encoders), and new
  encoders must be added to it.
- `examples/encoder_gallery.ipynb`: every encoder's qubits, two-qubit gates and
  decoding error (exact and from shots) on a 4x4 grey and a 4x4 RGB image. The test
  suite runs its code cells. The `examples` and `test` extras add `matplotlib`.
- Release workflow: a `publish-pypi` job uploads to PyPI (trusted publishing,
  environment `pypi`) when a final `vX.Y.Z` tag is on `master` and the TestPyPI check
  passed. Tags on `dev` and pre-release tags stop at TestPyPI.

### Changed

- Version 0.1.0; the package classifier is now "Development Status :: 4 - Beta".
- Installation docs and README point at PyPI (`pip install hanai`); TestPyPI stays
  available for release candidates.
- The angle encoder joins the shot-based round-trip tests.

## [0.0.2] - 2026-12-05

Alpha v0.0.2, "tidy the alpha": no new algorithms, a cleaner public API and the
release tooling the beta releases need.

### Added

- `hanai.qnn` now exports `BaseQNN`, so `from hanai.qnn import BaseQNN` works.
- `import hanai` imports all four subpackages (`hanai.encoders`, `hanai.operations`,
  `hanai.qnn`, `hanai.layers`).
- Docstrings on every public class, method and function, checked by
  `tests/api/test_public_api.py`, which also checks that each public symbol has
  exactly one import path.
- `CHANGELOG.md` (this file).
- Release workflow (`.github/workflows/release.yml`): pushing a `v*` tag builds the
  sdist and wheel, uploads them to TestPyPI through trusted publishing, then installs
  `hanai` from TestPyPI and runs the quanvolution example.
- Coverage in CI: `pytest-cov` report in the job summary and as an artifact, with a
  90% minimum (`fail_under` in `pyproject.toml`).
- Documentation: installation, quick start and user guides for encoders, operations,
  `BaseQNN` and the quanvolutional layer; API reference pages for every subpackage;
  examples, roadmap, changelog and release-process pages.
- The docs workflow builds on `dev` and on pull requests with warnings as errors;
  only `master` deploys to GitHub Pages.

### Changed

- Version 0.0.2.
- `hanai.layers.quanvolution` imports `BaseQNN` from its public path `hanai.qnn`.
- The `test` extra adds `pytest-cov`, the `docs` extra adds `myst-parser`, and the
  `dev` extra adds `build` and `twine`.

### Removed

- `hanai.encoders.base.bits` is now the private helper `_bits`, and the unused
  `hanai.operations.registers.image_side` is gone. Neither was exported from its
  subpackage. Migration: none needed for code that imported from `hanai.encoders` or
  `hanai.operations`.

## [0.0.1] - 2026-12-05

First alpha on `dev`. Covers the original 2025 work and pull requests #4 to #8.

### Added

- `hanai.encoders`: a shared `ImageEncoder` interface (`num_wires`, `__call__`,
  `measure`, `decode`) with `FRQIEncoder`, `NEQREncoder`, `AngleEncoder` and
  `AmplitudeEncoder`, plus functional shortcuts (`frqi_embedding`, ...).
- `hanai.operations`: flips, transpose and rotations as position-qubit permutations;
  Quantum Hadamard Edge Detection (`qhed`, `frqi_edge_detection`); register helpers.
- `hanai.qnn.base.BaseQNN`: abstract PyTorch module that wraps an encoding,
  variational and measurement circuit in a broadcast `TorchLayer`.
- `hanai.layers.QuanvolutionalLayer`: batched quanvolutional layer
  (Henderson et al., 2019), and `examples/quanvolution_mnist.py`.
- `pyproject.toml` packaging (Python 3.11+, PennyLane 0.43+, PyTorch 2.8+), pytest CI
  on Python 3.11 and 3.13, Sphinx docs, README and logo.

[Unreleased]: https://github.com/yeray142/hanai/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/yeray142/hanai/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/yeray142/hanai/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/yeray142/hanai/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/yeray142/hanai/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/yeray142/hanai/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/yeray142/hanai/compare/v0.0.2...v0.1.0
[0.0.2]: https://github.com/yeray142/hanai/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/yeray142/hanai/tree/v0.0.1
