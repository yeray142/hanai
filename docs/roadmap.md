# Roadmap

Hanai goes from Alpha v0.0.1 to a stable v1.0.0 in steps with one theme each:
representations, image processing, image analysis and security, quantum neural layers,
backends and hardware, generative and attention models, data and benchmarks, then two
hardening releases. Each version has a **done when** gate that must pass before it is
tagged.

The order follows dependencies. Encoders come first because every processing algorithm
and most QML layers assume a specific image representation (FRQI, NEQR, amplitude).
Qiskit support lands at v0.5, once the API it has to plug into is settled. Each
minor version is built on its own `release/vX.Y` branch and merged into `master` when it
is released (see {doc}`releasing`).

This is a plan, not a promise: scope and order may change, and the {doc}`changelog`
records what actually shipped. Every deliverable of a started version has a status:
**Done** with the version that shipped it, or **Pending**. Work that is built but not yet
released stays pending. Status checked against the code on `master` and `release/v0.3`,
the git tags and PyPI on 2026-12-29.

## At a glance

| Version | Stage  | Theme                                    | Status          |
|---------|--------|------------------------------------------|-----------------|
| 0.0.1   | Alpha  | First encoders, operations, QNN layer    | Done            |
| 0.0.2   | Alpha  | Tidy the alpha: API, docs, release tooling | Done            |
| 0.1     | Beta   | Representations and core API             | Done: 0.1.0; 0.1.1 adds low-rank encoding |
| 0.2     | Beta   | Quantum image processing                 | Done: 0.2.0; 0.2.1 adds NEQR edges, 0.2.2 adds median denoising |
| 0.3     | Beta   | Image analysis and security              | Pending: built on `release/v0.3`, not released |
| 0.4     | Beta   | Quantum neural layers                    | Planned         |
| 0.5     | Beta   | Backends, hardware and noise (Qiskit, IBM) | Planned       |
| 0.6     | Beta   | Generative models, attention and kernels | Planned         |
| 0.7     | Beta   | Data and benchmarks                      | Planned         |
| 0.8, 0.9| Beta   | Hardening and release candidates         | Planned         |
| 1.0.0   | Stable | Semantic-versioning guarantees           | Planned         |

## Alpha v0.0.1: first alpha (done)

- `hanai.encoders`: shared `ImageEncoder` interface; FRQI, NEQR, angle and amplitude
  encoders.
- `hanai.operations`: flips, transpose, 90 and 180 degree rotations as qubit
  permutations; QHED and FRQI edge detection; register helpers.
- `hanai.qnn.BaseQNN` and the batched `hanai.layers.QuanvolutionalLayer`, with an
  MNIST example.
- `pyproject.toml` packaging, pytest CI on Python 3.11 and 3.13, Sphinx docs.

## Alpha v0.0.2: tidy the alpha (done)

| Category  | Deliverable | Status |
|-----------|-------------|--------|
| API       | Export `BaseQNN` from `hanai.qnn` | Done (0.0.2) |
| API       | One public import path per class, enforced by `tests/api` | Done (0.0.2) |
| API       | Docstrings on every public symbol | Done (0.0.2) |
| Packaging | `CHANGELOG.md` | Done (0.0.2) |
| Packaging | Release workflow and first upload to TestPyPI | Done: workflow in 0.0.2, first upload was 0.1.0 |
| Packaging | Git tags per release | Done for every release since 0.1.0; `v0.0.1` and `v0.0.2` were never tagged |
| Quality   | Coverage report in CI (`fail_under = 90`) | Done (0.0.2) |
| Quality   | Docs pages for `hanai.qnn` and `hanai.layers` | Done (0.0.2) |

**Done when:** `pip install hanai` from TestPyPI runs the quanvolution example. Met with
0.1.0, the first version uploaded: the release workflow installs it from TestPyPI and
runs the example.

## Beta v0.1: representations and core API (done)

| Category  | Deliverable | Status |
|-----------|-------------|--------|
| Encoders  | Qubit Lattice, Real Ket, GQIR/INEQR (non-power-of-two sizes) | Done (0.1.0) |
| Encoders  | MCQI, NCQI, QSMC/QSNC colour encoders | Done (0.1.0) |
| Encoders  | Colour images and batches through the `ImageEncoder` interface | Done (0.1.0) |
| Readout   | Shot-based decode for every encoder | Done (0.1.0) |
| Readout   | `state_to_image` for statevector checks | Done (0.1.0) |
| Resources | `hanai.resources`: qubits, depth, two-qubit gate count per circuit | Done (0.1.0) |
| Docs      | Encoder gallery notebook comparing qubits and fidelity | Done (0.1.0) |
| Release   | First PyPI release and first `dev` to `master` merge | Done (0.1.0 on PyPI) |
| Encoders  | Low-rank (Schmidt) FRQI, NEQR and QPIE encoders, `compression_tradeoff` | Done (0.1.1) |

**Done when:** each encoder round-trips (encode then decode) on 4x4 and 8x8 test
images within tolerance. First PyPI release and first `dev` to `master` merge. Met.

Shipped as planned. The gate is `tests/encoders/test_release_gate.py`. Batches use
parameter broadcasting, so the basis encodings (NEQR, GQIR, NCQI) encode one image at a
time. Shot-based decoding is tested for every encoder.

**0.1.1** adds low-rank compression to FRQI, NEQR and amplitude (QPIE) encoding
(`rank=` / `fidelity=`, after arXiv:2606.10874) and `hanai.resources.compression_tradeoff`
to measure depth against accuracy.

## Beta v0.2: quantum image processing

| Category          | Deliverable | Status |
|-------------------|-------------|--------|
| Geometric         | Cyclic translation (`translate`) | Done (0.2.0) |
| Geometric         | Full translation with black fill (`translate_full`) | Done (0.2.0) |
| Geometric         | Scaling up and down by powers of two (`scale_up`, `scale_down`) | Done (0.2.0) |
| Geometric         | Arbitrary rotation and zoom via QUALPI (`QUALPIEncoder`, `qualpi_rotate`, `qualpi_scale`) | Done (0.2.0) |
| Pixel and colour  | Inversion (`invert`) | Done (0.2.0) |
| Pixel and colour  | Colour-qubit transforms (`colour_transform`) | Done (0.2.0) |
| Pixel and colour  | MCQI channel operations (per-channel `colour_transform`, `swap_channels`, also NCQI) | Done (0.2.0) |
| Transforms        | QFT (`image_qft`) and Hadamard (`hadamard_transform`) | Done (0.2.0) |
| Transforms        | Haar and D4 wavelets (`haar_wavelet`, `d4_wavelet`) | Done (0.2.0) |
| Filtering         | Frequency-domain low-pass and high-pass (`low_pass`, `high_pass`) | Done (0.2.0) |
| Edge detection    | QSobel (`qsobel`) | Done (0.2.0) on amplitude-encoded images; the NEQR arithmetic variant is pending |
| Edge detection    | Laplacian variant next to QHED (`laplacian_edge_detection`, `convolve`) | Done (0.2.0) |
| Edge detection    | Fully quantum NEQR edge detection with exact subtraction and QPA thresholding, Sun 2026 (`neqr_edge_detection`, `quantum_partition`) | Done (0.2.1) |
| Denoising         | [Lü and Wu](https://arxiv.org/abs/2612.14749), reversible median, cost accounting and classical benchmarks | Done (0.2.2) |
| Release           | Tag `v0.2.0`, merge `release/v0.2` into `master`, PyPI upload | Done (0.2.0) |

"0.2.0" means released in Hanai 0.2.0; "0.2.1" means the 0.2.1 patch release.

**Done when:** every operation matches a NumPy reference implementation on small
images in tests. Met: `tests/operations/test_v02_operations.py`,
`test_v02_geometric.py`, `test_v02_processing.py` and `test_denoising.py` cover every operation above, and
the gate's list of planned operations is empty.

The NEQR form of QSobel (Zhang et al., 2015) needs eight shifted copies of the image
register plus quantum adders, more than 30 qubits even for a 4x4 image with 2-bit
intensities, so v0.2 ships the same operator on amplitude encoding (12 qubits for 8x8).
The NEQR circuit can follow once hardware-sized tests make sense (v0.5).

## Beta v0.3: image analysis and security

**Status:** pending release. Every deliverable below is built on `release/v0.3`
(`0.3.0.dev0`) and becomes **Done** when 0.3.0 ships.

| Category      | Deliverable | Based on | Status |
|---------------|-------------|----------|--------|
| Encoders      | Bit-plane encoder (`BRQIEncoder`) | [Li et al., 2018](https://doi.org/10.1109/ACCESS.2018.2871691) | Pending (built) |
| Morphology    | Erosion and dilation on binary NEQR images (`neqr_erosion`, `neqr_dilation`) | [Yuan et al., 2015](https://doi.org/10.1007/s11128-014-0862-3) | Pending (built) |
| Segmentation  | Histogram thresholding (`neqr_threshold`, `histogram_segmentation`) | [Caraiman, Manta, 2014](https://doi.org/10.1016/j.tcs.2013.08.005) | Pending (built) |
| Segmentation  | Q-Seg as a QUBO, simulated annealing locally, D-Wave optional (`qseg_segmentation`) | [Venkatesh et al., 2024](https://doi.org/10.1109/MCG.2024.3455012) ([arXiv:2311.12912](https://arxiv.org/abs/2311.12912)) | Pending (built) |
| Features      | Feature point extraction (`neqr_feature_points`) | [Zhang et al., 2015](https://doi.org/10.1007/s11128-014-0842-7) | Pending (built) |
| Matching      | Swap-test image similarity (`swap_test`, `image_similarity`) | [Buhrman et al., 2001](https://doi.org/10.1103/PhysRevLett.87.167902) | Pending (built) |
| Matching      | Grover pattern search (`grover_pattern_search`) | [Grover, 1997](https://doi.org/10.1103/PhysRevLett.79.325); [Jiang, Dang, Wang, 2016](https://doi.org/10.1007/s11128-016-1364-2); [Dang et al., 2017](https://doi.org/10.1007/s11128-017-1723-7) | Pending (built) |
| Security      | LSB watermarking (`lsb_watermark_embed`, `lsb_watermark_extract`) | [Heidari, Naseri, 2016](https://doi.org/10.1007/s10773-016-3046-3) | Pending (built) |
| Security      | Geometric watermarking (`geometric_watermark_embed`, `geometric_watermark_extract`) | [Iliyasu et al., 2012](https://doi.org/10.1016/j.ins.2011.09.028) | Pending (built) |
| Security      | LSB steganography (`lsb_stego_embed`, `lsb_stego_extract`) | [Jiang, Zhao, Wang, 2016](https://doi.org/10.1007/s10773-015-2640-0) | Pending (built) |
| Security      | Scrambling and geometric encryption, as demonstrations only (`scramble`, `geometric_encrypt`) | [Zhou et al., 2013](https://doi.org/10.1007/s10773-012-1274-8) | Pending (built) |
| Release       | Tag `v0.3.0`, merge `release/v0.3` into `master`, PyPI upload | | Pending |

**Done when:** watermark embed and extract recover the mark exactly on simulators.
`tests/operations/test_watermarking.py` checks this for both watermarks.

Two related papers are background, not the basis of the code.
[Yan et al. (2013)](https://doi.org/10.1504/IJICA.2013.062955) compare pairs of images in
parallel with a single controlled Hadamard gate, not a swap test.
[Schützhold (2003)](https://doi.org/10.1103/PhysRevA.67.062311) finds patterns with the
quantum Fourier transform, not with Grover search.

## Beta v0.4: quantum neural layers

**Status:** pending; nothing built yet.

| Category  | Deliverables |
|-----------|--------------|
| Layers    | Trainable quanvolution with stride, padding, channels; QCCNN; QCNN conv and pooling layers |
| Models    | Data re-uploading, tree tensor network and MPS classifiers; transfer-learning quantum head |
| API       | `BaseQNN` generalised so any encoder plus ansatz becomes a `torch.nn.Module` |
| Data      | Minimal `hanai.data`: MNIST and Fashion-MNIST, resized, with patch extraction |
| Docs      | One end-to-end notebook per layer, each with a matched classical baseline |

**Done when:** each layer trains on 8x8 MNIST to a reported accuracy, with seeds fixed.

## Beta v0.5: backends, hardware and noise

**Status:** pending; nothing built yet.

| Category  | Deliverables |
|-----------|--------------|
| Qiskit    | `qiskit` extra; every encoder and operation exportable to a Qiskit circuit; Qiskit Machine Learning interop |
| Hardware  | IBM Runtime execution through PennyLane-Qiskit; transpilation and routing reports |
| Simulators| `lightning.gpu` option; device selection in one place |
| Noise     | Noise models, device-calibrated Aer models, ZNE and readout mitigation via Mitiq |
| Readout   | Classical shadows for expectation values |

**Done when:** one encoder, one operation and one QNN run on real IBM hardware and the
results are logged next to noiseless ones.

## Beta v0.6: generative models, attention and kernels

**Status:** pending; nothing built yet.

| Category    | Deliverables |
|-------------|--------------|
| Generative  | Patch QGAN, PQWGAN, quantum autoencoder; quantum diffusion as experimental |
| Attention   | Quantum vision transformer (orthogonal layers), QSAN, QSANN-style attention |
| Kernels     | Fidelity and projected quantum kernels with scikit-learn compatible SVM wrappers |
| Encoders    | Quantum feature maps (ZZ, IQP) as encoders |

**Done when:** patch QGAN reproduces the 8x8 digit generation of Huang et al. (2021)
in simulation.

## Beta v0.7: data and benchmarks

**Status:** pending; nothing built yet.

| Category    | Deliverables |
|-------------|--------------|
| Data        | Full `hanai.data`: CIFAR-10, MedMNIST v2, bars-and-stripes, PCA and patch pipelines; QRMW for multispectral images |
| Benchmarks  | `hanai.benchmarks` suite following Bowles, Ahmed, Schuld (2024): classical baselines, hyperparameter search for both sides |
| Diagnostics | Expressibility, entangling capability, gradient variance (barren plateaus) |
| Robustness  | Adversarial attack utilities for hybrid models |

**Done when:** a published benchmark table in the docs, regenerated by one command.

## Beta v0.8 and v0.9: hardening and release candidates

**Status:** pending.

- Full API review; deprecations removed; type hints checked in CI.
- Batched execution and circuit caching profiled on the benchmark suite.
- Tutorials for every subpackage; user guide; contribution guide.
- `CITATION.cff` and a software paper.
- v0.9.x release candidates rerun the v0.5 hardware checks and the v0.7 benchmarks.

**Done when:** no breaking change is needed for one full release-candidate cycle.

## v1.0.0: stable

**Status:** pending.

Semantic-versioning guarantees on the public API, the `Production/Stable` classifier,
and `master` equal to the tagged release.

## After 1.0

Fault-tolerant (QRAM-based) CNN algorithms, a fuller quantum annealing toolkit for
vision, qudit and photonic representations, and 3D or video data such as quantum point
clouds. These are research directions rather than library basics.

## Image representations covered

| Representation        | Stores                                         | Qubits (2^n x 2^n, q bits) | Paper | Hanai |
|-----------------------|------------------------------------------------|----------------------------|-------|-------|
| FRQI                  | grey value as an angle on one colour qubit     | 2n + 1     | Le, Dong, Hirota, 2011 | 0.0.1 |
| NEQR                  | grey value as a q-bit basis string             | 2n + q     | Zhang, Lu, Gao, Wang, 2013 | 0.0.1 |
| QPIE / amplitude      | normalised pixels as amplitudes                | 2n         | Yao et al., 2017 | 0.0.1 |
| Angle                 | one pixel per qubit rotation                   | 2^(2n)     | standard feature map | 0.0.1 |
| Qubit Lattice         | one qubit per pixel, no entanglement           | 2^(2n)     | Venegas-Andraca, Bose, 2003 | 0.1 |
| Real Ket              | quadtree-built ket                             | 2n         | Latorre, 2005 | 0.1 |
| MCQI                  | RGBA as three angles on 3 colour qubits        | 2n + 3     | Sun et al., 2013 | 0.1 |
| NCQI                  | RGB as three 8-bit basis registers             | 2n + 24    | Sang, Wang, Niu, 2017 | 0.1 |
| GQIR / INEQR          | NEQR for arbitrary H x W                       | ceil(log2 H) + ceil(log2 W) + q | Jiang, Wang, Mu, 2015 | 0.1 |
| QSMC / QSNC           | colour and coordinates as angles on two qubits | 2n + 2     | Li et al., 2013 | 0.1 |
| QUALPI                | log-polar sampled image                        | r + theta + q | Zhang, Lu, Gao, Xu, 2013 | 0.2 |
| BRQI                  | one bit per (bit plane, position) address      | 2n + 1 + ceil(log2 q), so 2n + 4 for 8 bits | [Li et al., 2018](https://doi.org/10.1109/ACCESS.2018.2871691) | 0.3 |
| QRMW                  | multispectral images                           | 2n + log2(lambda) + q | Sahin, Yilmaz, 2018 | 0.7 |
| ZZ / IQP feature maps | features in a kernel circuit                   | features   | Havlicek et al., 2019 | 0.6 |
