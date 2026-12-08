# Roadmap

Hanai goes from Alpha v0.0.1 to a stable v1.0.0 in steps with one theme each:
representations, image processing, image analysis and security, quantum neural layers,
backends and hardware, generative and attention models, data and benchmarks, then two
hardening releases. Each version has a **done when** gate that must pass before it is
tagged.

The order follows dependencies. Encoders come first because every processing algorithm
and most QML layers assume a specific image representation (FRQI, NEQR, amplitude).
Qiskit support lands at v0.5, once the API it has to plug into is settled. `dev` merges
into `master` first at Beta v0.1, then at every minor release (see {doc}`releasing`).

This is a plan, not a promise: scope and order may change, and the {doc}`changelog`
records what actually shipped.

## At a glance

| Version | Stage  | Theme                                    | Status          |
|---------|--------|------------------------------------------|-----------------|
| 0.0.1   | Alpha  | First encoders, operations, QNN layer    | Done            |
| 0.0.2   | Alpha  | Tidy the alpha: API, docs, release tooling | Done          |
| 0.1     | Beta   | Representations and core API             | **This release** (0.1.1) |
| 0.2     | Beta   | Quantum image processing                 | Next            |
| 0.3     | Beta   | Image analysis and security              | Planned         |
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

| Category  | Deliverables |
|-----------|--------------|
| API       | Export `BaseQNN` from `hanai.qnn`; one public import path per class; docstrings on every public symbol |
| Packaging | `CHANGELOG.md`; first upload to TestPyPI; git tags per release |
| Quality   | Coverage report in CI; docs pages for `hanai.qnn` and `hanai.layers` |

**Done when:** `pip install hanai` from TestPyPI runs the quanvolution example.

## Beta v0.1: representations and core API (this release)

| Category  | Deliverables |
|-----------|--------------|
| Encoders  | Qubit Lattice, Real Ket, MCQI, NCQI, GQIR/INEQR (non-power-of-two sizes), QSMC/QSNC |
| Encoders  | Colour images and batches through the existing `ImageEncoder` interface |
| Readout   | Shot-based decode for every encoder; `state_to_image` utility for statevector checks |
| Resources | `hanai.resources`: qubits, depth, two-qubit gate count per circuit |
| Docs      | Encoder gallery notebook comparing qubits and fidelity per representation |

**Done when:** each encoder round-trips (encode then decode) on 4x4 and 8x8 test
images within tolerance. First PyPI release and first `dev` to `master` merge.

Shipped as planned. The gate is `tests/encoders/test_release_gate.py`. Batches use
parameter broadcasting, so the basis encodings (NEQR, GQIR, NCQI) encode one image at a
time. Shot-based decoding is tested for every encoder.

**0.1.1** adds low-rank compression to FRQI, NEQR and amplitude (QPIE) encoding
(`rank=` / `fidelity=`, after arXiv:2606.10874) and `hanai.resources.compression_tradeoff`
to measure depth against accuracy.

## Beta v0.2: quantum image processing

| Category          | Deliverables |
|-------------------|--------------|
| Geometric         | Translation (cyclic and full), scaling up and down, arbitrary rotation via QUALPI |
| Pixel and colour  | Inversion, colour-qubit transforms, MCQI channel operations |
| Transforms        | QFT, Hadamard and Haar/D4 wavelet transforms on images |
| Filtering         | Frequency-domain low-pass and high-pass |
| Edge detection    | QSobel on NEQR; one Laplacian-style variant next to the existing QHED |

**Done when:** every operation matches a NumPy reference implementation on small
images in tests.

**Status:** the geometric tools are built on `release/v0.2`: cyclic and full translation,
scaling up and down by powers of two, and the QUALPI encoder with arbitrary rotation and
zoom. Inversion is done; the colour, transform, filtering and edge-detection items remain.

## Beta v0.3: image analysis and security

| Category      | Deliverables |
|---------------|--------------|
| Morphology    | Erosion and dilation on binary NEQR images |
| Segmentation  | Histogram thresholding; Q-Seg as a QUBO (simulated annealing locally, D-Wave optional) |
| Features and matching | Feature point extraction; swap-test image similarity; Grover pattern search |
| Security      | Watermarking (geometric and LSB), LSB steganography, encryption and scrambling; BRQI encoder |

**Done when:** watermark embed and extract recover the mark exactly on simulators.

## Beta v0.4: quantum neural layers

| Category  | Deliverables |
|-----------|--------------|
| Layers    | Trainable quanvolution with stride, padding, channels; QCCNN; QCNN conv and pooling layers |
| Models    | Data re-uploading, tree tensor network and MPS classifiers; transfer-learning quantum head |
| API       | `BaseQNN` generalised so any encoder plus ansatz becomes a `torch.nn.Module` |
| Data      | Minimal `hanai.data`: MNIST and Fashion-MNIST, resized, with patch extraction |
| Docs      | One end-to-end notebook per layer, each with a matched classical baseline |

**Done when:** each layer trains on 8x8 MNIST to a reported accuracy, with seeds fixed.

## Beta v0.5: backends, hardware and noise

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

| Category    | Deliverables |
|-------------|--------------|
| Generative  | Patch QGAN, PQWGAN, quantum autoencoder; quantum diffusion as experimental |
| Attention   | Quantum vision transformer (orthogonal layers), QSAN, QSANN-style attention |
| Kernels     | Fidelity and projected quantum kernels with scikit-learn compatible SVM wrappers |
| Encoders    | Quantum feature maps (ZZ, IQP) as encoders |

**Done when:** patch QGAN reproduces the 8x8 digit generation of Huang et al. (2021)
in simulation.

## Beta v0.7: data and benchmarks

| Category    | Deliverables |
|-------------|--------------|
| Data        | Full `hanai.data`: CIFAR-10, MedMNIST v2, bars-and-stripes, PCA and patch pipelines; QRMW for multispectral images |
| Benchmarks  | `hanai.benchmarks` suite following Bowles, Ahmed, Schuld (2024): classical baselines, hyperparameter search for both sides |
| Diagnostics | Expressibility, entangling capability, gradient variance (barren plateaus) |
| Robustness  | Adversarial attack utilities for hybrid models |

**Done when:** a published benchmark table in the docs, regenerated by one command.

## Beta v0.8 and v0.9: hardening and release candidates

- Full API review; deprecations removed; type hints checked in CI.
- Batched execution and circuit caching profiled on the benchmark suite.
- Tutorials for every subpackage; user guide; contribution guide.
- `CITATION.cff` and a software paper.
- v0.9.x release candidates rerun the v0.5 hardware checks and the v0.7 benchmarks.

**Done when:** no breaking change is needed for one full release-candidate cycle.

## v1.0.0: stable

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
| BRQI                  | one bit plane per qubit slice                  | 2n + 3     | Li et al., 2018 | 0.3 |
| QRMW                  | multispectral images                           | 2n + log2(lambda) + q | Sahin, Yilmaz, 2018 | 0.7 |
| ZZ / IQP feature maps | features in a kernel circuit                   | features   | Havlicek et al., 2019 | 0.6 |
