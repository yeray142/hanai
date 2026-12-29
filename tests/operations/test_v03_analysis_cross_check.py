"""Independent classical cross-verification of Hanai v0.3 Wave 2A modules.

Cross-checks every Wave 2A public function in :mod:`hanai.encoders` and
:mod:`hanai.operations` against the independent pure NumPy/SciPy oracles in
``tests/operations/_v03_references.py``:

1. ``BRQIEncoder`` and ``brqi_embedding``
2. ``binary_erode``, ``binary_dilate``, ``neqr_erosion``, and ``neqr_dilation``
3. ``neqr_threshold`` and ``histogram_segmentation``
4. ``qseg_qubo``, ``simulated_annealing``, and ``qseg_segmentation``
5. ``neqr_feature_points``
6. ``swap_test``, ``image_similarity``, and ``grover_pattern_search``
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

from hanai.encoders import BRQIEncoder, brqi_embedding
from hanai.operations import (
    binary_dilate,
    binary_erode,
    grover_pattern_search,
    histogram_segmentation,
    image_similarity,
    neqr_dilation,
    neqr_erosion,
    neqr_feature_points,
    neqr_threshold,
    qseg_qubo,
    qseg_segmentation,
    simulated_annealing,
    swap_test,
)

_OPS_DIR = str(Path(__file__).resolve().parent)
if _OPS_DIR not in sys.path:
    sys.path.insert(0, _OPS_DIR)
import _v03_references as ref


# ---------------------------------------------------------------------------
# 1. BRQIEncoder & brqi_embedding
# ---------------------------------------------------------------------------


class TestBRQICrossCheck:
    @pytest.mark.parametrize(
        "shape,q,expected_wires",
        [
            ((4, 4), 8, 8),    # 2*2 + 4
            ((8, 8), 8, 10),   # 2*3 + 4
            ((16, 16), 8, 12), # 2*4 + 4
            ((4, 4), 4, 7),
            ((4, 4), 2, 6),
            ((4, 4), 1, 5),
            ((3, 3), 8, 8),
            ((2, 4), 3, 6),
            ((1, 1), 1, 1),
        ],
    )
    def test_num_wires_and_attributes(self, shape: tuple[int, int], q: int, expected_wires: int):
        enc = BRQIEncoder(intensity_bits=q)
        assert enc.q == q
        assert enc.differentiable is False
        assert enc.supports_batching is False
        assert enc.num_wires(shape) == expected_wires
        assert enc.num_wires(shape) == ref.brqi_num_wires(shape, q)

    @pytest.mark.parametrize(
        "image,q",
        [
            (ref.GREY_4X4_8BIT, 8),
            (ref.GREY_8X8_8BIT, 8),
            (ref.GREY_4X4_4BIT, 4),
            (ref.make_seeded_greyscale((4, 4), intensity_bits=2, seed=11), 2),
            (ref.make_seeded_greyscale((4, 4), intensity_bits=1, seed=12), 1),
            (ref.make_seeded_greyscale((3, 3), intensity_bits=4, seed=13), 4),
            (ref.make_seeded_greyscale((2, 4), intensity_bits=3, seed=14), 3),
            (np.array([[1.0]]), 1),
            (np.array([[0.0]]), 1),
        ],
    )
    def test_statevector_and_decode_match_reference(self, image: np.ndarray, q: int):
        enc = BRQIEncoder(intensity_bits=q)
        n_wires = enc.num_wires(image.shape)
        wires = list(range(n_wires))

        @qml.qnode(qml.device("default.qubit", wires=wires))
        def state_circuit():
            enc(image, wires)
            return qml.state()

        @qml.qnode(qml.device("default.qubit", wires=wires))
        def functional_state_circuit():
            brqi_embedding(image, wires, intensity_bits=q)
            return qml.state()

        @qml.qnode(qml.device("default.qubit", wires=wires))
        def probs_circuit():
            enc(image, wires)
            return enc.measure(wires)

        state = np.asarray(state_circuit())
        func_state = np.asarray(functional_state_circuit())
        expected_state = ref.brqi_target_state(image, intensity_bits=q, msb_first=True)

        np.testing.assert_allclose(state, expected_state, atol=1e-12)
        np.testing.assert_allclose(func_state, expected_state, atol=1e-12)

        decoded_hanai = enc.decode(probs_circuit(), image.shape)
        decoded_ref = ref.brqi_decode_state(state, image.shape, intensity_bits=q, msb_first=True)
        np.testing.assert_allclose(decoded_hanai, decoded_ref, atol=1e-12)
        np.testing.assert_allclose(decoded_hanai, image, atol=1e-12)

    def test_brqi_quantisation_parity_on_continuous_floats(self):
        rng = np.random.default_rng(77)
        continuous = rng.random((4, 4))
        for q in (1, 2, 4, 8):
            enc = BRQIEncoder(intensity_bits=q)
            wires = list(range(enc.num_wires(continuous.shape)))

            @qml.qnode(qml.device("default.qubit", wires=wires))
            def circuit():
                enc(continuous, wires)
                return enc.measure(wires)

            decoded = enc.decode(circuit(), continuous.shape)
            expected = ref.dequantise_levels(ref.quantise_levels(continuous, q), q)
            np.testing.assert_allclose(decoded, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Binary morphology: binary_erode, binary_dilate, neqr_erosion, neqr_dilation
# ---------------------------------------------------------------------------


class TestMorphologyCrossCheck:
    @pytest.mark.parametrize("k", [1, 3, 5])
    @pytest.mark.parametrize("init_out", [0, 1])
    def test_binary_erode_and_dilate_truth_tables(self, k: int, init_out: int):
        wires = list(range(k + 1))

        @qml.qnode(qml.device("default.qubit", wires=wires))
        def run_op(bits, op):
            qml.BasisState(np.array([*bits, init_out]), wires=wires)
            op(wires[:k], wires[k])
            return qml.probs(wires=wires)

        for bits in itertools.product((0, 1), repeat=k):
            and_bit = int(all(bits)) ^ init_out
            or_bit = int(any(bits)) ^ init_out

            idx_er = sum(b << (k - i) for i, b in enumerate(bits)) | and_bit
            idx_di = sum(b << (k - i) for i, b in enumerate(bits)) | or_bit

            assert float(run_op(bits, binary_erode)[idx_er]) == pytest.approx(1.0, abs=1e-12)
            assert float(run_op(bits, binary_dilate)[idx_di]) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize(
        "structure",
        [
            None,
            ref.CROSS_5,
            ref.SQUARE_3,
            # Asymmetric 3x3 structuring elements (testing p + offset vs p - offset!)
            np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8),
            np.array([[0, 1, 1], [1, 0, 0], [0, 0, 1]], dtype=np.uint8),
            # 1x3 asymmetric horizontal kernel
            np.array([[1, 1, 0]], dtype=np.uint8),
            # >9 active cells (13-pixel 5x5 diamond) to exercise multi-group chunking
            np.array(
                [
                    [0, 0, 1, 0, 0],
                    [0, 1, 1, 1, 0],
                    [1, 1, 1, 1, 1],
                    [0, 1, 1, 1, 0],
                    [0, 0, 1, 0, 0],
                ],
                dtype=np.uint8,
            ),
        ],
    )
    def test_neqr_erosion_and_dilation_match_numpy_and_scipy(self, structure):
        corner = np.zeros((4, 4), dtype=np.uint8)
        corner[0, 0] = 1
        rect = ref.make_seeded_binary((3, 5), seed=21)
        images = [ref.BINARY_4X4, ref.BINARY_8X8, corner, rect, np.zeros((4, 4), dtype=np.uint8), np.ones((4, 4), dtype=np.uint8)]

        for img in images:
            got_er = neqr_erosion(img, structure)
            got_di = neqr_dilation(img, structure)
            exp_er = ref.binary_erosion_ref(img, structure).astype(bool)
            exp_di = ref.binary_dilation_ref(img, structure).astype(bool)

            assert got_er.dtype == np.bool_
            assert got_di.dtype == np.bool_
            np.testing.assert_array_equal(got_er, exp_er)
            np.testing.assert_array_equal(got_di, exp_di)

            if ref._scipy_ndimage is not None:
                sp_er = ref.scipy_binary_morphology_ref(img, "erosion", structure).astype(bool)
                sp_di = ref.scipy_binary_morphology_ref(img, "dilation", structure).astype(bool)
                np.testing.assert_array_equal(got_er, sp_er)
                np.testing.assert_array_equal(got_di, sp_di)

    def test_asymmetric_duality_law(self):
        asym = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8)
        reflected = asym[::-1, ::-1]
        for img in (ref.BINARY_4X4, ref.BINARY_8X8):
            # Duality: dilate(A, B) == ~erode(~A, reflect(B))
            lhs = neqr_dilation(img, asym)
            rhs = ~neqr_erosion(1 - img, reflected)
            np.testing.assert_array_equal(lhs, rhs)
            # And verify the asymmetric kernel actually differs from its reflection on BINARY_4X4
            if img is ref.BINARY_4X4:
                assert not np.array_equal(neqr_dilation(img, asym), neqr_dilation(img, reflected))


# ---------------------------------------------------------------------------
# 3. Thresholding & histogram segmentation
# ---------------------------------------------------------------------------


class TestSegmentationCrossCheck:
    @pytest.mark.parametrize("q", [2, 4, 8])
    @pytest.mark.parametrize("threshold", [0.0, 0.25, 0.5, 128.0 / 255.0, 1.0])
    def test_neqr_threshold_matches_reference(self, q: int, threshold: float):
        for img in (ref.BIMODAL_3X3, ref.BIMODAL_4X4, ref.GREY_4X4_8BIT, ref.GREY_4X4_4BIT):
            got = neqr_threshold(img, threshold, intensity_bits=q)
            expected = ref.threshold_ref(img, threshold, intensity_bits=q, inclusive=True).astype(bool)
            assert got.dtype == np.bool_
            np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("q", [4, 8])
    def test_histogram_segmentation_auto_otsu_matches_reference(self, q: int):
        seeded = ref.make_seeded_greyscale((4, 4), intensity_bits=q, seed=31)
        for img in (ref.BIMODAL_3X3, ref.BIMODAL_4X4, ref.GREY_4X4_4BIT, seeded):
            got = histogram_segmentation(img, thresholds=None, intensity_bits=q)
            t_otsu = ref.otsu_threshold_ref(img, intensity_bits=q)
            expected = ref.threshold_ref(img, t_otsu, intensity_bits=q, is_level=True)
            np.testing.assert_array_equal(got, expected)

        # Bimodal patches recover exact ground-truth masks
        np.testing.assert_array_equal(
            histogram_segmentation(ref.BIMODAL_3X3, intensity_bits=q), ref.BIMODAL_3X3_MASK
        )
        np.testing.assert_array_equal(
            histogram_segmentation(ref.BIMODAL_4X4, intensity_bits=q), ref.BIMODAL_4X4_MASK
        )

    @pytest.mark.parametrize("fill_val", [0.0, 0.5, 1.0])
    def test_histogram_segmentation_constant_image_returns_zeros(self, fill_val: float):
        const = np.full((3, 4), fill_val, dtype=np.float64)
        got = histogram_segmentation(const, thresholds=None, intensity_bits=4)
        np.testing.assert_array_equal(got, np.zeros((3, 4), dtype=int))

    def test_histogram_segmentation_explicit_multilevel_matches_digitize(self):
        # 3-class segmentation on MULTILEVEL_4X4
        thresholds = [80.0 / 255.0, 180.0 / 255.0]
        got = histogram_segmentation(ref.MULTILEVEL_4X4, thresholds=thresholds, intensity_bits=8)
        expected = ref.histogram_segmentation_ref(ref.MULTILEVEL_4X4, thresholds, intensity_bits=8)
        np.testing.assert_array_equal(got, expected)

        # 4-class segmentation on GREY_4X4_8BIT
        t4 = [0.25, 0.5, 0.75]
        got4 = histogram_segmentation(ref.GREY_4X4_8BIT, thresholds=t4, intensity_bits=8)
        exp4 = ref.histogram_segmentation_ref(ref.GREY_4X4_8BIT, t4, intensity_bits=8)
        np.testing.assert_array_equal(got4, exp4)

        # Single scalar threshold matches neqr_threshold
        got_single = histogram_segmentation(ref.BIMODAL_4X4, thresholds=0.5, intensity_bits=8)
        np.testing.assert_array_equal(got_single.astype(bool), neqr_threshold(ref.BIMODAL_4X4, 0.5, 8))

        # Two distinct floats that collapse to the same quantised grid slot at q=2
        # match np.digitize on decoded float levels
        img2 = np.array([[0.0, 1.0 / 3.0], [2.0 / 3.0, 1.0]])
        t_close = [0.1, 0.2]
        got_close = histogram_segmentation(img2, thresholds=t_close, intensity_bits=2)
        exp_close = np.digitize(ref.dequantise_levels(ref.quantise_levels(img2, 2), 2), bins=t_close)
        np.testing.assert_array_equal(got_close, exp_close)


# ---------------------------------------------------------------------------
# 4. Q-Seg QUBO, simulated_annealing, qseg_segmentation
# ---------------------------------------------------------------------------


def _independent_niels_qubo(image: np.ndarray, sigma: float = 0.2, connectivity: int = 4) -> np.ndarray:
    """Independent classical reconstruction of the rescaled signed Gaussian graph-cut QUBO."""
    arr = np.asarray(image, dtype=np.float64)
    h, w = arr.shape
    n = h * w
    deltas = [(0, 1), (1, 0)] if connectivity == 4 else [(0, 1), (1, 0), (1, 1), (1, -1)]
    edges: list[tuple[int, int, float]] = []
    for y in range(h):
        for x in range(w):
            i = y * w + x
            for dy, dx in deltas:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    j = ny * w + nx
                    d2 = (arr[y, x] - arr[ny, nx]) ** 2
                    edges.append((i, j, d2))
    if not edges:
        return np.zeros((n, n), dtype=np.float64)

    d2_vals = np.array([e[2] for e in edges], dtype=np.float64)
    sims = np.exp(-d2_vals / (2.0 * sigma * sigma))
    s_min, s_max = float(np.min(sims)), float(np.max(sims))
    if np.ptp(d2_vals) == 0.0:
        w_edges = 2.0 * sims - 1.0
    else:
        w_edges = 2.0 * (sims - s_min) / (s_max - s_min) - 1.0

    w_mat = np.zeros((n, n), dtype=np.float64)
    for (i, j, _), wij in zip(edges, w_edges):
        w_mat[i, j] = wij
        w_mat[j, i] = wij
    return ref.graph_cut_qubo(w_mat, objective="min_cut", upper_triangular=False)


class TestQSegCrossCheck:
    @pytest.mark.parametrize("connectivity", [4, 8])
    @pytest.mark.parametrize("sigma", [0.1, 0.2, 0.5])
    def test_qseg_qubo_symmetry_invariants_and_formula(self, connectivity: int, sigma: float):
        for img in (
            ref.BIMODAL_3X3,
            ref.BIMODAL_4X4,
            np.full((3, 3), 0.4),  # equal edge contrasts (delta == 0 everywhere)
            np.array([[0.0, 0.5], [0.5, 0.0]]),  # equal non-zero axial contrasts
            np.array([[0.3]]),  # 1x1 edge-less graph
        ):
            q_hanai = qseg_qubo(img, sigma=sigma, connectivity=connectivity)
            q_ref = _independent_niels_qubo(img, sigma=sigma, connectivity=connectivity)

            np.testing.assert_allclose(q_hanai, q_hanai.T, atol=1e-12)
            np.testing.assert_allclose(q_hanai.sum(axis=1), 0.0, atol=1e-12)
            np.testing.assert_allclose(q_hanai, q_ref, atol=1e-10)

            # Label-swap symmetry E(x) == E(1 - x) and E(0) == E(1) == 0
            n = img.size
            assert ref.qubo_energy(q_hanai, np.zeros(n)) == pytest.approx(0.0, abs=1e-12)
            assert ref.qubo_energy(q_hanai, np.ones(n)) == pytest.approx(0.0, abs=1e-12)
            rng = np.random.default_rng(42 + n)
            for _ in range(10):
                x = rng.integers(0, 2, size=n)
                assert ref.qubo_energy(q_hanai, x) == pytest.approx(
                    ref.qubo_energy(q_hanai, 1 - x), abs=1e-12
                )

    @pytest.mark.parametrize(
        "patch,gt_mask",
        [
            (ref.BIMODAL_3X3, ref.BIMODAL_3X3_MASK),
            (ref.BIMODAL_4X4, ref.BIMODAL_4X4_MASK),
        ],
    )
    @pytest.mark.parametrize("connectivity", [4, 8])
    def test_sa_and_qseg_match_exact_bruteforce_ground_state(
        self, patch: np.ndarray, gt_mask: np.ndarray, connectivity: int
    ):
        q_mat = qseg_qubo(patch, sigma=0.2, connectivity=connectivity)
        bf_x, bf_energy, all_opt = ref.solve_qubo_bruteforce(q_mat)

        # Unique optimum up to global label flip
        assert len(all_opt) == 2
        np.testing.assert_array_equal(all_opt[0], 1 - all_opt[1])
        assert bf_energy < 0.0

        # simulated_annealing hits exact brute-force minimum energy
        sa_x = simulated_annealing(q_mat, seed=0, num_reads=32, sweeps=100)
        assert ref.qubo_energy(q_mat, sa_x) == pytest.approx(bf_energy, abs=1e-12)

        # qseg_segmentation recovers ground truth with label-swap-invariant accuracy & IoU == 1.0
        seg_mask = qseg_segmentation(patch, sigma=0.2, connectivity=connectivity, seed=0)
        assert seg_mask.dtype == np.bool_
        metrics_gt = ref.segmentation_metrics(seg_mask, gt_mask)
        metrics_bf = ref.segmentation_metrics(seg_mask, bf_x.reshape(patch.shape))
        assert metrics_gt["accuracy"] == pytest.approx(1.0)
        assert metrics_gt["iou"] == pytest.approx(1.0)
        assert metrics_gt["mean_iou"] == pytest.approx(1.0)
        assert metrics_gt["dice"] == pytest.approx(1.0)
        assert metrics_bf["accuracy"] == pytest.approx(1.0)

        # Also cross-check against our independent _v03_references QUBO ground state
        ref_bf_x, _, _ = ref.solve_qubo_bruteforce(ref.qseg_qubo_ref(patch, connectivity=connectivity))
        assert ref.segmentation_metrics(seg_mask, ref_bf_x.reshape(patch.shape))["accuracy"] == pytest.approx(1.0)

    def test_simulated_annealing_handles_upper_triangular_reference_qubo(self):
        # _v03_references.qseg_qubo_ref defaults to upper-triangular (asymmetric) Q
        q_upper = ref.qseg_qubo_ref(ref.BIMODAL_3X3, connectivity=4, upper_triangular=True)
        _, bf_e, _ = ref.solve_qubo_bruteforce(q_upper)
        sa_x = simulated_annealing(q_upper, seed=0, num_reads=32, sweeps=100)
        assert ref.qubo_energy(q_upper, sa_x) == pytest.approx(bf_e, abs=1e-12)

    def test_sa_matches_bruteforce_on_noisy_bimodal_patch(self):
        rng = np.random.default_rng(123)
        noisy = np.clip(ref.BIMODAL_3X3 + rng.normal(0.0, 0.08, size=(3, 3)), 0.0, 1.0)
        q_mat = qseg_qubo(noisy, sigma=0.2, connectivity=4)
        _, bf_e, _ = ref.solve_qubo_bruteforce(q_mat)
        sa_x = simulated_annealing(q_mat, seed=0, num_reads=32, sweeps=100)
        assert ref.qubo_energy(q_mat, sa_x) == pytest.approx(bf_e, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Feature point extraction: neqr_feature_points
# ---------------------------------------------------------------------------


class TestFeaturePointsCrossCheck:
    @pytest.mark.parametrize("connectivity", [4, 8])
    @pytest.mark.parametrize("wrap", [True, False])
    @pytest.mark.parametrize("threshold", [0.0, 0.3, 1.0])
    def test_neqr_feature_points_matches_local_extrema_ref(
        self, connectivity: int, wrap: bool, threshold: float
    ):
        # Test peaks/valleys, tie plateaus, seeded random, and flat images at default q=3
        q = 3
        plateau = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],  # 2-pixel tie plateau -> neither pixel is a strict extremum!
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        seeded = ref.make_seeded_greyscale((4, 4), intensity_bits=q, seed=55)
        flat = np.full((4, 4), 0.5)
        images = [ref.FEATURE_PATCH_4X4, plateau, seeded, flat]

        limit = max(1, int(np.searchsorted(np.arange(1 << q) / ((1 << q) - 1), threshold)))
        boundary = "wrap" if wrap else "edge"

        for img in images:
            got = neqr_feature_points(
                img, threshold=threshold, intensity_bits=q, connectivity=connectivity, wrap=wrap
            )
            expected = ref.local_extrema_ref(
                img,
                intensity_bits=q,
                connectivity=connectivity,
                threshold=limit,
                mode="both",
                boundary=boundary,
                margin="all",
            ).astype(bool)
            assert got.dtype == np.bool_
            np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("q,connectivity", [(1, 4), (4, 8), (8, 4)])
    def test_neqr_feature_points_bit_depths_and_block_slicing(self, q: int, connectivity: int):
        # q=8 on 4x4 exercises multi-block slicing (block = 2**(18 - 16) = 4 -> 4 blocks)
        threshold = 0.0 if q == 1 else 50.0 / 255.0
        limit = max(1, int(np.searchsorted(np.arange(1 << q) / ((1 << q) - 1), threshold)))
        got = neqr_feature_points(
            ref.FEATURE_PATCH_4X4,
            threshold=threshold,
            intensity_bits=q,
            connectivity=connectivity,
            wrap=True,
        )
        exp = ref.local_extrema_ref(
            ref.FEATURE_PATCH_4X4,
            intensity_bits=q,
            connectivity=connectivity,
            threshold=limit,
            boundary="wrap",
        ).astype(bool)
        np.testing.assert_array_equal(got, exp)

    def test_neqr_feature_points_8x8_and_edge_shapes(self):

        # 8x8 patch at q=3
        got_8x8 = neqr_feature_points(
            ref.FEATURE_PATCH_8X8, threshold=0.3, intensity_bits=3, connectivity=8, wrap=False
        )
        limit = max(1, int(np.searchsorted(np.arange(8) / 7.0, 0.3)))
        exp_8x8 = ref.local_extrema_ref(
            ref.FEATURE_PATCH_8X8, intensity_bits=3, connectivity=8, threshold=limit, boundary="edge"
        ).astype(bool)
        np.testing.assert_array_equal(got_8x8, exp_8x8)
        assert list(map(tuple, np.argwhere(got_8x8))) == [(2, 2), (5, 6)]

        # 2x2 and 1x4 edge cases: wrap=False excludes all outer border pixels -> all False
        for small in (np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0, 1.0, 0.0, 1.0]])):
            got_nw = neqr_feature_points(small, intensity_bits=2, connectivity=4, wrap=False)
            np.testing.assert_array_equal(got_nw, np.zeros(small.shape, dtype=bool))
            got_w = neqr_feature_points(small, intensity_bits=2, connectivity=4, wrap=True)
            exp_w = ref.local_extrema_ref(small, intensity_bits=2, connectivity=4, threshold=1, boundary="wrap").astype(bool)
            np.testing.assert_array_equal(got_w, exp_w)


# ---------------------------------------------------------------------------
# 6. Image comparison & pattern search: swap_test, image_similarity, grover_pattern_search
# ---------------------------------------------------------------------------


class TestMatchingCrossCheck:
    @pytest.mark.parametrize(
        "angles_left,angles_right",
        [
            ([0.0], [0.0]),                         # identical |0>, |0>
            ([0.0], [np.pi]),                       # orthogonal |0>, |1>
            ([np.pi / 2], [0.0]),                   # |+>, |0> -> overlap 1/sqrt(2)
            ([0.3, 1.1], [0.3, 1.1]),               # identical 2-qubit product
            ([0.3, 1.1], [1.2, 2.5]),               # general 2-qubit product
            ([0.4, 0.9, 1.7], [0.8, 0.2, 2.1]),     # 3-qubit product
        ],
    )
    def test_swap_test_ancilla_prob_matches_analytic_formula(
        self, angles_left: list[float], angles_right: list[float]
    ):
        k = len(angles_left)
        left = list(range(k))
        right = list(range(k, 2 * k))
        anc = 2 * k

        @qml.qnode(qml.device("default.qubit", wires=k))
        def prep(angles):
            for w, th in enumerate(angles):
                qml.RY(th, wires=w)
            return qml.state()

        @qml.qnode(qml.device("default.qubit", wires=2 * k + 1))
        def run_swap():
            for w, th in zip(left, angles_left):
                qml.RY(th, wires=w)
            for w, th in zip(right, angles_right):
                qml.RY(th, wires=w)
            swap_test(left, right, anc)
            return qml.probs(wires=anc)

        overlap = ref.state_overlap_ref(prep(angles_left), prep(angles_right))
        p0, p1 = run_swap()
        assert float(p0) == pytest.approx(ref.swap_test_prob_zero_ref(overlap), abs=1e-12)
        assert float(p0 - p1) == pytest.approx(overlap ** 2, abs=1e-12)

    def test_image_similarity_matches_neqr_overlap_ref(self):
        # Identical, disjoint, and 13/16 = 0.8125 partial match
        img_a = ref.GREY_4X4_8BIT.copy()
        img_b = ref.GREY_4X4_8BIT.copy()
        img_b[0, 0] = 1.0
        img_b[1, 2] = 0.0
        img_b[3, 3] = 0.0

        assert image_similarity(img_a, img_a, intensity_bits=8) == pytest.approx(1.0)
        assert image_similarity(img_a, 1.0 - img_a, intensity_bits=8) == pytest.approx(
            ref.neqr_overlap_ref(img_a, 1.0 - img_a, intensity_bits=8)
        )
        assert image_similarity(img_a, img_b, intensity_bits=8) == pytest.approx(13.0 / 16.0)
        assert image_similarity(img_a, img_b, intensity_bits=8) == pytest.approx(
            ref.neqr_overlap_ref(img_a, img_b, intensity_bits=8)
        )

        # All 32 pixel values distinct across a 16-pixel chunk (exercises q=5 relabelling)
        distinct_a = np.arange(16, dtype=np.float64).reshape(4, 4) / 255.0
        distinct_b = (np.arange(16, dtype=np.float64).reshape(4, 4) + 100.0) / 255.0
        assert image_similarity(distinct_a, distinct_b, intensity_bits=8) == pytest.approx(0.0)

        # Multi-chunk 8x8 (4 chunks of 16), non-power-of-two 3x3, 5x5 (16 + 9), and 1x1
        for shape, q, seed in [((8, 8), 8, 1), ((3, 3), 4, 2), ((5, 5), 4, 3), ((1, 1), 8, 4)]:
            x = ref.make_seeded_greyscale(shape, intensity_bits=q, seed=seed)
            y = x.copy()
            y.flat[::3] = 1.0 - y.flat[::3]
            got = image_similarity(x, y, intensity_bits=q)
            expected = ref.neqr_overlap_ref(x, y, intensity_bits=q)
            assert got == pytest.approx(expected, abs=1e-12)

        # Continuous floats that quantise to the same 2-bit level count as equal
        f1 = np.array([[0.0, 0.30], [0.70, 1.0]])
        f2 = np.array([[0.05, 0.35], [0.65, 0.95]])
        assert image_similarity(f1, f2, intensity_bits=2) == pytest.approx(
            ref.neqr_overlap_ref(f1, f2, intensity_bits=2)
        )

    @pytest.mark.parametrize(
        "label,host,pat,wrap",
        [
            ("0_match_valid", ref.PATTERN_HOST_0_MATCH, ref.PATTERN_2X2, False),
            ("0_match_wrap", ref.PATTERN_HOST_0_MATCH, ref.PATTERN_2X2, True),
            ("1_match_valid", ref.PATTERN_HOST_1_MATCH, ref.PATTERN_2X2, False),
            ("multi_match_valid", ref.PATTERN_HOST_MULTI_MATCH, ref.PATTERN_2X2, False),
            ("multi_match_wrap", ref.PATTERN_HOST_MULTI_MATCH, ref.PATTERN_2X2, True),
            ("overlap_valid", ref.PATTERN_HOST_OVERLAP, ref.PATTERN_2X2, False),
            ("overlap_wrap", ref.PATTERN_HOST_OVERLAP, ref.PATTERN_2X2, True),
            ("all_match_valid", np.ones((4, 4), dtype=np.uint8), np.ones((2, 2), dtype=np.uint8), False),
            ("all_match_wrap", np.ones((4, 4), dtype=np.uint8), np.ones((2, 2), dtype=np.uint8), True),
            ("full_size_match", ref.PATTERN_2X2, ref.PATTERN_2X2, False),
            ("full_size_miss", ref.PATTERN_2X2, 1 - ref.PATTERN_2X2, False),
            ("rect_3x5_1x3_valid", ref.make_seeded_binary((3, 5), seed=40), np.array([[1, 0, 1]], dtype=np.uint8), False),
            ("rect_3x5_1x3_wrap", ref.make_seeded_binary((3, 5), seed=40), np.array([[1, 0, 1]], dtype=np.uint8), True),
            ("rect_3x5_2x2_valid", ref.make_seeded_binary((3, 5), seed=41), np.array([[0, 1], [1, 0]], dtype=np.uint8), False),
            ("rect_3x5_2x2_wrap", ref.make_seeded_binary((3, 5), seed=41), np.array([[0, 1], [1, 0]], dtype=np.uint8), True),
        ],
    )
    def test_grover_pattern_search_matches_reference_across_fixtures(self, label, host, pat, wrap):
        boundary = "wrap" if wrap else "valid"
        got = grover_pattern_search(host, pat, wrap=wrap)
        expected = ref.pattern_search_ref(host, pat, boundary=boundary)
        assert got == expected, f"Mismatch for {label} (wrap={wrap}): got {got}, expected {expected}"
