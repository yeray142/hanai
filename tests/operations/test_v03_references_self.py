"""Self-tests verifying all independent classical v0.3 reference implementations and fixtures.

Every reference function and fixture in :mod:`tests.operations._v03_references` is tested
against mathematical invariants, analytic identities, brute-force checks, and (where
installed) ``scipy.ndimage`` so this module serves as a trusted ground-truth oracle when
cross-verifying the v0.3 quantum implementations.
"""

from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path

_OPS_DIR = str(Path(__file__).resolve().parent)
if _OPS_DIR not in sys.path:
    sys.path.insert(0, _OPS_DIR)
import _v03_references as ref



# ---------------------------------------------------------------------------
# 1. Quantisation & BRQI bitplane references
# ---------------------------------------------------------------------------


class TestBRQIReference:
    @pytest.mark.parametrize("q", [1, 2, 3, 4, 8])
    @pytest.mark.parametrize("msb_first", [True, False])
    def test_pack_unpack_roundtrip_levels(self, q: int, msb_first: bool):
        rng = np.random.default_rng(100 + q)
        levels = rng.integers(0, 1 << q, size=(4, 4), dtype=np.int64)
        planes = ref.brqi_unpack_bitplanes(levels, q, is_levels=True, msb_first=msb_first)
        assert planes.shape == (q, 4, 4)
        assert planes.dtype == np.uint8
        assert set(np.unique(planes)).issubset({0, 1})

        recovered = ref.brqi_pack_bitplanes(planes, msb_first=msb_first, return_levels=True)
        np.testing.assert_array_equal(recovered, levels)

    def test_bitplane_ordering_msb_vs_lsb(self):
        # 4-bit value 13 = 0b1101 -> MSB-first [1, 1, 0, 1], LSB-first [1, 0, 1, 1]
        levels = np.array([[13, 2], [0, 15]], dtype=np.int64)
        msb = ref.brqi_unpack_bitplanes(levels, 4, is_levels=True, msb_first=True)
        lsb = ref.brqi_unpack_bitplanes(levels, 4, is_levels=True, msb_first=False)
        np.testing.assert_array_equal(msb[:, 0, 0], [1, 1, 0, 1])
        np.testing.assert_array_equal(lsb[:, 0, 0], [1, 0, 1, 1])
        np.testing.assert_array_equal(msb[::-1], lsb)

    def test_brqi_qubit_counts(self):
        # 2^n x 2^n 8-bit image -> 2n + 4 qubits (Li et al. 2018 / Clara's verified formula)
        assert ref.brqi_num_wires((4, 4), 8) == 8   # n=2 -> 2*2 + 4 = 8
        assert ref.brqi_num_wires((8, 8), 8) == 10  # n=3 -> 2*3 + 4 = 10
        assert ref.brqi_num_wires((4, 4), 2) == 6   # 1 + 1 + 4 = 6
        assert ref.brqi_num_wires((4, 4), 1) == 5   # 1 + 0 + 4 = 5

    @pytest.mark.parametrize(
        "image,q",
        [
            (ref.GREY_4X4_8BIT, 8),
            (ref.GREY_8X8_8BIT, 8),
            (ref.GREY_4X4_4BIT, 4),
            (ref.make_seeded_greyscale((4, 4), intensity_bits=3, seed=5), 3),
            (ref.make_seeded_greyscale((3, 3), intensity_bits=4, seed=6), 4),
        ],
    )
    def test_brqi_state_roundtrip_and_norm(self, image: np.ndarray, q: int):
        state = ref.brqi_target_state(image, intensity_bits=q)
        assert state.shape == (1 << ref.brqi_num_wires(image.shape, q),)
        assert float(np.sum(np.abs(state) ** 2)) == pytest.approx(1.0, abs=1e-12)
        decoded = ref.brqi_decode_state(state, image.shape, intensity_bits=q)
        np.testing.assert_allclose(decoded, image, atol=1e-12)

    def test_brqi_validation_errors(self):
        with pytest.raises(ValueError, match="intensity_bits"):
            ref.quantise_levels(ref.GREY_4X4_8BIT, 0)
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            ref.quantise_levels(np.array([[1.2, 0.0], [0.0, 0.5]]), 8)
        with pytest.raises(ValueError, match="binary"):
            ref.brqi_pack_bitplanes(np.full((2, 2, 2), 2))
        with pytest.raises(ValueError, match="statevector"):
            ref.brqi_decode_state(np.zeros(4), (4, 4), 8)


# ---------------------------------------------------------------------------
# 2. Binary morphology references
# ---------------------------------------------------------------------------


class TestBinaryMorphologyReference:
    def test_wrap_around_cross5_hand_verified(self):
        # Single foreground pixel at corner (0, 0) in 4x4 image
        img = np.zeros((4, 4), dtype=np.uint8)
        img[0, 0] = 1
        dil = ref.binary_dilation_ref(img)
        expected_dil = np.zeros((4, 4), dtype=np.uint8)
        for r, c in [(0, 0), (0, 1), (0, 3), (1, 0), (3, 0)]:
            expected_dil[r, c] = 1
        np.testing.assert_array_equal(dil, expected_dil)

        # Eroding the dilated single-pixel cross recovers the single pixel at (0, 0)
        er = ref.binary_erosion_ref(dil)
        np.testing.assert_array_equal(er, img)

    def test_duality_and_monotonicity(self):
        asym_se = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8)
        reflected_se = asym_se[::-1, ::-1]
        for img in (ref.BINARY_4X4, ref.BINARY_8X8):
            for se, se_ref in [(ref.CROSS_5, ref.CROSS_5), (ref.SQUARE_3, ref.SQUARE_3), (asym_se, reflected_se)]:
                er = ref.binary_erosion_ref(img, se)
                di = ref.binary_dilation_ref(img, se)
                # Duality: dilate(A, B) == 1 - erode(1 - A, reflect(B))
                dual_di = 1 - ref.binary_erosion_ref(1 - img, se_ref)
                np.testing.assert_array_equal(di, dual_di)
                # Center included in se -> erosion <= image <= dilation
                assert np.all(er <= img)
                assert np.all(img <= di)

    @pytest.mark.skipif(ref._scipy_ndimage is None, reason="scipy.ndimage not installed")
    @pytest.mark.parametrize(
        "structure",
        [
            ref.CROSS_5,
            ref.SQUARE_3,
            np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8),
            np.array([[0, 1, 1], [1, 0, 0], [0, 0, 1]], dtype=np.uint8),
        ],
    )
    def test_matches_scipy_ndimage_wrap(self, structure: np.ndarray):
        for seed in (0, 1, 2):
            img = ref.make_seeded_binary((8, 8), seed=seed)
            np.testing.assert_array_equal(
                ref.binary_erosion_ref(img, structure),
                ref.scipy_binary_morphology_ref(img, "erosion", structure),
            )
            np.testing.assert_array_equal(
                ref.binary_dilation_ref(img, structure),
                ref.scipy_binary_morphology_ref(img, "dilation", structure),
            )

    def test_morphology_validation_errors(self):
        with pytest.raises(ValueError, match="binary"):
            ref.binary_erosion_ref(np.array([[0, 2], [1, 0]]))
        with pytest.raises(ValueError, match="foreground"):
            ref.binary_dilation_ref(ref.BINARY_4X4, np.zeros((3, 3), dtype=np.uint8))


# ---------------------------------------------------------------------------
# 3. Histogram thresholding & segmentation references
# ---------------------------------------------------------------------------


class TestHistogramSegmentationReference:
    def test_histogram_counts_and_density(self):
        counts, edges = ref.histogram_ref(ref.GREY_4X4_4BIT, intensity_bits=4)
        assert counts.shape == (16,)
        assert edges.shape == (17,)
        np.testing.assert_array_equal(counts, np.ones(16, dtype=np.int64))

        probs, _ = ref.histogram_ref(ref.GREY_4X4_4BIT, intensity_bits=4, density=True)
        assert float(np.sum(probs)) == pytest.approx(1.0)
        np.testing.assert_allclose(probs, np.full(16, 1.0 / 16.0))

    def test_single_threshold_float_and_level_parity(self):
        mask_float = ref.threshold_ref(ref.BIMODAL_4X4, 0.5, intensity_bits=8)
        mask_level = ref.threshold_ref(ref.BIMODAL_4X4, 128, intensity_bits=8, is_level=True)
        np.testing.assert_array_equal(mask_float, ref.BIMODAL_4X4_MASK)
        np.testing.assert_array_equal(mask_level, ref.BIMODAL_4X4_MASK)

        # Boundary inclusivity check on exact multiple of 1/255
        img = np.array([[127, 128], [129, 0]], dtype=np.float64) / 255.0
        np.testing.assert_array_equal(
            ref.threshold_ref(img, 128 / 255.0, intensity_bits=8, inclusive=True),
            np.array([[0, 1], [1, 0]], dtype=np.uint8),
        )
        np.testing.assert_array_equal(
            ref.threshold_ref(img, 128 / 255.0, intensity_bits=8, inclusive=False),
            np.array([[0, 0], [1, 0]], dtype=np.uint8),
        )

    def test_otsu_separates_bimodal_patches(self):
        for img, gt in [(ref.BIMODAL_3X3, ref.BIMODAL_3X3_MASK), (ref.BIMODAL_4X4, ref.BIMODAL_4X4_MASK)]:
            t_opt = ref.otsu_threshold_ref(img, intensity_bits=8)
            mask = ref.threshold_ref(img, t_opt, intensity_bits=8, is_level=True)
            np.testing.assert_array_equal(mask, gt)

        # Constant image returns 0 without dividing by zero
        assert ref.otsu_threshold_ref(np.full((4, 4), 0.5), intensity_bits=8) == 0

    def test_multilevel_digitize_segmentation(self):
        labels = ref.histogram_segmentation_ref(ref.MULTILEVEL_4X4, [80, 180], intensity_bits=8, is_level=True)
        expected = np.array(
            [
                [0, 0, 1, 1],
                [0, 0, 1, 1],
                [1, 1, 2, 2],
                [1, 1, 2, 2],
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(labels, expected)

        # Single threshold agrees exactly with threshold_ref
        single_seg = ref.histogram_segmentation_ref(ref.BIMODAL_4X4, [128], intensity_bits=8, is_level=True)
        np.testing.assert_array_equal(single_seg, ref.BIMODAL_4X4_MASK)

        with pytest.raises(ValueError, match="strictly increasing"):
            ref.histogram_segmentation_ref(ref.MULTILEVEL_4X4, [180, 80], intensity_bits=8, is_level=True)


# ---------------------------------------------------------------------------
# 4. Q-Seg graph-cut QUBO references
# ---------------------------------------------------------------------------


class TestQSegQUBOReference:
    @pytest.mark.parametrize("connectivity", [4, 8])
    def test_upper_triangular_matches_symmetric_energy(self, connectivity: int):
        q_upper = ref.qseg_qubo_ref(ref.BIMODAL_3X3, connectivity=connectivity, upper_triangular=True)
        q_sym = ref.qseg_qubo_ref(ref.BIMODAL_3X3, connectivity=connectivity, upper_triangular=False)
        assert np.allclose(np.tril(q_upper, k=-1), 0.0)
        assert np.allclose(q_sym, q_sym.T)

        rng = np.random.default_rng(7)
        for _ in range(25):
            x = rng.integers(0, 2, size=9)
            e_u = ref.qubo_energy(q_upper, x)
            e_s = ref.qubo_energy(q_sym, x)
            assert e_u == pytest.approx(e_s, abs=1e-12)
            # Label-swap symmetry: E(x) == E(1 - x) for pure graph-cut QUBO
            assert e_u == pytest.approx(ref.qubo_energy(q_upper, 1 - x), abs=1e-12)

    @pytest.mark.parametrize(
        "patch,gt_mask",
        [
            (ref.BIMODAL_3X3, ref.BIMODAL_3X3_MASK),
            (ref.BIMODAL_4X4, ref.BIMODAL_4X4_MASK),
        ],
    )
    @pytest.mark.parametrize("connectivity", [4, 8])
    def test_bruteforce_recovers_exact_ground_truth_cut(
        self, patch: np.ndarray, gt_mask: np.ndarray, connectivity: int
    ):
        q = ref.qseg_qubo_ref(patch, connectivity=connectivity)
        best_x, min_e, all_opt = ref.solve_qubo_bruteforce(q)

        # Unique optimum up to global 0 <-> 1 flip
        assert len(all_opt) == 2
        np.testing.assert_array_equal(all_opt[0], 1 - all_opt[1])
        assert min_e < 0.0  # Strictly better than trivial constant cut (energy = 0)
        assert ref.qubo_energy(q, np.zeros(patch.size, dtype=np.uint8)) == pytest.approx(0.0)

        pred_mask = best_x.reshape(patch.shape)
        metrics = ref.segmentation_metrics(pred_mask, gt_mask)
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["iou"] == pytest.approx(1.0)
        assert metrics["mean_iou"] == pytest.approx(1.0)
        assert metrics["dice"] == pytest.approx(1.0)

    def test_max_cut_dissimilarity_energy_identity(self):
        w_dissim = ref.pixel_graph_weights(ref.BIMODAL_3X3, mode="dissimilarity")
        q_max = ref.graph_cut_qubo(w_dissim, objective="max_cut", upper_triangular=True)
        x = ref.BIMODAL_3X3_MASK.ravel().astype(np.float64)
        # Direct cut sum: -sum_{i < j} w_ij (x_i - x_j)^2
        expected = 0.0
        n = x.size
        for i in range(n):
            for j in range(i + 1, n):
                expected -= w_dissim[i, j] * (x[i] - x[j]) ** 2
        assert ref.qubo_energy(q_max, x) == pytest.approx(expected, abs=1e-12)

    def test_segmentation_metrics_label_swap_invariance(self):
        truth = ref.BIMODAL_4X4_MASK
        inverted = 1 - truth
        m_exact = ref.segmentation_metrics(truth, truth)
        m_inv = ref.segmentation_metrics(inverted, truth)
        assert m_exact["accuracy"] == pytest.approx(1.0) and m_exact["flipped"] is False
        assert m_inv["accuracy"] == pytest.approx(1.0) and m_inv["flipped"] is True
        assert m_inv["iou"] == pytest.approx(1.0)
        assert m_inv["dice"] == pytest.approx(1.0)

        # Flipping 1 of 16 pixels gives accuracy 15/16 regardless of global label sign
        noisy = inverted.copy()
        noisy[0, 0] ^= 1
        m_noisy = ref.segmentation_metrics(noisy, truth)
        assert m_noisy["accuracy"] == pytest.approx(15.0 / 16.0)
        assert m_noisy["flipped"] is True


# ---------------------------------------------------------------------------
# 5. Feature point extraction references
# ---------------------------------------------------------------------------


class TestFeaturePointsReference:
    @pytest.mark.parametrize("connectivity", [4, 8])
    @pytest.mark.parametrize("boundary", ["wrap", "edge"])
    def test_local_extrema_detects_isolated_peak_and_valley(self, connectivity: int, boundary: str):
        mask = ref.feature_points_ref(
            ref.FEATURE_PATCH_4X4,
            intensity_bits=8,
            method="extremum",
            threshold=50,
            connectivity=connectivity,
            boundary=boundary,
        )
        expected = np.zeros((4, 4), dtype=np.uint8)
        expected[1, 1] = 1
        expected[2, 2] = 1
        np.testing.assert_array_equal(mask, expected)

    def test_local_extrema_modes_and_threshold_cutoff(self):
        max_only = ref.local_extrema_ref(ref.FEATURE_PATCH_8X8, mode="max", threshold=50)
        min_only = ref.local_extrema_ref(ref.FEATURE_PATCH_8X8, mode="min", threshold=50)
        assert list(map(tuple, np.argwhere(max_only == 1))) == [(2, 2)]
        assert list(map(tuple, np.argwhere(min_only == 1))) == [(5, 6)]

        # Peak contrast is 120, valley contrast is 105 -> threshold=110 keeps only the peak
        high_t = ref.local_extrema_ref(ref.FEATURE_PATCH_8X8, mode="both", threshold=110)
        assert list(map(tuple, np.argwhere(high_t == 1))) == [(2, 2)]

    def test_discrete_gradient_and_gradient_extremum(self):
        # Step image: left half 0, right half 100/255
        step = np.zeros((4, 4), dtype=np.float64)
        step[:, 2:] = 100.0 / 255.0
        grad_edge = ref.discrete_gradient_ref(step, intensity_bits=8, norm="l1", boundary="edge")
        # Forward difference gx = I(y, x+1) - I(y, x) fires only on column x = 1
        assert np.all(grad_edge[:, 1] == 100.0)
        assert np.all(grad_edge[:, [0, 2, 3]] == 0.0)

        # Wrap boundary also fires on column x = 3 (wrapping to column 0)
        grad_wrap = ref.discrete_gradient_ref(step, intensity_bits=8, norm="l1", boundary="wrap")
        assert np.all(grad_wrap[:, 1] == 100.0)
        assert np.all(grad_wrap[:, 3] == 100.0)

        # Single bright peak at (2, 2) on 8x8 flat background -> gradient max at (2, 2)
        single_peak = np.full((8, 8), 100.0 / 255.0)
        single_peak[2, 2] = 200.0 / 255.0
        g_ext = ref.feature_points_ref(single_peak, method="gradient_extremum", threshold=100)
        assert list(map(tuple, np.argwhere(g_ext == 1))) == [(2, 2)]


# ---------------------------------------------------------------------------
# 6. Image comparison & pattern search references
# ---------------------------------------------------------------------------


class TestComparisonAndPatternSearchReference:
    def test_neqr_overlap_and_swap_test_prob(self):
        img_a = ref.GREY_4X4_8BIT.copy()
        img_b = ref.GREY_4X4_8BIT.copy()
        # Change 3 out of 16 pixels -> 13/16 = 0.8125 (matches Clara's prototype check)
        img_b[0, 0] = 1.0
        img_b[1, 2] = 0.0
        img_b[3, 3] = 0.0
        ov = ref.neqr_overlap_ref(img_a, img_b, intensity_bits=8)
        assert ov == pytest.approx(13.0 / 16.0)
        assert ref.swap_test_prob_zero_ref(ov) == pytest.approx(0.5 * (1.0 + (13.0 / 16.0) ** 2))
        assert ref.neqr_overlap_ref(img_a, img_a, intensity_bits=8) == pytest.approx(1.0)
        assert ref.swap_test_prob_zero_ref(1.0) == pytest.approx(1.0)
        assert ref.swap_test_prob_zero_ref(0.0) == pytest.approx(0.5)

    def test_neqr_overlap_matches_direct_statevector_inner_product(self):
        # Construct NEQR statevectors directly in NumPy and verify exact inner product match
        q = 4
        a = ref.make_seeded_greyscale((4, 4), intensity_bits=q, seed=10)
        b = a.copy()
        b[0, 1] = 1.0 - b[0, 1]
        b[2, 3] = 1.0 - b[2, 3]

        def _neqr_state(img: np.ndarray) -> np.ndarray:
            lv = ref.quantise_levels(img, q).ravel()
            st = np.zeros(1 << (q + 4), dtype=np.float64)
            for k, val in enumerate(lv):
                st[(int(val) << 4) | k] = 1.0 / 4.0
            return st

        direct = ref.state_overlap_ref(_neqr_state(a), _neqr_state(b))
        assert ref.neqr_overlap_ref(a, b, intensity_bits=q) == pytest.approx(direct, abs=1e-12)

    def test_pattern_search_zero_one_multi_and_overlap(self):
        assert ref.pattern_search_ref(ref.PATTERN_HOST_0_MATCH, ref.PATTERN_2X2, boundary="valid") == []
        assert ref.pattern_search_ref(ref.PATTERN_HOST_0_MATCH, ref.PATTERN_2X2, boundary="wrap") == []

        assert ref.pattern_search_ref(ref.PATTERN_HOST_1_MATCH, ref.PATTERN_2X2, boundary="valid") == [
            ref.PATTERN_HOST_1_MATCH_POS
        ]
        assert ref.pattern_search_ref(ref.PATTERN_HOST_1_MATCH, ref.PATTERN_2X2, boundary="wrap") == [
            ref.PATTERN_HOST_1_MATCH_POS
        ]

        assert ref.pattern_search_ref(ref.PATTERN_HOST_MULTI_MATCH, ref.PATTERN_2X2, boundary="valid") == [
            (2, 1),
            (4, 5),
        ]
        assert ref.pattern_search_ref(ref.PATTERN_HOST_MULTI_MATCH, ref.PATTERN_2X2, boundary="wrap") == [
            (2, 1),
            (4, 5),
            (7, 7),
        ]

        assert ref.pattern_search_ref(ref.PATTERN_HOST_OVERLAP, ref.PATTERN_2X2, boundary="valid") == [
            (0, 0),
            (1, 1),
            (2, 2),
        ]
        assert ref.pattern_search_ref(ref.PATTERN_HOST_OVERLAP, ref.PATTERN_2X2, boundary="wrap") == [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
        ]

    def test_grover_rounds_and_success_probability(self):
        # 1 match in 64 positions (8x8): 6 rounds -> P ≈ 0.99658 (matches Clara's 0.997 check)
        rounds = ref.grover_optimal_rounds(64, 1)
        assert rounds == 6
        assert ref.grover_success_probability(64, 1, rounds) == pytest.approx(0.99658568, abs=1e-6)

        # Edge cases: 0 matches and all matches
        assert ref.grover_optimal_rounds(64, 0) == 0
        assert ref.grover_success_probability(64, 0, 0) == pytest.approx(0.0)
        assert ref.grover_optimal_rounds(64, 64) == 0
        assert ref.grover_success_probability(64, 64, 0) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 7. Watermarking & steganography references (Done-When exact-recovery gate)
# ---------------------------------------------------------------------------


class TestWatermarkingAndStegoReference:
    @pytest.mark.parametrize("bit_plane", [0, 1])
    def test_lsb_watermark_done_when_exact_recovery_and_restore(self, bit_plane: int):
        suite = ref.make_watermark_suite(shape=(4, 4))
        for name, mark in suite.items():
            wm_img, orig_plane = ref.lsb_watermark_embed_ref(
                ref.WATERMARK_COVER_4X4, mark, intensity_bits=8, bit_plane=bit_plane
            )
            extracted = ref.lsb_watermark_extract_ref(wm_img, intensity_bits=8, bit_plane=bit_plane)
            assert np.array_equal(extracted, mark), f"LSB extract failed for {name}"

            restored = ref.lsb_watermark_restore_ref(
                wm_img, orig_plane, intensity_bits=8, bit_plane=bit_plane
            )
            np.testing.assert_allclose(restored, ref.WATERMARK_COVER_4X4, atol=1e-12)

            # Max pixel perturbation from flipping bit_plane is 2^bit_plane / 255
            max_delta = float(np.max(np.abs(wm_img - ref.WATERMARK_COVER_4X4)))
            assert max_delta <= (1 << bit_plane) / 255.0 + 1e-12

    @pytest.mark.parametrize("transform", ["horizontal", "vertical", "both", "rot180", "transpose"])
    def test_geometric_watermark_done_when_exact_recovery(self, transform: str):
        # 4x4 cover with 2x2 blocks -> 2x2 watermark
        suite_2x2 = ref.make_watermark_suite(shape=(2, 2))
        assert ref.find_symmetric_blocks(ref.WATERMARK_COVER_4X4, (2, 2), transform=transform) == []
        for name, mark in suite_2x2.items():
            wm = ref.geometric_watermark_embed_ref(
                ref.WATERMARK_COVER_4X4, mark, block_shape=(2, 2), transform=transform
            )
            extracted = ref.geometric_watermark_extract_ref(
                wm, ref.WATERMARK_COVER_4X4, block_shape=(2, 2), transform=transform
            )
            assert np.array_equal(extracted, mark), f"Geometric extract failed for {transform}/{name}"

        # 8x8 cover with 2x2 blocks -> 4x4 watermark
        suite_4x4 = ref.make_watermark_suite(shape=(4, 4))
        for name, mark in suite_4x4.items():
            wm = ref.geometric_watermark_embed_ref(
                ref.WATERMARK_COVER_8X8, mark, block_shape=(2, 2), transform=transform
            )
            extracted = ref.geometric_watermark_extract_ref(
                wm, ref.WATERMARK_COVER_8X8, block_shape=(2, 2), transform=transform
            )
            assert np.array_equal(extracted, mark), f"8x8 geometric extract failed for {transform}/{name}"

    def test_geometric_watermark_detects_and_rejects_symmetric_blocks(self):
        # In WATERMARK_COVER_SYMMETRIC_4X4:
        # (0, 0) is horizontally symmetric; (1, 1) is constant (symmetric under all transforms).
        sym_h = ref.find_symmetric_blocks(ref.WATERMARK_COVER_SYMMETRIC_4X4, (2, 2), transform="horizontal")
        assert sym_h == [(0, 0), (1, 1)]
        sym_v = ref.find_symmetric_blocks(ref.WATERMARK_COVER_SYMMETRIC_4X4, (2, 2), transform="vertical")
        assert sym_v == [(1, 1)]

        mark = np.ones((2, 2), dtype=np.uint8)
        with pytest.raises(ValueError, match="symmetric"):
            ref.geometric_watermark_embed_ref(
                ref.WATERMARK_COVER_SYMMETRIC_4X4, mark, block_shape=(2, 2), transform="horizontal"
            )

        # Demonstrate WHY the trap matters: forcing embed without rejection leaves symmetric
        # blocks identical to the unflipped cover, hiding the mark bit!
        forced_wm = ref.geometric_watermark_embed_ref(
            ref.WATERMARK_COVER_SYMMETRIC_4X4,
            mark,
            block_shape=(2, 2),
            transform="horizontal",
            reject_symmetric=False,
        )
        np.testing.assert_allclose(forced_wm[:2, :2], ref.WATERMARK_COVER_SYMMETRIC_4X4[:2, :2])
        np.testing.assert_allclose(forced_wm[2:, 2:], ref.WATERMARK_COVER_SYMMETRIC_4X4[2:, 2:])
        with pytest.raises(ValueError, match="ambiguous"):
            ref.geometric_watermark_extract_ref(
                forced_wm, ref.WATERMARK_COVER_SYMMETRIC_4X4, block_shape=(2, 2), transform="horizontal"
            )

    @pytest.mark.parametrize("num_lsb", [1, 2])
    def test_lsb_stego_payload_roundtrip_and_capacity(self, num_lsb: int):
        message = b"Hi" if num_lsb == 1 else b"Hanai!"
        payload = ref.bytes_to_bits(message)
        stego = ref.lsb_stego_embed_ref(
            ref.WATERMARK_COVER_8X8, payload, intensity_bits=8, num_lsb=num_lsb
        )
        extracted = ref.lsb_stego_extract_ref(
            stego, num_bits=payload.size, intensity_bits=8, num_lsb=num_lsb
        )
        np.testing.assert_array_equal(extracted, payload)
        assert ref.bits_to_bytes(extracted) == message

        # Capacity overflow must raise
        cap = ref.WATERMARK_COVER_4X4.size * num_lsb
        with pytest.raises(ValueError, match="capacity"):
            ref.lsb_stego_embed_ref(
                ref.WATERMARK_COVER_4X4, np.zeros(cap + 1, dtype=np.uint8), num_lsb=num_lsb
            )


# ---------------------------------------------------------------------------
# 8. Encryption & scrambling references
# ---------------------------------------------------------------------------


class TestEncryptionAndScramblingReference:
    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_permutation_scramble_exact_inverse(self, seed: int):
        scrambled, perm = ref.scramble_ref(ref.GREY_4X4_8BIT, seed=seed)
        assert not np.array_equal(scrambled, ref.GREY_4X4_8BIT)
        # Pixel multiset is preserved (pure permutation)
        np.testing.assert_allclose(np.sort(scrambled.ravel()), np.sort(ref.GREY_4X4_8BIT.ravel()))

        restored_by_perm = ref.unscramble_ref(scrambled, perm=perm)
        restored_by_seed = ref.unscramble_ref(scrambled, seed=seed)
        np.testing.assert_array_equal(restored_by_perm, ref.GREY_4X4_8BIT)
        np.testing.assert_array_equal(restored_by_seed, ref.GREY_4X4_8BIT)

        # Composition perm[inv[i]] == i and inv[perm[i]] == i
        inv = ref.invert_permutation(perm)
        ident = np.arange(perm.size, dtype=np.int64)
        np.testing.assert_array_equal(perm[inv], ident)
        np.testing.assert_array_equal(inv[perm], ident)

    @pytest.mark.parametrize("size,iters", [(4, 1), (4, 3), (8, 5)])
    def test_arnold_cat_map_exact_inverse_and_periodicity(self, size: int, iters: int):
        img = ref.GREY_4X4_8BIT if size == 4 else ref.GREY_8X8_8BIT
        scrambled, perm = ref.scramble_ref(img, method="arnold", iterations=iters)
        restored = ref.unscramble_ref(scrambled, method="arnold", iterations=iters)
        np.testing.assert_array_equal(restored, img)

        # Negative iterations is also the exact inverse permutation
        inv_perm = ref.arnold_cat_permutation(size, iterations=-iters)
        np.testing.assert_array_equal(inv_perm, ref.invert_permutation(perm))

        # Known Arnold cat map period for N=4 is 3 and for N=8 is 6
        period = 3 if size == 4 else 6
        periodic, _ = ref.scramble_ref(img, method="arnold", iterations=period)
        np.testing.assert_array_equal(periodic, img)

    def test_geometric_encrypt_decrypt_roundtrip(self):
        for img in (ref.GREY_4X4_8BIT, ref.GREY_8X8_8BIT):
            enc = ref.geometric_encrypt_ref(img, ref.DEFAULT_GEOM_KEY, intensity_bits=8)
            assert not np.allclose(enc, img)
            dec = ref.geometric_decrypt_ref(enc, ref.DEFAULT_GEOM_KEY, intensity_bits=8)
            np.testing.assert_allclose(dec, img, atol=1e-12)

        # Non-square image with non-square-safe ops
        rect = ref.make_seeded_greyscale((4, 6), intensity_bits=8, seed=9)
        rect_key = (("flip_h",), ("flip_v",), ("shift", 1, -2), ("xor", 0x55))
        enc_rect = ref.geometric_encrypt_ref(rect, rect_key, intensity_bits=8)
        dec_rect = ref.geometric_decrypt_ref(enc_rect, rect_key, intensity_bits=8)
        np.testing.assert_allclose(dec_rect, rect, atol=1e-12)

    def test_invalid_permutation_rejected(self):
        with pytest.raises(ValueError, match="bijection"):
            ref.invert_permutation([0, 1, 1, 3])
