"""Beta v0.3 ("image analysis and security") release gate and Wave 2B cross-checks.

Mirrors :mod:`tests.operations.test_v02_operations`:

- ``V03_OPERATIONS`` lists all 23 public v0.3 operations in :mod:`hanai.operations`.
- ``CASES`` verifies every one of those 23 operations against an independent NumPy/SciPy
  reference from ``_v03_references.py``.
- ``PLANNED`` lists remaining roadmap operations (empty for v0.3 release readiness).
- The Done-When watermark gate verifies bit-exact ``np.array_equal`` round-trip recovery
  for both LSB and geometric watermarking across all-0, all-1, and seeded random marks
  on 4x4 and 8x8 covers.
- Dedicated Wave 2B suites cross-check watermarking, steganography, scrambling, and
  geometric encryption against ``tests/operations/_v03_references.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

import hanai.operations as ops
from hanai.operations import (
    binary_dilate,
    binary_erode,
    geometric_decrypt,
    geometric_encrypt,
    geometric_watermark_embed,
    geometric_watermark_extract,
    grover_pattern_search,
    histogram_segmentation,
    image_similarity,
    lsb_stego_embed,
    lsb_stego_extract,
    lsb_watermark_embed,
    lsb_watermark_extract,
    neqr_dilation,
    neqr_erosion,
    neqr_feature_points,
    neqr_threshold,
    qseg_qubo,
    qseg_segmentation,
    scramble,
    simulated_annealing,
    swap_test,
    unscramble,
)

_OPS_DIR = str(Path(__file__).resolve().parent)
if _OPS_DIR not in sys.path:
    sys.path.insert(0, _OPS_DIR)
import _v03_references as ref


V03_OPERATIONS: tuple[str, ...] = (
    # Morphology
    "binary_erode",
    "binary_dilate",
    "neqr_erosion",
    "neqr_dilation",
    # Segmentation & Q-Seg QUBO
    "neqr_threshold",
    "histogram_segmentation",
    "qseg_qubo",
    "simulated_annealing",
    "qseg_segmentation",
    # Features, comparison & pattern search
    "neqr_feature_points",
    "swap_test",
    "image_similarity",
    "grover_pattern_search",
    # Watermarking
    "lsb_watermark_embed",
    "lsb_watermark_extract",
    "geometric_watermark_embed",
    "geometric_watermark_extract",
    # Steganography
    "lsb_stego_embed",
    "lsb_stego_extract",
    # Encryption & scrambling
    "scramble",
    "unscramble",
    "geometric_encrypt",
    "geometric_decrypt",
)

PLANNED: list[str] = []


# ---------------------------------------------------------------------------
# Helpers for CASES gate checks
# ---------------------------------------------------------------------------


def _run_binary_gate_truth_table(gate_op) -> np.ndarray:
    @qml.qnode(qml.device("default.qubit", wires=3))
    def circuit(a, b):
        qml.BasisState(np.array([a, b, 0]), wires=[0, 1, 2])
        gate_op([0, 1], 2)
        return qml.probs(wires=2)

    return np.array([int(np.argmax(circuit(a, b))) for a in (0, 1) for b in (0, 1)], dtype=np.uint8)


def _run_swap_test_p0(theta_a: float, theta_b: float) -> float:
    @qml.qnode(qml.device("default.qubit", wires=3))
    def circuit():
        qml.RY(theta_a, wires=0)
        qml.RY(theta_b, wires=1)
        swap_test([0], [1], 2)
        return qml.probs(wires=2)

    return float(circuit()[0])


def _geom_key_to_ref_ops(key: tuple[int, bool, int, int]) -> list[tuple]:
    """Translate Hanai's (turns, mirror, rows, cols) key to _v03_references key_ops."""
    turns, mirror, rows, cols = key
    key_ops: list[tuple] = []
    if turns % 4 != 0:
        key_ops.append(("rot90", turns))
    if mirror:
        key_ops.append(("flip_h",))
    if rows != 0 or cols != 0:
        key_ops.append(("shift", rows, cols))
    return key_ops


def _natural_block_orientation(cover: np.ndarray, block_shape: tuple[int, int], axis: int) -> np.ndarray:
    """Independent classical blind-orientation reader for geometric watermarking."""
    arr = np.asarray(cover, dtype=np.float64)
    bh, bw = block_shape
    h, w = arr.shape
    mh, mw = h // bh, w // bw
    ori = np.zeros((mh, mw), dtype=np.uint8)
    for by in range(mh):
        for bx in range(mw):
            blk = arr[by * bh : (by + 1) * bh, bx * bw : (bx + 1) * bw]
            rev = np.flip(blk, axis=axis)
            diff = np.flatnonzero(blk.ravel() != rev.ravel())
            if diff.size == 0:
                raise ValueError(f"Block {(by, bx)} is symmetric along axis {axis}.")
            first = int(diff[0])
            ori[by, bx] = 1 if blk.ravel()[first] > rev.ravel()[first] else 0
    return ori


_GATE_MARK_4X4 = ref.make_seeded_binary((4, 4), seed=7)
_GATE_MARK_2X2 = ref.make_seeded_binary((2, 2), seed=7)
_GATE_PAYLOAD = ref.bytes_to_bits(b"Hi")
_GATE_PERM = ref.make_permutation(16, seed=19)
_GATE_KEY = (1, True, 1, -2)
_GATE_LSB_MARKED, _ = ref.lsb_watermark_embed_ref(ref.WATERMARK_COVER_4X4, _GATE_MARK_4X4, intensity_bits=8)
_GATE_GEOM_MARKED = ref.geometric_watermark_embed_ref(
    ref.WATERMARK_COVER_4X4, _GATE_MARK_2X2, block_shape=(2, 2), transform="horizontal"
)
_GATE_STEGO = ref.lsb_stego_embed_ref(ref.WATERMARK_COVER_4X4, _GATE_PAYLOAD, intensity_bits=8, num_lsb=1)
_GATE_SCRAMBLED, _ = ref.scramble_ref(ref.GREY_4X4_8BIT, perm=_GATE_PERM)
_GATE_ENCRYPTED = ref.geometric_encrypt_ref(ref.GREY_4X4_8BIT, _geom_key_to_ref_ops(_GATE_KEY))


# (symbol_name, actual_callable, expected_callable) covering all 23 v0.3 operations.
CASES = [
    ("binary_erode", lambda: _run_binary_gate_truth_table(binary_erode), lambda: np.array([0, 0, 0, 1], dtype=np.uint8)),
    ("binary_dilate", lambda: _run_binary_gate_truth_table(binary_dilate), lambda: np.array([0, 1, 1, 1], dtype=np.uint8)),
    ("neqr_erosion", lambda: neqr_erosion(ref.BINARY_4X4).astype(np.uint8), lambda: ref.binary_erosion_ref(ref.BINARY_4X4)),
    ("neqr_dilation", lambda: neqr_dilation(ref.BINARY_4X4).astype(np.uint8), lambda: ref.binary_dilation_ref(ref.BINARY_4X4)),
    ("neqr_threshold", lambda: neqr_threshold(ref.BIMODAL_4X4, 0.5, 8).astype(np.uint8), lambda: ref.threshold_ref(ref.BIMODAL_4X4, 0.5, intensity_bits=8)),
    ("histogram_segmentation", lambda: histogram_segmentation(ref.MULTILEVEL_4X4, [80 / 255, 180 / 255], 8), lambda: ref.histogram_segmentation_ref(ref.MULTILEVEL_4X4, [80, 180], intensity_bits=8, is_level=True)),
    ("qseg_qubo", lambda: np.array([ref.qubo_energy(qseg_qubo(ref.BIMODAL_3X3, 0.2), ref.BIMODAL_3X3_MASK) < 0.0, np.allclose(qseg_qubo(ref.BIMODAL_3X3, 0.2), qseg_qubo(ref.BIMODAL_3X3, 0.2).T)]), lambda: np.array([True, True])),
    ("simulated_annealing", lambda: np.array([ref.qubo_energy(qseg_qubo(ref.BIMODAL_3X3, 0.2), simulated_annealing(qseg_qubo(ref.BIMODAL_3X3, 0.2), seed=0))]), lambda: np.array([ref.solve_qubo_bruteforce(qseg_qubo(ref.BIMODAL_3X3, 0.2))[1]])),
    ("qseg_segmentation", lambda: np.array([ref.segmentation_metrics(qseg_segmentation(ref.BIMODAL_3X3, 0.2, seed=0), ref.BIMODAL_3X3_MASK)["accuracy"]]), lambda: np.array([1.0])),
    ("neqr_feature_points", lambda: neqr_feature_points(ref.FEATURE_PATCH_4X4, threshold=0.2, intensity_bits=3, connectivity=4, wrap=True).astype(np.uint8), lambda: ref.local_extrema_ref(ref.FEATURE_PATCH_4X4, intensity_bits=3, connectivity=4, threshold=max(1, int(np.searchsorted(np.arange(8) / 7.0, 0.2))), boundary="wrap")),
    ("swap_test", lambda: np.array([_run_swap_test_p0(0.4, 1.3)]), lambda: np.array([ref.swap_test_prob_zero_ref(np.cos((0.4 - 1.3) / 2.0))])),
    ("image_similarity", lambda: np.array([image_similarity(ref.GREY_4X4_8BIT, _GATE_LSB_MARKED, intensity_bits=8)]), lambda: np.array([ref.neqr_overlap_ref(ref.GREY_4X4_8BIT, _GATE_LSB_MARKED, intensity_bits=8)])),
    ("grover_pattern_search", lambda: np.array(grover_pattern_search(ref.PATTERN_HOST_OVERLAP, ref.PATTERN_2X2, wrap=False)), lambda: np.array(ref.pattern_search_ref(ref.PATTERN_HOST_OVERLAP, ref.PATTERN_2X2, boundary="valid"))),
    ("lsb_watermark_embed", lambda: lsb_watermark_embed(ref.WATERMARK_COVER_4X4, _GATE_MARK_4X4, intensity_bits=8), lambda: _GATE_LSB_MARKED),
    ("lsb_watermark_extract", lambda: lsb_watermark_extract(_GATE_LSB_MARKED, intensity_bits=8).astype(np.uint8), lambda: _GATE_MARK_4X4),
    ("geometric_watermark_embed", lambda: geometric_watermark_embed(ref.WATERMARK_COVER_4X4, _GATE_MARK_2X2, block_shape=(2, 2), axis=1), lambda: _GATE_GEOM_MARKED),
    ("geometric_watermark_extract", lambda: geometric_watermark_extract(_GATE_GEOM_MARKED, block_shape=(2, 2), axis=1).astype(np.uint8), lambda: _GATE_MARK_2X2),
    ("lsb_stego_embed", lambda: lsb_stego_embed(ref.WATERMARK_COVER_4X4, _GATE_PAYLOAD, intensity_bits=8), lambda: _GATE_STEGO),
    ("lsb_stego_extract", lambda: lsb_stego_extract(_GATE_STEGO, len(_GATE_PAYLOAD), intensity_bits=8).astype(np.uint8), lambda: _GATE_PAYLOAD),
    ("scramble", lambda: scramble(ref.GREY_4X4_8BIT, _GATE_PERM), lambda: _GATE_SCRAMBLED),
    ("unscramble", lambda: unscramble(_GATE_SCRAMBLED, _GATE_PERM), lambda: ref.GREY_4X4_8BIT),
    ("geometric_encrypt", lambda: geometric_encrypt(ref.GREY_4X4_8BIT, _GATE_KEY), lambda: _GATE_ENCRYPTED),
    ("geometric_decrypt", lambda: geometric_decrypt(_GATE_ENCRYPTED, _GATE_KEY), lambda: ref.GREY_4X4_8BIT),
]


# ---------------------------------------------------------------------------
# 1. Release Gate: CASES & PLANNED == []
# ---------------------------------------------------------------------------


class TestV03ReleaseGate:
    @pytest.mark.parametrize("name,actual_fn,expected_fn", CASES, ids=[c[0] for c in CASES])
    def test_v03_operation_matches_numpy(self, name: str, actual_fn, expected_fn):
        actual = np.asarray(actual_fn())
        expected = np.asarray(expected_fn())
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    @pytest.mark.parametrize("name", PLANNED)
    def test_planned_operation_not_exported_yet(self, name: str):
        if not hasattr(ops, name):
            pytest.skip(f"{name} is planned for v0.3 and not built yet")
        pytest.fail(f"{name} is now exported: move it into CASES with a NumPy reference")

    def test_every_v03_operation_is_built_and_in_cases(self):
        """The v0.3 gate: every roadmap operation is exported and tested, PLANNED == []."""
        assert PLANNED == []
        assert len(V03_OPERATIONS) == 23
        case_names = {c[0] for c in CASES}
        assert case_names == set(V03_OPERATIONS)
        for name in V03_OPERATIONS:
            assert hasattr(ops, name), f"Missing export hanai.operations.{name}"
            assert name in ops.__all__, f"Missing {name} from hanai.operations.__all__"


# ---------------------------------------------------------------------------
# 2. Done-When Exact Watermark Recovery Gate
# ---------------------------------------------------------------------------


class TestDoneWhenWatermarkGate:
    @pytest.mark.parametrize(
        "cover_name,cover",
        [("4x4", ref.WATERMARK_COVER_4X4), ("8x8", ref.WATERMARK_COVER_8X8)],
    )
    def test_lsb_watermark_done_when_exact_recovery_and_restore(self, cover_name: str, cover: np.ndarray):
        suite = ref.make_watermark_suite(shape=cover.shape, seeds=(0, 1, 2, 7, 42))
        for mark_name, mark in suite.items():
            marked, displaced = lsb_watermark_embed(cover, mark, intensity_bits=8, return_lsb=True)
            extracted = lsb_watermark_extract(marked, intensity_bits=8)
            assert extracted.dtype == np.bool_
            assert np.array_equal(extracted, mark.astype(bool)), (
                f"LSB exact recovery failed on {cover_name}/{mark_name}"
            )
            # Re-embedding displaced LSBs restores the exact quantised cover
            restored = lsb_watermark_embed(marked, displaced, intensity_bits=8)
            np.testing.assert_allclose(restored, cover, atol=1e-12)

    @pytest.mark.parametrize(
        "cover_name,cover,block_shape",
        [
            ("4x4_2x2", ref.WATERMARK_COVER_4X4, (2, 2)),
            ("8x8_2x2", ref.WATERMARK_COVER_8X8, (2, 2)),
        ],
    )
    @pytest.mark.parametrize("axis", [1, 0])
    def test_geometric_watermark_done_when_exact_recovery(
        self, cover_name: str, cover: np.ndarray, block_shape: tuple[int, int], axis: int
    ):
        mark_shape = (cover.shape[0] // block_shape[0], cover.shape[1] // block_shape[1])
        suite = ref.make_watermark_suite(shape=mark_shape, seeds=(0, 1, 2, 7, 42))
        for mark_name, mark in suite.items():
            marked = geometric_watermark_embed(cover, mark, block_shape=block_shape, axis=axis)
            extracted = geometric_watermark_extract(marked, block_shape=block_shape, axis=axis)
            assert extracted.dtype == np.bool_
            assert np.array_equal(extracted, mark.astype(bool)), (
                f"Geometric exact recovery failed on {cover_name}/axis={axis}/{mark_name}"
            )

    @pytest.mark.parametrize("axis", [1, 0])
    def test_geometric_watermark_rejects_symmetric_cover_even_for_zero_mark(self, axis: int):
        # WATERMARK_COVER_SYMMETRIC_4X4 has a horizontally symmetric (0,0) block and
        # an all-constant (1,1) block (symmetric under both axes).
        zero_mark = np.zeros((2, 2), dtype=np.uint8)
        one_mark = np.ones((2, 2), dtype=np.uint8)
        for mark in (zero_mark, one_mark):
            with pytest.raises(ValueError, match="symmetric"):
                geometric_watermark_embed(ref.WATERMARK_COVER_SYMMETRIC_4X4, mark, (2, 2), axis=axis)
        with pytest.raises(ValueError, match="symmetric"):
            geometric_watermark_extract(ref.WATERMARK_COVER_SYMMETRIC_4X4, (2, 2), axis=axis)


# ---------------------------------------------------------------------------
# 3. Independent Wave 2B Security Cross-Verification against _v03_references.py
# ---------------------------------------------------------------------------


class TestWave2BWatermarkingCrossCheck:
    @pytest.mark.parametrize("q", [2, 4, 8])
    def test_lsb_watermark_matches_reference(self, q: int):
        cover = ref.make_seeded_greyscale((4, 4), intensity_bits=q, seed=100 + q)
        for mark_name, mark in ref.make_watermark_suite((4, 4), seeds=(3, 9)).items():
            got_marked, got_orig = lsb_watermark_embed(cover, mark, intensity_bits=q, return_lsb=True)
            ref_marked, ref_orig = ref.lsb_watermark_embed_ref(cover, mark, intensity_bits=q, bit_plane=0)

            np.testing.assert_allclose(got_marked, ref_marked, atol=1e-12)
            np.testing.assert_array_equal(got_orig, ref_orig.astype(bool))

            got_ext = lsb_watermark_extract(got_marked, intensity_bits=q)
            ref_ext = ref.lsb_watermark_extract_ref(ref_marked, intensity_bits=q, bit_plane=0)
            np.testing.assert_array_equal(got_ext, ref_ext.astype(bool))
            assert np.array_equal(got_ext, mark.astype(bool)), f"Mismatch for q={q}/{mark_name}"

            got_restored = lsb_watermark_embed(got_marked, got_orig, intensity_bits=q)
            ref_restored = ref.lsb_watermark_restore_ref(ref_marked, ref_orig, intensity_bits=q, bit_plane=0)
            np.testing.assert_allclose(got_restored, ref_restored, atol=1e-12)
            np.testing.assert_allclose(got_restored, cover, atol=1e-12)

    @pytest.mark.parametrize("axis,transform", [(1, "horizontal"), (0, "vertical")])
    @pytest.mark.parametrize("block_shape", [(2, 2), (2, 4)])
    def test_geometric_watermark_matches_reference(
        self, axis: int, transform: str, block_shape: tuple[int, int]
    ):
        # Monotone cover (all blocks start with natural orientation 0) -> direct parity
        # with non-blind ref.geometric_watermark_embed_ref.
        cover = ref.WATERMARK_COVER_4X4
        mark_shape = (cover.shape[0] // block_shape[0], cover.shape[1] // block_shape[1])
        assert ref.find_symmetric_blocks(cover, block_shape, transform=transform) == []
        for mark in ref.make_watermark_suite(mark_shape, seeds=(5, 11)).values():
            got_wm = geometric_watermark_embed(cover, mark, block_shape=block_shape, axis=axis)
            ref_wm = ref.geometric_watermark_embed_ref(
                cover, mark, block_shape=block_shape, transform=transform
            )
            np.testing.assert_allclose(got_wm, ref_wm, atol=1e-12)

            got_ext = geometric_watermark_extract(got_wm, block_shape=block_shape, axis=axis)
            ref_ext = ref.geometric_watermark_extract_ref(
                ref_wm, cover, block_shape=block_shape, transform=transform
            )
            np.testing.assert_array_equal(got_ext, ref_ext.astype(bool))
            assert np.array_equal(got_ext, mark.astype(bool))

    @pytest.mark.parametrize("axis,transform", [(1, "horizontal"), (0, "vertical")])
    def test_geometric_watermark_mixed_orientation_cover_and_tie_first_row(
        self, axis: int, transform: str
    ):
        # Cover with mixed initial block orientations AND a block whose first row is
        # horizontally symmetric (10 == 10) while row 1 breaks symmetry (40 != 90).
        cover = np.array(
            [
                [10, 10, 180, 30],
                [40, 90, 60, 120],
                [210, 50, 70, 220],
                [15, 170, 240, 80],
            ],
            dtype=np.float64,
        ) / 255.0
        assert ref.find_symmetric_blocks(cover, (2, 2), transform=transform) == []
        nat_ori = _natural_block_orientation(cover, (2, 2), axis=axis)
        assert set(np.unique(nat_ori)) == {0, 1}

        for mark in ref.make_watermark_suite((2, 2), seeds=(4, 17)).values():
            flip_mask = (mark ^ nat_ori).astype(np.uint8)
            got_wm = geometric_watermark_embed(cover, mark, block_shape=(2, 2), axis=axis)
            ref_wm = ref.geometric_watermark_embed_ref(
                cover, flip_mask, block_shape=(2, 2), transform=transform
            )
            np.testing.assert_allclose(got_wm, ref_wm, atol=1e-12)
            got_ext = geometric_watermark_extract(got_wm, block_shape=(2, 2), axis=axis)
            assert np.array_equal(got_ext, mark.astype(bool))


class TestWave2BSteganographyCrossCheck:
    @pytest.mark.parametrize("q", [1, 4, 8])
    def test_lsb_stego_zero_offset_matches_reference(self, q: int):
        cover = ref.make_seeded_greyscale((4, 4), intensity_bits=q, seed=200 + q)
        for payload in (
            np.array([], dtype=np.uint8),
            np.array([1, 0, 1, 1, 0], dtype=np.uint8),
            ref.make_seeded_binary((1, 16), seed=q).ravel(),  # full capacity
        ):
            got_stego = lsb_stego_embed(cover, payload, intensity_bits=q, offset=0)
            ref_stego = ref.lsb_stego_embed_ref(cover, payload, intensity_bits=q, num_lsb=1)
            np.testing.assert_allclose(got_stego, ref_stego, atol=1e-12)

            got_bits = lsb_stego_extract(got_stego, len(payload), intensity_bits=q, offset=0)
            ref_bits = ref.lsb_stego_extract_ref(ref_stego, num_bits=len(payload), intensity_bits=q, num_lsb=1)
            assert got_bits.dtype == np.bool_
            np.testing.assert_array_equal(got_bits, ref_bits.astype(bool))
            np.testing.assert_array_equal(got_bits, payload.astype(bool))

    def test_lsb_stego_nonzero_offset_bytes_roundtrip_and_overflow(self):
        cover = ref.WATERMARK_COVER_8X8
        message = b"Hanai"  # 40 bits inside 64-pixel cover
        payload = ref.bytes_to_bits(message)
        offset = 12

        got_stego = lsb_stego_embed(cover, payload, intensity_bits=8, offset=offset)

        # Build equivalent reference payload by prefixing the cover's untouched leading LSBs
        cover_lsbs = ref.lsb_stego_extract_ref(cover, num_bits=offset, intensity_bits=8, num_lsb=1)
        combined = np.concatenate([cover_lsbs, payload])
        ref_stego = ref.lsb_stego_embed_ref(cover, combined, intensity_bits=8, num_lsb=1)
        np.testing.assert_allclose(got_stego, ref_stego, atol=1e-12)

        # Pixels outside [offset, offset + len(payload)) are completely unchanged
        np.testing.assert_allclose(got_stego.ravel()[:offset], cover.ravel()[:offset], atol=1e-12)
        np.testing.assert_allclose(
            got_stego.ravel()[offset + len(payload) :],
            cover.ravel()[offset + len(payload) :],
            atol=1e-12,
        )

        extracted = lsb_stego_extract(got_stego, len(payload), intensity_bits=8, offset=offset)
        np.testing.assert_array_equal(extracted, payload.astype(bool))
        assert ref.bits_to_bytes(extracted.astype(np.uint8)) == message

        # Capacity overflow must raise ValueError on both embed and extract
        with pytest.raises(ValueError, match="capacity"):
            lsb_stego_embed(ref.WATERMARK_COVER_4X4, np.zeros(17, dtype=np.uint8), intensity_bits=8)
        with pytest.raises(ValueError, match="capacity"):
            lsb_stego_embed(ref.WATERMARK_COVER_4X4, np.zeros(5, dtype=np.uint8), intensity_bits=8, offset=12)
        with pytest.raises(ValueError, match="capacity"):
            lsb_stego_extract(ref.WATERMARK_COVER_4X4, 5, intensity_bits=8, offset=12)


class TestWave2BEncryptionCrossCheck:
    @pytest.mark.parametrize(
        "label,image,perm",
        [
            ("4x4_seed0", ref.GREY_4X4_8BIT, ref.make_permutation(16, seed=0)),
            ("4x4_arnold1", ref.GREY_4X4_8BIT, ref.arnold_cat_permutation(4, iterations=1)),
            ("4x4_arnold2", ref.GREY_4X4_8BIT, ref.arnold_cat_permutation(4, iterations=2)),
            ("4x4_identity", ref.GREY_4X4_8BIT, np.arange(16, dtype=np.int64)),
            ("8x8_arnold2", ref.GREY_8X8_8BIT, ref.arnold_cat_permutation(8, iterations=2)),
            ("3x5_nonpow2", ref.make_seeded_greyscale((3, 5), intensity_bits=8, seed=61), ref.make_permutation(15, seed=62)),
            ("float32_dtype", ref.GREY_4X4_4BIT.astype(np.float32), ref.make_permutation(16, seed=63)),
        ],
    )
    def test_scramble_and_unscramble_match_reference(self, label: str, image: np.ndarray, perm: np.ndarray):
        got_scr = scramble(image, perm)
        ref_scr, _ = ref.scramble_ref(image, perm=perm)
        assert got_scr.dtype == image.dtype
        np.testing.assert_array_equal(got_scr, ref_scr)

        got_restored = unscramble(got_scr, perm)
        ref_restored = ref.unscramble_ref(ref_scr, perm=perm)
        assert got_restored.dtype == image.dtype
        np.testing.assert_array_equal(got_restored, ref_restored)
        np.testing.assert_array_equal(got_restored, image)

    def test_scramble_rejects_invalid_permutation(self):
        with pytest.raises(ValueError, match="permutation"):
            scramble(ref.GREY_4X4_8BIT, [0] * 16)
        with pytest.raises(ValueError, match="permutation"):
            unscramble(ref.GREY_4X4_8BIT, np.arange(15))

    @pytest.mark.parametrize(
        "key",
        [
            (0, True, 1, -1),    # default key
            (0, False, 0, 0),    # identity
            (1, False, 0, 0),    # 90 deg CCW
            (2, False, 0, 0),    # 180 deg
            (3, False, 0, 0),    # 270 deg CCW
            (-1, True, -2, 3),   # negative turn + mirror + wrap shifts
            (2, True, 3, -5),    # combined key
        ],
    )
    def test_geometric_encrypt_and_decrypt_match_reference_square(self, key: tuple[int, bool, int, int]):
        ref_ops = _geom_key_to_ref_ops(key)
        for img in (ref.GREY_4X4_8BIT, ref.GREY_8X8_8BIT):
            got_enc = geometric_encrypt(img, key)
            ref_enc = ref.geometric_encrypt_ref(img, ref_ops)
            assert got_enc.dtype == img.dtype
            np.testing.assert_array_equal(got_enc, ref_enc)

            got_dec = geometric_decrypt(got_enc, key)
            ref_dec = ref.geometric_decrypt_ref(ref_enc, ref_ops)
            assert got_dec.dtype == img.dtype
            np.testing.assert_array_equal(got_dec, ref_dec)
            np.testing.assert_array_equal(got_dec, img)

    def test_geometric_encrypt_rectangular_and_odd_turn_guard(self):
        rect = ref.make_seeded_greyscale((2, 4), intensity_bits=8, seed=88)
        for key in ((0, True, 1, -3), (2, False, -1, 2), (2, True, 1, 1)):
            ref_ops = _geom_key_to_ref_ops(key)
            got_enc = geometric_encrypt(rect, key)
            ref_enc = ref.geometric_encrypt_ref(rect, ref_ops)
            np.testing.assert_array_equal(got_enc, ref_enc)
            np.testing.assert_array_equal(geometric_decrypt(got_enc, key), rect)

        with pytest.raises(ValueError, match="square"):
            geometric_encrypt(rect, (1, False, 0, 0))
        with pytest.raises(ValueError, match="powers of two"):
            geometric_encrypt(ref.BIMODAL_3X3, (0, True, 1, 0))
