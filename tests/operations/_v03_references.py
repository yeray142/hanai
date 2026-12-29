"""Independent classical NumPy/SciPy reference implementations and fixtures for Hanai v0.3.

This module provides pure classical ground-truth oracles (zero imports from ``hanai``)
and deterministic test fixtures for cross-verifying all Hanai v0.3 deliverables:

1. **BRQI bitplane encoding**: exact ``(bitplane, y, x) <-> q-bit greyscale`` pack/unpack
   and exact statevector construction/decoding.
2. **Binary morphology**: periodic (wrap-around) erosion and dilation with configurable
   structuring elements (default 5-pixel cross), with optional ``scipy.ndimage`` cross-check.
3. **Histogram thresholding & segmentation**: ``np.histogram``, single-threshold binary
   masks, Otsu threshold selection, and multi-level ``np.digitize`` segmentation.
4. **Q-Seg graph-cut QUBO**: 4-connected/8-connected pixel similarity graph QUBO builder,
   exact energy ``x^T Q x``, vectorized brute-force minimizer for 3x3 and 4x4 patches, and
   label-swap-invariant segmentation metrics (accuracy, IoU, mean IoU, Dice).
5. **Feature point extraction**: discrete neighborhood gradient and local-extremum rules.
6. **Image comparison & pattern search**: exact NEQR pixel-equality overlap, swap-test
   ancilla ``P(0)`` formula, sliding-window exact binary pattern matcher (``valid`` and
   ``wrap`` boundaries; 0, 1, and multiple matches), and Grover round/probability formulas.
7. **Watermarking & steganography**: LSB watermark embed/extract/restore, geometric
   block-flip watermark embed/extract with explicit symmetric-block detection, and LSB
   steganography bit-payload embed/extract.
8. **Encryption & scrambling**: deterministic index permutations, Arnold cat map, and
   keyed geometric transform sequences with exact inverses.
9. **Deterministic test fixtures**: small 4x4/8x8 binary and greyscale images, bimodal
   3x3/4x4 segmentation patches, asymmetric vs. symmetric watermark covers, and
   all-0 / all-1 / seeded random watermark suites for the Done-When exact-recovery gate.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:  # pragma: no cover - scipy is optional outside benchmarks extra
    _scipy_ndimage = None


# ---------------------------------------------------------------------------
# Shared validation & quantisation helpers
# ---------------------------------------------------------------------------


def _as_2d_float(image: np.ndarray, *, check_unit_range: bool = True) -> np.ndarray:
    """Validate and return a 2D finite float64 image array."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 2D image, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Image contains non-finite values (NaN or Inf).")
    if check_unit_range and (np.any(arr < 0.0) or np.any(arr > 1.0)):
        raise ValueError("Image pixel values must lie in [0, 1].")
    return arr


def _as_2d_binary(image: np.ndarray, *, name: str = "image") -> np.ndarray:
    """Validate and return a 2D binary uint8 array containing only 0 and 1."""
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 2D {name}, got shape {arr.shape}.")
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    arr_f = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)) or not np.all((arr_f == 0.0) | (arr_f == 1.0)):
        raise ValueError(f"{name} must contain only binary values (0 or 1).")
    return arr_f.astype(np.uint8)


def _validate_intensity_bits(intensity_bits: int) -> int:
    if isinstance(intensity_bits, bool) or not isinstance(intensity_bits, int) or intensity_bits < 1:
        raise ValueError(f"intensity_bits must be a positive integer, got {intensity_bits!r}.")
    return intensity_bits


def quantise_levels(image: np.ndarray, intensity_bits: int = 8) -> np.ndarray:
    """Quantise a ``[0, 1]`` 2D image to integer grey levels in ``[0, 2^q - 1]``.

    Matches Hanai's NEQR/BRQI rounding rule ``round(x * (2^q - 1))``.

    Args:
        image: 2D array with pixel intensities in ``[0, 1]``.
        intensity_bits: Number of intensity bits ``q >= 1``.

    Returns:
        2D ``int64`` array with values in ``0 .. 2^q - 1``.
    """
    q = _validate_intensity_bits(intensity_bits)
    arr = _as_2d_float(image, check_unit_range=True)
    max_level = (1 << q) - 1
    return np.rint(arr * max_level).astype(np.int64)


def dequantise_levels(levels: np.ndarray, intensity_bits: int = 8) -> np.ndarray:
    """Convert integer grey levels in ``[0, 2^q - 1]`` back to ``[0, 1]`` float64."""
    q = _validate_intensity_bits(intensity_bits)
    arr = np.asarray(levels, dtype=np.int64)
    max_level = (1 << q) - 1
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 2D levels array, got shape {arr.shape}.")
    if np.any(arr < 0) or np.any(arr > max_level):
        raise ValueError(f"Levels must lie in [0, {max_level}].")
    return arr.astype(np.float64) / float(max_level)


# ---------------------------------------------------------------------------
# 1. BRQI bitplane references (Li et al., IEEE Access 6, 2018)
# ---------------------------------------------------------------------------


def brqi_unpack_bitplanes(
    image: np.ndarray,
    intensity_bits: int = 8,
    *,
    is_levels: bool = False,
    msb_first: bool = True,
) -> np.ndarray:
    """Unpack a ``q``-bit greyscale image into ``(q, H, W)`` binary bitplanes.

    Args:
        image: 2D float image in ``[0, 1]`` (when ``is_levels=False``) or 2D integer
            levels in ``[0, 2^q - 1]`` (when ``is_levels=True``).
        intensity_bits: Bit depth ``q >= 1``.
        is_levels: Whether ``image`` already holds integer grey levels.
        msb_first: If ``True`` (default, matching Hanai's BRQI convention), plane ``0``
            is the most-significant bit ``(q - 1)`` and plane ``q - 1`` is the LSB.

    Returns:
        ``uint8`` array of shape ``(q, H, W)`` with entries in ``{0, 1}``.
    """
    q = _validate_intensity_bits(intensity_bits)
    if is_levels:
        levels = np.asarray(image, dtype=np.int64)
        max_level = (1 << q) - 1
        if levels.ndim != 2 or levels.size == 0:
            raise ValueError(f"Expected a non-empty 2D levels array, got shape {levels.shape}.")
        if np.any(levels < 0) or np.any(levels > max_level):
            raise ValueError(f"Levels must lie in [0, {max_level}].")
    else:
        levels = quantise_levels(image, q)

    shifts = range(q - 1, -1, -1) if msb_first else range(q)
    planes = np.stack([((levels >> s) & 1).astype(np.uint8) for s in shifts], axis=0)
    return planes


def brqi_pack_bitplanes(
    bitplanes: np.ndarray,
    *,
    msb_first: bool = True,
    return_levels: bool = False,
) -> np.ndarray:
    """Pack ``(q, H, W)`` binary bitplanes back into a ``q``-bit greyscale image.

    Args:
        bitplanes: 3D binary array of shape ``(q, H, W)`` with values in ``{0, 1}``.
        msb_first: Whether axis-0 index ``0`` is the MSB plane (default ``True``).
        return_levels: If ``True``, return integer levels in ``[0, 2^q - 1]``; otherwise
            return normalised ``float64`` pixels in ``[0, 1]``.

    Returns:
        2D ``int64`` or ``float64`` image of shape ``(H, W)``.
    """
    arr = np.asarray(bitplanes)
    if arr.ndim != 3 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 3D bitplanes array (q, H, W), got shape {arr.shape}.")
    if arr.dtype == np.bool_:
        bits = arr.astype(np.int64)
    else:
        arr_f = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(arr_f)) or not np.all((arr_f == 0.0) | (arr_f == 1.0)):
            raise ValueError("bitplanes must contain only binary values (0 or 1).")
        bits = arr_f.astype(np.int64)

    q = bits.shape[0]
    shifts = np.arange(q - 1, -1, -1, dtype=np.int64) if msb_first else np.arange(q, dtype=np.int64)
    weights = (1 << shifts)[:, None, None]
    levels = np.sum(bits * weights, axis=0, dtype=np.int64)
    if return_levels:
        return levels
    return dequantise_levels(levels, intensity_bits=q)


def brqi_num_wires(image_shape: Tuple[int, int], intensity_bits: int = 8) -> int:
    """Return total BRQI qubit count: ``1 + ceil(log2(q)) + ceil(log2(H * W))``.

    For a ``2^n x 2^n`` 8-bit image this is ``1 + 3 + 2n = 2n + 4`` qubits.
    """
    q = _validate_intensity_bits(intensity_bits)
    if len(image_shape) != 2 or image_shape[0] <= 0 or image_shape[1] <= 0:
        raise ValueError(f"Expected positive 2D shape (H, W), got {image_shape!r}.")
    n_plane = (q - 1).bit_length()
    n_pos = (image_shape[0] * image_shape[1] - 1).bit_length()
    return 1 + n_plane + n_pos


def brqi_target_state(
    image: np.ndarray,
    intensity_bits: int = 8,
    *,
    msb_first: bool = True,
) -> np.ndarray:
    """Construct the exact BRQI statevector with wire order ``(value, plane, position)``.

    The prepared state is:

    .. math::

        |I_{\\text{BRQI}}\\rangle = \\frac{1}{\\sqrt{2^{b + n}}}
            \\sum_{p=0}^{2^b - 1} \\sum_{k=0}^{2^n - 1}
            |c_{p,k}\\rangle |p\\rangle |k\\rangle

    where ``b = ceil(log2(q))`` and ``n = ceil(log2(H * W))``, with ``c_{p,k} = 0`` for
    padded plane indices ``p >= q`` or padded positions ``k >= H * W``.
    """
    q = _validate_intensity_bits(intensity_bits)
    planes = brqi_unpack_bitplanes(image, q, msb_first=msb_first)
    _, h, w = planes.shape
    num_pixels = h * w
    n_plane = (q - 1).bit_length()
    n_pos = (num_pixels - 1).bit_length()
    num_planes_padded = 1 << n_plane
    num_pos_padded = 1 << n_pos
    total_wires = 1 + n_plane + n_pos

    state = np.zeros(1 << total_wires, dtype=np.float64)
    amp = 1.0 / math.sqrt(num_planes_padded * num_pos_padded)
    flat_planes = planes.reshape(q, num_pixels)

    for p in range(num_planes_padded):
        for k in range(num_pos_padded):
            val = int(flat_planes[p, k]) if (p < q and k < num_pixels) else 0
            basis_idx = (val << (n_plane + n_pos)) | (p << n_pos) | k
            state[basis_idx] = amp
    return state


def brqi_decode_state(
    state: np.ndarray,
    image_shape: Tuple[int, int],
    intensity_bits: int = 8,
    *,
    msb_first: bool = True,
) -> np.ndarray:
    """Decode a BRQI statevector (wire order ``value, plane, position``) to a 2D image."""
    q = _validate_intensity_bits(intensity_bits)
    h, w = image_shape
    if h <= 0 or w <= 0:
        raise ValueError(f"Expected positive 2D shape (H, W), got {image_shape!r}.")
    n_plane = (q - 1).bit_length()
    n_pos = (h * w - 1).bit_length()
    expected_len = 1 << (1 + n_plane + n_pos)

    vec = np.asarray(state)
    if vec.ndim != 1 or vec.shape[0] != expected_len:
        raise ValueError(f"Expected 1D statevector of length {expected_len}, got shape {vec.shape}.")

    probs = np.abs(vec) ** 2
    reshaped = probs.reshape(2, 1 << n_plane, 1 << n_pos)
    # Pick value bit (0 or 1) with larger probability for each (plane, position).
    bit_grid = (reshaped[1, :q, : h * w] > reshaped[0, :q, : h * w]).astype(np.uint8)
    bitplanes = bit_grid.reshape(q, h, w)
    return brqi_pack_bitplanes(bitplanes, msb_first=msb_first, return_levels=False)


# ---------------------------------------------------------------------------
# 2. Binary morphology references (Yuan et al., QIP 14, 2015)
# ---------------------------------------------------------------------------

CROSS_5 = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=np.uint8,
)

SQUARE_3 = np.ones((3, 3), dtype=np.uint8)


def _structure_offsets(
    structure: Optional[np.ndarray],
    origin: Optional[Tuple[int, int]] = None,
) -> list[Tuple[int, int]]:
    """Convert a 2D binary structuring element into relative ``(dr, dc)`` offsets."""
    se = CROSS_5 if structure is None else _as_2d_binary(structure, name="structure")
    if not np.any(se):
        raise ValueError("Structuring element must contain at least one foreground (1) entry.")
    if origin is None:
        oy, ox = se.shape[0] // 2, se.shape[1] // 2
    else:
        oy, ox = int(origin[0]), int(origin[1])
        if not (0 <= oy < se.shape[0] and 0 <= ox < se.shape[1]):
            raise ValueError(f"origin {origin} is outside structure shape {se.shape}.")
    return [(int(r) - oy, int(c) - ox) for r, c in np.argwhere(se == 1)]


def binary_erosion_ref(
    image: np.ndarray,
    structure: Optional[np.ndarray] = None,
    *,
    origin: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Periodic (wrap-around) binary erosion: ``min_{(dr, dc) in B} A[(y+dr)%H, (x+dc)%W]``.

    Matches ``scipy.ndimage.grey_erosion(A, footprint=B, mode='wrap')`` for both symmetric
    and asymmetric structuring elements.

    Args:
        image: 2D binary array (values in ``{0, 1}`` or ``bool``).
        structure: 2D binary structuring element. Defaults to :data:`CROSS_5`.
        origin: Origin ``(oy, ox)`` inside ``structure``. Defaults to ``(kh // 2, kw // 2)``.

    Returns:
        2D ``uint8`` binary array of the same shape as ``image``.
    """
    arr = _as_2d_binary(image).astype(np.bool_)
    offsets = _structure_offsets(structure, origin=origin)
    shifted = [np.roll(arr, (-dr, -dc), axis=(0, 1)) for dr, dc in offsets]
    return np.logical_and.reduce(shifted).astype(np.uint8)


def binary_dilation_ref(
    image: np.ndarray,
    structure: Optional[np.ndarray] = None,
    *,
    origin: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Periodic (wrap-around) binary dilation: ``max_{(dr, dc) in B} A[(y-dr)%H, (x-dc)%W]``.

    Uses the standard reflected structuring element, matching
    ``scipy.ndimage.grey_dilation(A, footprint=B, mode='wrap')`` and duality
    ``dilation(A, B) == 1 - erosion(1 - A, reflect(B))``.

    Args:
        image: 2D binary array (values in ``{0, 1}`` or ``bool``).
        structure: 2D binary structuring element. Defaults to :data:`CROSS_5`.
        origin: Origin ``(oy, ox)`` inside ``structure``. Defaults to ``(kh // 2, kw // 2)``.

    Returns:
        2D ``uint8`` binary array of the same shape as ``image``.
    """
    arr = _as_2d_binary(image).astype(np.bool_)
    offsets = _structure_offsets(structure, origin=origin)
    shifted = [np.roll(arr, (dr, dc), axis=(0, 1)) for dr, dc in offsets]
    return np.logical_or.reduce(shifted).astype(np.uint8)


def scipy_binary_morphology_ref(
    image: np.ndarray,
    op: str,
    structure: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Cross-check periodic binary morphology via ``scipy.ndimage`` (``mode='wrap'``).

    Note: ``scipy.ndimage.binary_erosion``/``binary_dilation`` only support constant border
    padding, whereas ``grey_erosion``/``grey_dilation`` on ``{0, 1}`` arrays are exact
    binary morphology and natively support ``mode='wrap'``.
    """
    if _scipy_ndimage is None:  # pragma: no cover
        raise ImportError("scipy.ndimage is required for scipy_binary_morphology_ref.")
    arr = _as_2d_binary(image)
    se = CROSS_5 if structure is None else _as_2d_binary(structure, name="structure")
    if not np.any(se):
        raise ValueError("Structuring element must contain at least one foreground (1) entry.")
    if op == "erosion":
        return _scipy_ndimage.grey_erosion(arr, footprint=se.astype(bool), mode="wrap").astype(np.uint8)
    if op == "dilation":
        return _scipy_ndimage.grey_dilation(arr, footprint=se.astype(bool), mode="wrap").astype(np.uint8)
    raise ValueError(f"Unknown morphology op {op!r}; expected 'erosion' or 'dilation'.")


# ---------------------------------------------------------------------------
# 3. Histogram thresholding & segmentation (Caraiman & Manta, TCS 529, 2014)
# ---------------------------------------------------------------------------


def histogram_ref(
    image: np.ndarray,
    intensity_bits: int = 8,
    *,
    density: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact ``2^q``-bin grey-level histogram via ``np.histogram``.

    Args:
        image: 2D greyscale image in ``[0, 1]``.
        intensity_bits: Quantisation depth ``q >= 1``.
        density: If ``True``, normalise counts to probabilities summing to 1.

    Returns:
        Tuple ``(hist, bin_edges)`` where ``hist`` has length ``2^q`` and ``bin_edges``
        is ``np.arange(2^q + 1)``.
    """
    q = _validate_intensity_bits(intensity_bits)
    levels = quantise_levels(image, q)
    bins = np.arange((1 << q) + 1, dtype=np.int64)
    counts, edges = np.histogram(levels.ravel(), bins=bins)
    if density:
        return counts.astype(np.float64) / float(levels.size), edges
    return counts.astype(np.int64), edges


def _threshold_to_level(threshold: Union[int, float], intensity_bits: int, is_level: bool) -> int:
    """Convert a float ``[0, 1]`` or integer grey-level threshold to an integer level."""
    q = _validate_intensity_bits(intensity_bits)
    max_level = (1 << q) - 1
    if is_level:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, np.integer)):
            raise ValueError(f"Integer threshold expected when is_level=True, got {threshold!r}.")
        t = int(threshold)
        if t < 0 or t > max_level + 1:
            raise ValueError(f"Level threshold must lie in [0, {max_level + 1}], got {t}.")
        return t
    tf = float(threshold)
    if not math.isfinite(tf) or tf < 0.0 or tf > 1.0:
        raise ValueError(f"Normalised threshold must lie in [0, 1], got {threshold!r}.")
    return int(math.ceil(tf * max_level - 1e-12))


def threshold_ref(
    image: np.ndarray,
    threshold: Union[int, float],
    *,
    intensity_bits: int = 8,
    is_level: bool = False,
    inclusive: bool = True,
) -> np.ndarray:
    """Single-threshold binary segmentation mask on quantised grey levels.

    Matches Hanai's ``quantum_partition`` convention (``levels >= T`` when
    ``inclusive=True``).
    """
    q = _validate_intensity_bits(intensity_bits)
    levels = quantise_levels(image, q)
    level_t = _threshold_to_level(threshold, q, is_level=is_level)
    if inclusive:
        return (levels >= level_t).astype(np.uint8)
    return (levels > level_t).astype(np.uint8)


def otsu_threshold_ref(image: np.ndarray, intensity_bits: int = 8) -> int:
    """Compute the optimal Otsu integer threshold ``T`` maximising between-class variance.

    Class 0 is ``levels < T`` and class 1 is ``levels >= T``. Returns ``0`` for a
    constant image.
    """
    probs, _ = histogram_ref(image, intensity_bits=intensity_bits, density=True)
    num_levels = probs.shape[0]
    level_vals = np.arange(num_levels, dtype=np.float64)

    # Cumulative weight w0(T) = P(level < T), cumulative mean mu0_num(T) = sum_{i<T} i * p_i
    w0 = np.cumsum(probs)[:-1]
    w1 = 1.0 - w0
    mu_total = float(np.dot(level_vals, probs))
    mu0_num = np.cumsum(level_vals * probs)[:-1]

    valid = (w0 > 0.0) & (w1 > 0.0)
    if not np.any(valid):
        return 0

    sigma_b2 = np.full(num_levels - 1, -1.0, dtype=np.float64)
    mu0 = mu0_num[valid] / w0[valid]
    mu1 = (mu_total - mu0_num[valid]) / w1[valid]
    sigma_b2[valid] = w0[valid] * w1[valid] * (mu0 - mu1) ** 2
    # Index k corresponds to split between <= k and >= k + 1, so T = k + 1.
    return int(np.argmax(sigma_b2)) + 1


def histogram_segmentation_ref(
    image: np.ndarray,
    thresholds: Sequence[Union[int, float]],
    *,
    intensity_bits: int = 8,
    is_level: bool = False,
    right: bool = False,
) -> np.ndarray:
    """Multi-level histogram segmentation via ``np.digitize`` on quantised grey levels.

    With ``right=False`` (default), ``K`` strictly increasing thresholds ``[T_0, ..., T_{K-1}]``
    assign class ``0`` to ``level < T_0``, class ``c`` to ``T_{c-1} <= level < T_c``, and
    class ``K`` to ``level >= T_{K-1}`` (matching :func:`threshold_ref` for ``K = 1``).
    """
    q = _validate_intensity_bits(intensity_bits)
    if len(thresholds) == 0:
        raise ValueError("thresholds must be a non-empty sequence.")
    levels = quantise_levels(image, q)
    bins = np.array([_threshold_to_level(t, q, is_level=is_level) for t in thresholds], dtype=np.int64)
    if np.any(np.diff(bins) <= 0):
        raise ValueError(f"Quantised thresholds must be strictly increasing, got {bins.tolist()}.")
    return np.digitize(levels, bins=bins, right=right).astype(np.int64)


# ---------------------------------------------------------------------------
# 4. Q-Seg graph-cut QUBO references (Venkatesh et al., 2024, arXiv:2311.12912)
# ---------------------------------------------------------------------------


def pixel_graph_weights(
    image: np.ndarray,
    *,
    connectivity: int = 4,
    sigma: Optional[float] = None,
    mode: str = "signed_gaussian",
    threshold: float = 0.5,
    periodic: bool = False,
) -> np.ndarray:
    """Build a symmetric ``(N, N)`` pixel-graph edge-weight matrix for an ``H x W`` image.

    Args:
        image: 2D greyscale image in ``[0, 1]``.
        connectivity: ``4`` (cardinal neighbours) or ``8`` (cardinal + diagonal).
        sigma: Gaussian RBF bandwidth. Defaults to ``max(std(image), 1e-6)`` (or ``0.25``
            for constant images).
        mode: Edge weight definition:
            - ``"gaussian"``: similarity ``s_ij = exp(-(I_i - I_j)^2 / (2 * sigma^2))``.
            - ``"dissimilarity"``: ``1 - s_ij`` (non-negative; suitable for Max-Cut).
            - ``"signed_gaussian"`` (default): ``s_ij - threshold`` (positive attracts
              similar pixels, negative repels dissimilar pixels; avoids trivial all-0/all-1
              min-cut collapse).
        threshold: Shift parameter used when ``mode="signed_gaussian"``.
        periodic: Whether to wrap grid edges around image borders.

    Returns:
        Symmetric ``(H*W, H*W)`` ``float64`` adjacency weight matrix with zero diagonal.
    """
    arr = _as_2d_float(image, check_unit_range=True)
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")
    if mode not in ("gaussian", "dissimilarity", "signed_gaussian"):
        raise ValueError(f"Unsupported weight mode {mode!r}.")

    h, w = arr.shape
    n = h * w
    if sigma is None:
        std = float(np.std(arr))
        sigma_val = std if std > 1e-6 else 0.25
    else:
        sigma_val = float(sigma)
        if not math.isfinite(sigma_val) or sigma_val <= 0.0:
            raise ValueError(f"sigma must be positive and finite, got {sigma!r}.")

    deltas = [(0, 1), (1, 0)] if connectivity == 4 else [(0, 1), (1, 0), (1, 1), (1, -1)]
    weights = np.zeros((n, n), dtype=np.float64)

    for y in range(h):
        for x in range(w):
            i = y * w + x
            for dy, dx in deltas:
                ny, nx = y + dy, x + dx
                if periodic:
                    ny %= h
                    nx %= w
                elif not (0 <= ny < h and 0 <= nx < w):
                    continue
                j = ny * w + nx
                if i == j:
                    continue
                diff = arr[y, x] - arr[ny, nx]
                sim = math.exp(-(diff * diff) / (2.0 * sigma_val * sigma_val))
                if mode == "gaussian":
                    wij = sim
                elif mode == "dissimilarity":
                    wij = 1.0 - sim
                else:
                    wij = sim - float(threshold)
                weights[i, j] = wij
                weights[j, i] = wij
    return weights


def graph_cut_qubo(
    weights: np.ndarray,
    *,
    objective: str = "min_cut",
    upper_triangular: bool = True,
) -> np.ndarray:
    """Convert a symmetric graph weight matrix ``W`` into a QUBO matrix ``Q``.

    For binary ``x in {0, 1}^N``, the cut energy is
    ``Cut(x) = sum_{i < j} W_ij (x_i - x_j)^2 = sum_{i < j} W_ij (x_i + x_j - 2 x_i x_j)``.

    - ``objective="min_cut"`` builds ``Q`` such that ``x^T Q x = +Cut(x)``.
    - ``objective="max_cut"`` builds ``Q`` such that ``x^T Q x = -Cut(x)``.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] == 0:
        raise ValueError(f"weights must be a non-empty square matrix, got shape {w.shape}.")
    if not np.allclose(w, w.T, atol=1e-12):
        raise ValueError("weights matrix must be symmetric.")
    if objective not in ("min_cut", "max_cut"):
        raise ValueError(f"objective must be 'min_cut' or 'max_cut', got {objective!r}.")

    w_clean = w.copy()
    np.fill_diagonal(w_clean, 0.0)
    sign = 1.0 if objective == "min_cut" else -1.0

    # Symmetric Laplacian L = diag(W @ 1) - W satisfies x^T L x = Cut(x) for binary x.
    q_sym = sign * (np.diag(np.sum(w_clean, axis=1)) - w_clean)
    if not upper_triangular:
        return q_sym
    q_upper = np.triu(q_sym)
    q_upper += np.triu(q_sym, k=1)
    return q_upper


def qseg_qubo_ref(
    image: np.ndarray,
    *,
    connectivity: int = 4,
    sigma: Optional[float] = None,
    threshold: float = 0.5,
    periodic: bool = False,
    upper_triangular: bool = True,
) -> np.ndarray:
    """Build the classical Q-Seg graph-cut QUBO matrix for binary image segmentation."""
    w = pixel_graph_weights(
        image,
        connectivity=connectivity,
        sigma=sigma,
        mode="signed_gaussian",
        threshold=threshold,
        periodic=periodic,
    )
    return graph_cut_qubo(w, objective="min_cut", upper_triangular=upper_triangular)


def qubo_energy(qubo: np.ndarray, x: np.ndarray) -> float:
    """Evaluate exact QUBO objective ``x^T Q x`` for a binary vector or 2D binary mask."""
    q = np.asarray(qubo, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError(f"QUBO matrix must be square, got shape {q.shape}.")
    xv = np.asarray(x, dtype=np.float64).ravel()
    if xv.shape[0] != q.shape[0]:
        raise ValueError(f"State length {xv.shape[0]} does not match QUBO dimension {q.shape[0]}.")
    if not np.all((xv == 0.0) | (xv == 1.0)):
        raise ValueError("QUBO state x must contain only binary values (0 or 1).")
    return float(xv @ q @ xv)


def solve_qubo_bruteforce(
    qubo: np.ndarray,
    *,
    max_vars: int = 20,
    atol: float = 1e-12,
) -> Tuple[np.ndarray, float, list[np.ndarray]]:
    """Exact vectorized brute-force minimiser of ``x^T Q x`` over ``{0, 1}^N``.

    Easily handles 3x3 (``N = 9``, 512 states) and 4x4 (``N = 16``, 65,536 states) QUBOs.

    Returns:
        Tuple ``(best_x, min_energy, all_optimal_xs)``, where ``best_x`` is the
        lexicographically smallest optimal binary vector (``uint8``), ``min_energy`` is
        the exact minimum energy, and ``all_optimal_xs`` lists all states within ``atol``
        of ``min_energy`` (exposing label-swap symmetry ``x`` and ``1 - x``).
    """
    q = np.asarray(qubo, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != q.shape[1] or q.shape[0] == 0:
        raise ValueError(f"QUBO matrix must be non-empty square, got shape {q.shape}.")
    n = q.shape[0]
    if n > max_vars:
        raise ValueError(f"Refusing brute-force solve for N={n} > max_vars={max_vars}.")

    # Symmetrise off-diagonals without changing x^T Q x for binary x.
    q_eff = 0.5 * (q + q.T)
    total = 1 << n
    chunk = min(total, 16384)
    bit_shifts = np.arange(n - 1, -1, -1, dtype=np.int64)

    min_energy = math.inf
    optimal_ints: list[int] = []

    for start in range(0, total, chunk):
        end = min(start + chunk, total)
        ints = np.arange(start, end, dtype=np.int64)
        xs = ((ints[:, None] >> bit_shifts[None, :]) & 1).astype(np.float64)
        energies = np.einsum("ij,jk,ik->i", xs, q_eff, xs)
        local_min = float(np.min(energies))

        if local_min < min_energy - atol:
            min_energy = local_min
            mask = energies <= min_energy + atol
            optimal_ints = ints[mask].tolist()
        elif local_min <= min_energy + atol:
            min_energy = min(min_energy, local_min)
            mask = energies <= min_energy + atol
            optimal_ints.extend(ints[mask].tolist())

    # Re-filter optimal_ints in case min_energy tightened slightly across chunks.
    optimal_xs: list[np.ndarray] = []
    for idx in sorted(set(optimal_ints)):
        vec = ((idx >> bit_shifts) & 1).astype(np.uint8)
        if qubo_energy(q, vec) <= min_energy + atol:
            optimal_xs.append(vec)
    best_x = optimal_xs[0]
    best_energy = qubo_energy(q, best_x)
    return best_x, best_energy, optimal_xs


def segmentation_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, Union[float, bool]]:
    """Compute label-swap-invariant binary segmentation metrics.

    Unsupervised graph-cut segmentation is invariant under swapping class labels
    ``0 <-> 1``. This helper evaluates both ``pred`` and ``1 - pred`` against ``truth``,
    selecting the alignment with higher pixel accuracy (breaking ties by mean IoU).

    Returns:
        Dictionary with keys ``accuracy``, ``iou`` (foreground class 1 IoU),
        ``mean_iou`` (average of class-0 and class-1 IoU), ``dice``, and ``flipped``
        (``True`` if ``1 - pred`` was selected).
    """
    p = _as_2d_binary(pred, name="pred").astype(np.bool_)
    t = _as_2d_binary(truth, name="truth").astype(np.bool_)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs truth {t.shape}.")

    def _eval(cand: np.ndarray, flipped: bool) -> dict[str, Union[float, bool]]:
        acc = float(np.mean(cand == t))
        inter1 = int(np.sum(cand & t))
        union1 = int(np.sum(cand | t))
        iou1 = 1.0 if union1 == 0 else inter1 / union1

        inter0 = int(np.sum((~cand) & (~t)))
        union0 = int(np.sum((~cand) | (~t)))
        iou0 = 1.0 if union0 == 0 else inter0 / union0

        denom_dice = int(np.sum(cand)) + int(np.sum(t))
        dice = 1.0 if denom_dice == 0 else (2.0 * inter1) / denom_dice
        return {
            "accuracy": acc,
            "iou": float(iou1),
            "mean_iou": 0.5 * (float(iou0) + float(iou1)),
            "dice": float(dice),
            "flipped": flipped,
        }

    m_same = _eval(p, flipped=False)
    m_flip = _eval(~p, flipped=True)
    if (m_flip["accuracy"], m_flip["mean_iou"]) > (m_same["accuracy"], m_same["mean_iou"]):
        return m_flip
    return m_same


# ---------------------------------------------------------------------------
# 5. Feature point extraction references (Zhang et al., QIP 14, 2015)
# ---------------------------------------------------------------------------


def _shift_2d(arr: np.ndarray, dy: int, dx: int, boundary: str) -> np.ndarray:
    """Return neighbour array ``out[y, x] = arr[y + dy, x + dx]`` under ``wrap`` or ``edge``."""
    if boundary == "wrap":
        return np.roll(arr, (-dy, -dx), axis=(0, 1))
    if boundary == "edge":
        h, w = arr.shape
        ys = np.clip(np.arange(h) + dy, 0, h - 1)
        xs = np.clip(np.arange(w) + dx, 0, w - 1)
        return arr[np.ix_(ys, xs)]
    raise ValueError(f"Unsupported boundary {boundary!r}; expected 'wrap' or 'edge'.")


def discrete_gradient_ref(
    image: np.ndarray,
    *,
    intensity_bits: int = 8,
    norm: str = "l1",
    boundary: str = "wrap",
) -> np.ndarray:
    """Compute exact discrete forward-difference gradient magnitude on quantised levels.

    Uses ``gx = I(y, x+1) - I(y, x)`` and ``gy = I(y+1, x) - I(y, x)``.
    """
    levels = quantise_levels(image, intensity_bits).astype(np.float64)
    gx = _shift_2d(levels, 0, 1, boundary) - levels
    gy = _shift_2d(levels, 1, 0, boundary) - levels
    if norm == "l1":
        return np.abs(gx) + np.abs(gy)
    if norm == "l2":
        return np.hypot(gx, gy)
    if norm == "linf":
        return np.maximum(np.abs(gx), np.abs(gy))
    raise ValueError(f"Unsupported norm {norm!r}; expected 'l1', 'l2', or 'linf'.")


def local_extrema_ref(
    image: np.ndarray,
    *,
    intensity_bits: int = 8,
    connectivity: int = 8,
    threshold: int = 1,
    mode: str = "both",
    boundary: str = "wrap",
    margin: str = "all",
) -> np.ndarray:
    """Detect local intensity extrema in a 4- or 8-connected pixel neighbourhood.

    Args:
        image: 2D greyscale image in ``[0, 1]``.
        intensity_bits: Quantisation depth ``q >= 1``.
        connectivity: ``4`` or ``8``.
        threshold: Minimum integer grey-level contrast ``T >= 1``.
        mode: ``"max"``, ``"min"``, or ``"both"``.
        boundary: ``"wrap"`` (periodic) or ``"edge"`` (clamped border).
        margin:
            - ``"all"`` (default): pixel exceeds (or is below) *every* neighbour by at
              least ``threshold`` (``I(p) - max(nb) >= T`` / ``min(nb) - I(p) >= T``).
            - ``"range"``: strict local extremum (``I(p) > max(nb)`` / ``I(p) < min(nb)``)
              with neighbourhood range ``>= threshold``.

    Returns:
        2D ``uint8`` binary feature mask ``{0, 1}``.
    """
    if connectivity == 4:
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    elif connectivity == 8:
        deltas = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")
    if mode not in ("max", "min", "both"):
        raise ValueError(f"mode must be 'max', 'min', or 'both', got {mode!r}.")
    if margin not in ("all", "range"):
        raise ValueError(f"margin must be 'all' or 'range', got {margin!r}.")
    if threshold < 1:
        raise ValueError(f"threshold must be >= 1, got {threshold!r}.")

    levels = quantise_levels(image, intensity_bits)
    neighbours = np.stack([_shift_2d(levels, dy, dx, boundary) for dy, dx in deltas], axis=0)
    nb_max = np.max(neighbours, axis=0)
    nb_min = np.min(neighbours, axis=0)

    if margin == "all":
        is_max = (levels - nb_max) >= threshold
        is_min = (nb_min - levels) >= threshold
    else:
        is_max = (levels > nb_max) & ((levels - nb_min) >= threshold)
        is_min = (levels < nb_min) & ((nb_max - levels) >= threshold)

    if mode == "max":
        return is_max.astype(np.uint8)
    if mode == "min":
        return is_min.astype(np.uint8)
    return (is_max | is_min).astype(np.uint8)


def feature_points_ref(
    image: np.ndarray,
    *,
    intensity_bits: int = 8,
    method: str = "extremum",
    threshold: int = 1,
    connectivity: int = 8,
    boundary: str = "wrap",
) -> np.ndarray:
    """Classical feature point reference supporting extremum and discrete-gradient rules.

    Args:
        image: 2D greyscale image in ``[0, 1]``.
        intensity_bits: Quantisation depth ``q >= 1``.
        method:
            - ``"extremum"``: local maxima/minima with neighbour contrast ``>= threshold``.
            - ``"gradient"``: pixels with L1 discrete gradient ``>= threshold``.
            - ``"gradient_extremum"``: pixels that are strict local maxima of L1 gradient
              with gradient magnitude ``>= threshold``.
        threshold: Integer grey-level threshold ``>= 1``.
        connectivity: ``4`` or ``8`` neighbourhood (used for extremum checks).
        boundary: ``"wrap"`` or ``"edge"``.

    Returns:
        2D ``uint8`` binary feature mask ``{0, 1}``.
    """
    if method == "extremum":
        return local_extrema_ref(
            image,
            intensity_bits=intensity_bits,
            connectivity=connectivity,
            threshold=threshold,
            mode="both",
            boundary=boundary,
        )
    if method == "gradient":
        if threshold < 1:
            raise ValueError(f"threshold must be >= 1, got {threshold!r}.")
        grad = discrete_gradient_ref(image, intensity_bits=intensity_bits, norm="l1", boundary=boundary)
        return (grad >= threshold).astype(np.uint8)
    if method == "gradient_extremum":
        if threshold < 1:
            raise ValueError(f"threshold must be >= 1, got {threshold!r}.")
        grad = discrete_gradient_ref(image, intensity_bits=intensity_bits, norm="l1", boundary=boundary)
        deltas = (
            [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if connectivity == 4
            else [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        )
        if connectivity not in (4, 8):
            raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}.")
        nb_max = np.max(np.stack([_shift_2d(grad, dy, dx, boundary) for dy, dx in deltas], axis=0), axis=0)
        return ((grad > nb_max) & (grad >= threshold)).astype(np.uint8)
    raise ValueError(f"Unsupported feature method {method!r}.")


# ---------------------------------------------------------------------------
# 6. Image comparison & pattern search (Yan 2013; Buhrman 2001; Grover 1997)
# ---------------------------------------------------------------------------


def neqr_overlap_ref(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    intensity_bits: int = 8,
    pad_to_pow2: bool = False,
) -> float:
    """Exact pixel-equality fraction ``<I_A | I_B>`` for two NEQR-encoded images.

    When both images have power-of-two pixel counts, ``<I_A | I_B>`` equals the exact
    fraction of pixel positions whose quantised ``q``-bit grey levels are identical.
    If ``pad_to_pow2=True`` and ``H * W`` is not a power of 2, padded basis states (which
    carry level 0 in both NEQR states) are included in the inner product.
    """
    la = quantise_levels(image_a, intensity_bits)
    lb = quantise_levels(image_b, intensity_bits)
    if la.shape != lb.shape:
        raise ValueError(f"Image shape mismatch: {la.shape} vs {lb.shape}.")
    equal_pixels = int(np.sum(la == lb))
    num_pixels = la.size
    if not pad_to_pow2:
        return equal_pixels / float(num_pixels)
    n_pos = (num_pixels - 1).bit_length()
    total_slots = 1 << n_pos
    padded_equal = total_slots - num_pixels
    return (equal_pixels + padded_equal) / float(total_slots)


def state_overlap_ref(state_a: np.ndarray, state_b: np.ndarray) -> float:
    """Absolute inner product ``|<psi_a | psi_b>|`` between two statevectors."""
    va = np.asarray(state_a, dtype=np.complex128).ravel()
    vb = np.asarray(state_b, dtype=np.complex128).ravel()
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"Statevector shape mismatch or empty: {va.shape} vs {vb.shape}.")
    return float(np.abs(np.vdot(va, vb)))


def swap_test_prob_zero_ref(overlap: float) -> float:
    """Theoretical swap-test ancilla probability ``P(0) = (1 + |<a|b>|^2) / 2``."""
    ov = abs(float(overlap))
    if not math.isfinite(ov) or ov > 1.0 + 1e-12:
        raise ValueError(f"overlap magnitude must lie in [0, 1], got {overlap!r}.")
    ov = min(ov, 1.0)
    return 0.5 * (1.0 + ov * ov)


def pattern_search_ref(
    image: np.ndarray,
    pattern: np.ndarray,
    *,
    boundary: str = "valid",
) -> list[Tuple[int, int]]:
    """Exact sliding-window binary pattern matcher returning sorted ``(row, col)`` matches.

    Handles 0, 1, and multiple (including overlapping) matches.

    Args:
        image: 2D binary host image of shape ``(H, W)``.
        pattern: 2D binary template of shape ``(ph, pw)`` with ``ph <= H`` and ``pw <= W``.
        boundary:
            - ``"valid"`` (default): top-left coordinates ``0 <= r <= H - ph``,
              ``0 <= c <= W - pw`` (no wrap-around).
            - ``"wrap"``: periodic wrap-around over all ``0 <= r < H``, ``0 <= c < W``.

    Returns:
        Sorted list of ``(row, col)`` top-left coordinates where ``pattern`` matches
        ``image`` exactly.
    """
    img = _as_2d_binary(image, name="image")
    pat = _as_2d_binary(pattern, name="pattern")
    h, w = img.shape
    ph, pw = pat.shape
    if ph > h or pw > w:
        raise ValueError(f"Pattern shape {pat.shape} exceeds image shape {img.shape}.")
    if boundary not in ("valid", "wrap"):
        raise ValueError(f"boundary must be 'valid' or 'wrap', got {boundary!r}.")

    matches: list[Tuple[int, int]] = []
    if boundary == "valid":
        for r in range(h - ph + 1):
            for c in range(w - pw + 1):
                if np.array_equal(img[r : r + ph, c : c + pw], pat):
                    matches.append((r, c))
    else:
        for r in range(h):
            rows = (np.arange(ph) + r) % h
            for c in range(w):
                cols = (np.arange(pw) + c) % w
                if np.array_equal(img[np.ix_(rows, cols)], pat):
                    matches.append((r, c))
    return matches


def grover_optimal_rounds(num_items: int, num_matches: int) -> int:
    """Return optimal Grover iteration count ``floor((pi / 4) * sqrt(N / M))``.

    Returns ``0`` when ``num_matches == 0`` or ``num_matches == num_items``.
    """
    if num_items < 1:
        raise ValueError(f"num_items must be >= 1, got {num_items!r}.")
    if num_matches < 0 or num_matches > num_items:
        raise ValueError(f"num_matches must lie in [0, {num_items}], got {num_matches!r}.")
    if num_matches == 0 or num_matches == num_items:
        return 0
    return int(math.floor((math.pi / 4.0) * math.sqrt(num_items / float(num_matches))))


def grover_success_probability(num_items: int, num_matches: int, rounds: int) -> float:
    """Exact total measurement probability of all ``M`` marked items after ``rounds``."""
    if num_items < 1:
        raise ValueError(f"num_items must be >= 1, got {num_items!r}.")
    if num_matches < 0 or num_matches > num_items:
        raise ValueError(f"num_matches must lie in [0, {num_items}], got {num_matches!r}.")
    if rounds < 0:
        raise ValueError(f"rounds must be >= 0, got {rounds!r}.")
    if num_matches == 0:
        return 0.0
    if num_matches == num_items:
        return 1.0
    theta = math.asin(math.sqrt(num_matches / float(num_items)))
    return float(math.sin((2 * rounds + 1) * theta) ** 2)


# ---------------------------------------------------------------------------
# 7. Watermarking & steganography (Iliyasu 2012; Heidari & Naseri 2016; Jiang 2016)
# ---------------------------------------------------------------------------


def lsb_watermark_embed_ref(
    cover: np.ndarray,
    watermark: np.ndarray,
    *,
    intensity_bits: int = 8,
    bit_plane: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Embed a binary watermark into a chosen bit-plane (default LSB, plane 0) of ``cover``.

    Models the reversible SWAP-based LSB watermark: returns both the watermarked image and
    the displaced original bit-plane so :func:`lsb_watermark_restore_ref` can recover the
    exact quantised cover image.

    Args:
        cover: 2D greyscale cover image in ``[0, 1]``.
        watermark: 2D binary watermark of the same shape as ``cover``.
        intensity_bits: Quantisation depth ``q >= 1``.
        bit_plane: Bit index ``0`` (LSB) through ``q - 1`` (MSB).

    Returns:
        Tuple ``(watermarked_image, original_plane)``.
    """
    q = _validate_intensity_bits(intensity_bits)
    if not (0 <= bit_plane < q):
        raise ValueError(f"bit_plane must lie in [0, {q - 1}], got {bit_plane!r}.")
    levels = quantise_levels(cover, q)
    mark = _as_2d_binary(watermark, name="watermark")
    if levels.shape != mark.shape:
        raise ValueError(f"Cover shape {levels.shape} does not match watermark shape {mark.shape}.")

    original_plane = ((levels >> bit_plane) & 1).astype(np.uint8)
    mask = ~(1 << bit_plane)
    wm_levels = (levels & mask) | (mark.astype(np.int64) << bit_plane)
    return dequantise_levels(wm_levels, q), original_plane


def lsb_watermark_extract_ref(
    watermarked: np.ndarray,
    *,
    intensity_bits: int = 8,
    bit_plane: int = 0,
) -> np.ndarray:
    """Blindly extract the binary watermark from ``bit_plane`` (default LSB) of an image."""
    q = _validate_intensity_bits(intensity_bits)
    if not (0 <= bit_plane < q):
        raise ValueError(f"bit_plane must lie in [0, {q - 1}], got {bit_plane!r}.")
    levels = quantise_levels(watermarked, q)
    return ((levels >> bit_plane) & 1).astype(np.uint8)


def lsb_watermark_restore_ref(
    watermarked: np.ndarray,
    original_plane: np.ndarray,
    *,
    intensity_bits: int = 8,
    bit_plane: int = 0,
) -> np.ndarray:
    """Restore the exact quantised cover image from ``watermarked`` and ``original_plane``."""
    q = _validate_intensity_bits(intensity_bits)
    if not (0 <= bit_plane < q):
        raise ValueError(f"bit_plane must lie in [0, {q - 1}], got {bit_plane!r}.")
    levels = quantise_levels(watermarked, q)
    orig = _as_2d_binary(original_plane, name="original_plane")
    if levels.shape != orig.shape:
        raise ValueError(
            f"Watermarked shape {levels.shape} does not match original_plane shape {orig.shape}."
        )
    mask = ~(1 << bit_plane)
    restored = (levels & mask) | (orig.astype(np.int64) << bit_plane)
    return dequantise_levels(restored, q)


def _apply_block_transform(block: np.ndarray, transform: str) -> np.ndarray:
    """Apply an involutive geometric block transform."""
    if transform == "horizontal":
        return block[:, ::-1].copy()
    if transform == "vertical":
        return block[::-1, :].copy()
    if transform in ("both", "rot180"):
        return block[::-1, ::-1].copy()
    if transform == "transpose":
        if block.shape[0] != block.shape[1]:
            raise ValueError(f"transpose requires square blocks, got {block.shape}.")
        return block.T.copy()
    raise ValueError(
        f"Unsupported block transform {transform!r}; expected 'horizontal', 'vertical', 'both', 'rot180', or 'transpose'."
    )


def _prepare_geom_cover(cover: np.ndarray, intensity_bits: Optional[int]) -> np.ndarray:
    arr = _as_2d_float(cover, check_unit_range=True)
    if intensity_bits is None:
        return arr
    return dequantise_levels(quantise_levels(arr, intensity_bits), intensity_bits)


def is_block_symmetric(
    block: np.ndarray,
    *,
    transform: str = "horizontal",
    intensity_bits: Optional[int] = None,
    atol: float = 1e-12,
) -> bool:
    """Return ``True`` if ``block`` is invariant under ``transform`` (hiding a flip mark bit)."""
    blk = _prepare_geom_cover(block, intensity_bits)
    flipped = _apply_block_transform(blk, transform)
    return bool(np.allclose(blk, flipped, atol=atol))


def find_symmetric_blocks(
    cover: np.ndarray,
    block_shape: Tuple[int, int],
    *,
    transform: str = "horizontal",
    intensity_bits: Optional[int] = None,
    atol: float = 1e-12,
) -> list[Tuple[int, int]]:
    """List ``(block_row, block_col)`` indices of blocks invariant under ``transform``."""
    arr = _prepare_geom_cover(cover, intensity_bits)
    bh, bw = int(block_shape[0]), int(block_shape[1])
    h, w = arr.shape
    if bh <= 0 or bw <= 0 or h % bh != 0 or w % bw != 0:
        raise ValueError(f"block_shape {(bh, bw)} does not evenly divide cover shape {(h, w)}.")
    sym: list[Tuple[int, int]] = []
    for by in range(h // bh):
        for bx in range(w // bw):
            blk = arr[by * bh : (by + 1) * bh, bx * bw : (bx + 1) * bw]
            if np.allclose(blk, _apply_block_transform(blk, transform), atol=atol):
                sym.append((by, bx))
    return sym


def _infer_block_shape(
    cover_shape: Tuple[int, int],
    mark_shape: Tuple[int, int],
    block_shape: Optional[Tuple[int, int]],
) -> Tuple[int, int]:
    h, w = cover_shape
    mh, mw = mark_shape
    if block_shape is None:
        if h % mh != 0 or w % mw != 0:
            raise ValueError(
                f"Watermark shape {mark_shape} does not evenly divide cover shape {cover_shape}."
            )
        return h // mh, w // mw
    bh, bw = int(block_shape[0]), int(block_shape[1])
    if bh * mh != h or bw * mw != w:
        raise ValueError(
            f"block_shape {(bh, bw)} * mark_shape {mark_shape} != cover_shape {cover_shape}."
        )
    return bh, bw


def geometric_watermark_embed_ref(
    cover: np.ndarray,
    watermark: np.ndarray,
    *,
    block_shape: Optional[Tuple[int, int]] = None,
    transform: str = "horizontal",
    intensity_bits: Optional[int] = None,
    reject_symmetric: bool = True,
) -> np.ndarray:
    """Embed a binary watermark by conditionally flipping non-overlapping cover blocks.

    When ``watermark[by, bx] == 1``, block ``(by, bx)`` is transformed by ``transform``;
    when ``0``, it is left unchanged.

    Design-trap safeguard: if any block is invariant under ``transform``, flipping it
    produces no change and hides that watermark bit. By default (``reject_symmetric=True``)
    this raises ``ValueError`` listing the symmetric blocks.
    """
    arr = _prepare_geom_cover(cover, intensity_bits)
    mark = _as_2d_binary(watermark, name="watermark")
    bh, bw = _infer_block_shape(arr.shape, mark.shape, block_shape)

    if reject_symmetric:
        sym = find_symmetric_blocks(arr, (bh, bw), transform=transform)
        if sym:
            raise ValueError(
                f"Cover has block(s) symmetric under {transform!r} at {sym}; "
                "a flip watermark bit cannot be recovered on symmetric blocks."
            )

    out = arr.copy()
    mh, mw = mark.shape
    for by in range(mh):
        for bx in range(mw):
            if mark[by, bx] == 1:
                r0, r1 = by * bh, (by + 1) * bh
                c0, c1 = bx * bw, (bx + 1) * bw
                out[r0:r1, c0:c1] = _apply_block_transform(arr[r0:r1, c0:c1], transform)
    return out


def geometric_watermark_extract_ref(
    watermarked: np.ndarray,
    cover: np.ndarray,
    *,
    block_shape: Tuple[int, int],
    transform: str = "horizontal",
    intensity_bits: Optional[int] = None,
    atol: float = 1e-8,
) -> np.ndarray:
    """Extract a geometric block-flip watermark by comparing ``watermarked`` to ``cover``.

    Raises ``ValueError`` if any cover block is symmetric under ``transform`` (ambiguous
    recovery) or if a watermarked block matches neither the original nor the flipped block.
    """
    wm = _prepare_geom_cover(watermarked, intensity_bits)
    cv = _prepare_geom_cover(cover, intensity_bits)
    if wm.shape != cv.shape:
        raise ValueError(f"Shape mismatch: watermarked {wm.shape} vs cover {cv.shape}.")

    bh, bw = int(block_shape[0]), int(block_shape[1])
    h, w = cv.shape
    if bh <= 0 or bw <= 0 or h % bh != 0 or w % bw != 0:
        raise ValueError(f"block_shape {(bh, bw)} does not evenly divide image shape {(h, w)}.")

    sym = find_symmetric_blocks(cv, (bh, bw), transform=transform)
    if sym:
        raise ValueError(
            f"Cover has symmetric block(s) under {transform!r} at {sym}; extraction is ambiguous."
        )

    mh, mw = h // bh, w // bw
    mark = np.zeros((mh, mw), dtype=np.uint8)
    for by in range(mh):
        for bx in range(mw):
            r0, r1 = by * bh, (by + 1) * bh
            c0, c1 = bx * bw, (bx + 1) * bw
            orig_blk = cv[r0:r1, c0:c1]
            flip_blk = _apply_block_transform(orig_blk, transform)
            wm_blk = wm[r0:r1, c0:c1]
            if np.allclose(wm_blk, orig_blk, atol=atol):
                mark[by, bx] = 0
            elif np.allclose(wm_blk, flip_blk, atol=atol):
                mark[by, bx] = 1
            else:
                raise ValueError(
                    f"Watermarked block {(by, bx)} matches neither original nor {transform!r}-flipped cover block."
                )
    return mark


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Unpack ``bytes`` into a 1D ``uint8`` array of bits (big-endian per byte)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr, bitorder="big").astype(np.uint8)


def bits_to_bytes(bits: Sequence[int]) -> bytes:
    """Pack a 1D binary sequence (length a multiple of 8) into ``bytes``."""
    arr = np.asarray(bits)
    if arr.ndim != 1 or arr.size % 8 != 0:
        raise ValueError(f"Expected 1D bit array with length divisible by 8, got shape {arr.shape}.")
    arr_f = np.asarray(arr, dtype=np.float64)
    if not np.all((arr_f == 0.0) | (arr_f == 1.0)):
        raise ValueError("bits must contain only 0 and 1.")
    return np.packbits(arr_f.astype(np.uint8), bitorder="big").tobytes()


def lsb_stego_embed_ref(
    cover: np.ndarray,
    payload_bits: Sequence[int],
    *,
    intensity_bits: int = 8,
    num_lsb: int = 1,
) -> np.ndarray:
    """Embed a 1D binary payload into the ``num_lsb`` least-significant bits of ``cover``.

    Pixels are visited in row-major order; within each pixel, bits are placed from LSB
    (bit 0) upward to bit ``num_lsb - 1``. Unused capacity slots are left unchanged.
    """
    q = _validate_intensity_bits(intensity_bits)
    if isinstance(num_lsb, bool) or not isinstance(num_lsb, int) or not (1 <= num_lsb <= q):
        raise ValueError(f"num_lsb must lie in [1, {q}], got {num_lsb!r}.")

    levels = quantise_levels(cover, q)
    flat = levels.ravel().copy()
    bits = np.asarray(payload_bits)
    if bits.ndim != 1:
        raise ValueError(f"payload_bits must be 1D, got shape {bits.shape}.")
    if bits.size > 0:
        bits_f = np.asarray(bits, dtype=np.float64)
        if not np.all((bits_f == 0.0) | (bits_f == 1.0)):
            raise ValueError("payload_bits must contain only binary values (0 or 1).")
        bits_i = bits_f.astype(np.int64)
    else:
        bits_i = np.empty(0, dtype=np.int64)

    capacity = flat.size * num_lsb
    if bits_i.size > capacity:
        raise ValueError(f"Payload length {bits_i.size} exceeds capacity {capacity}.")

    for idx, bit in enumerate(bits_i):
        pixel_idx = idx // num_lsb
        bit_pos = idx % num_lsb
        flat[pixel_idx] = (flat[pixel_idx] & ~(1 << bit_pos)) | (int(bit) << bit_pos)

    return dequantise_levels(flat.reshape(levels.shape), q)


def lsb_stego_extract_ref(
    stego: np.ndarray,
    *,
    num_bits: Optional[int] = None,
    intensity_bits: int = 8,
    num_lsb: int = 1,
) -> np.ndarray:
    """Extract ``num_bits`` (default full capacity) from the ``num_lsb`` LSBs of ``stego``."""
    q = _validate_intensity_bits(intensity_bits)
    if isinstance(num_lsb, bool) or not isinstance(num_lsb, int) or not (1 <= num_lsb <= q):
        raise ValueError(f"num_lsb must lie in [1, {q}], got {num_lsb!r}.")

    flat = quantise_levels(stego, q).ravel()
    capacity = flat.size * num_lsb
    count = capacity if num_bits is None else int(num_bits)
    if count < 0 or count > capacity:
        raise ValueError(f"num_bits must lie in [0, {capacity}], got {count!r}.")

    out = np.empty(count, dtype=np.uint8)
    for idx in range(count):
        pixel_idx = idx // num_lsb
        bit_pos = idx % num_lsb
        out[idx] = (flat[pixel_idx] >> bit_pos) & 1
    return out


# ---------------------------------------------------------------------------
# 8. Encryption & scrambling references (Zhou et al., IJTP 52, 2013)
# ---------------------------------------------------------------------------


def make_permutation(num_elements: int, *, seed: int = 0) -> np.ndarray:
    """Generate a deterministic bijection on ``0 .. num_elements - 1``."""
    if num_elements < 1:
        raise ValueError(f"num_elements must be >= 1, got {num_elements!r}.")
    return np.random.default_rng(seed).permutation(num_elements).astype(np.int64)


def validate_permutation(perm: Sequence[int], expected_size: Optional[int] = None) -> np.ndarray:
    """Validate that ``perm`` is a bijection of ``0 .. N - 1`` and return it as ``int64``."""
    p = np.asarray(perm, dtype=np.int64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"perm must be a non-empty 1D array, got shape {p.shape}.")
    if expected_size is not None and p.size != expected_size:
        raise ValueError(f"perm length {p.size} does not match expected size {expected_size}.")
    if not np.array_equal(np.sort(p), np.arange(p.size, dtype=np.int64)):
        raise ValueError("perm must be a bijection of 0 .. N - 1.")
    return p


def invert_permutation(perm: Sequence[int]) -> np.ndarray:
    """Compute the exact inverse of a bijection ``perm`` on ``0 .. N - 1``."""
    p = validate_permutation(perm)
    inv = np.empty_like(p)
    inv[p] = np.arange(p.size, dtype=np.int64)
    return inv


def arnold_cat_permutation(size: int, *, iterations: int = 1) -> np.ndarray:
    """Return the 1D flat index permutation for ``iterations`` steps of the 2D Arnold cat map.

    One forward step maps ``(y, x) -> ((y + x) % N, (y + 2*x) % N)`` so that
    ``scrambled[y', x'] = image[y, x]`` (i.e. ``out.ravel()[dst] = img.ravel()[src]``,
    returned as gather index ``perm[dst] = src``).
    """
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size!r}.")
    n = int(size)
    ys, xs = np.meshgrid(np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64), indexing="ij")
    y_cur, x_cur = ys.copy(), xs.copy()

    steps = abs(int(iterations))
    if iterations >= 0:
        for _ in range(steps):
            y_next = (y_cur + x_cur) % n
            x_next = (y_cur + 2 * x_cur) % n
            y_cur, x_cur = y_next, x_next
    else:
        for _ in range(steps):
            y_next = (2 * y_cur - x_cur) % n
            x_next = (-y_cur + x_cur) % n
            y_cur, x_cur = y_next, x_next

    # dst_idx[y, x] = y_cur * n + x_cur receives pixel from src_idx = y * n + x
    src = (ys * n + xs).ravel()
    dst = (y_cur * n + x_cur).ravel()
    perm = np.empty(n * n, dtype=np.int64)
    perm[dst] = src
    return perm


def scramble_ref(
    image: np.ndarray,
    *,
    perm: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
    method: str = "permutation",
    iterations: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically scramble a 2D image by pixel index permutation.

    Args:
        image: 2D array (any numeric dtype; values preserved exactly).
        perm: Explicit 1D gather permutation ``out.ravel()[i] = image.ravel()[perm[i]]``.
        seed: Seed for :func:`make_permutation` when ``method="permutation"`` and ``perm``
            is ``None``. Defaults to ``0``.
        method: ``"permutation"`` (arbitrary/seeded bijection) or ``"arnold"`` (2D Arnold
            cat map on square images).
        iterations: Number of Arnold cat map iterations (used when ``method="arnold"``).

    Returns:
        Tuple ``(scrambled_image, perm)`` where ``perm`` is the exact gather permutation.
    """
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 2D image, got shape {arr.shape}.")

    if perm is not None:
        p = validate_permutation(perm, expected_size=arr.size)
    elif method == "permutation":
        p = make_permutation(arr.size, seed=0 if seed is None else int(seed))
    elif method == "arnold":
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"Arnold cat map requires a square image, got {arr.shape}.")
        p = arnold_cat_permutation(arr.shape[0], iterations=iterations)
    else:
        raise ValueError(f"Unsupported scramble method {method!r}.")

    scrambled = arr.ravel()[p].reshape(arr.shape).copy()
    return scrambled, p


def unscramble_ref(
    scrambled: np.ndarray,
    *,
    perm: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
    method: str = "permutation",
    iterations: int = 1,
) -> np.ndarray:
    """Exact inverse of :func:`scramble_ref`."""
    arr = np.asarray(scrambled)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 2D image, got shape {arr.shape}.")

    if perm is not None:
        p = validate_permutation(perm, expected_size=arr.size)
    elif method == "permutation":
        p = make_permutation(arr.size, seed=0 if seed is None else int(seed))
    elif method == "arnold":
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"Arnold cat map requires a square image, got {arr.shape}.")
        p = arnold_cat_permutation(arr.shape[0], iterations=iterations)
    else:
        raise ValueError(f"Unsupported scramble method {method!r}.")

    inv = invert_permutation(p)
    return arr.ravel()[inv].reshape(arr.shape).copy()


def _apply_key_op(arr: np.ndarray, op: Tuple, *, inverse: bool, intensity_bits: Optional[int]) -> np.ndarray:
    """Apply one invertible geometric (or bit-XOR) key operation or its exact inverse."""
    if not isinstance(op, tuple) or len(op) == 0:
        raise ValueError(f"Each key op must be a non-empty tuple, got {op!r}.")
    name = op[0]
    if name == "flip_h":
        return arr[:, ::-1].copy()
    if name == "flip_v":
        return arr[::-1, :].copy()
    if name == "transpose":
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"transpose requires a square image, got {arr.shape}.")
        return arr.T.copy()
    if name == "rot90":
        k = int(op[1]) if len(op) > 1 else 1
        return np.rot90(arr, k=-k if inverse else k).copy()
    if name == "shift":
        dr, dc = int(op[1]), int(op[2])
        if inverse:
            dr, dc = -dr, -dc
        return np.roll(arr, (dr, dc), axis=(0, 1)).copy()
    if name == "arnold":
        iters = int(op[1]) if len(op) > 1 else 1
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"arnold requires a square image, got {arr.shape}.")
        if inverse:
            return unscramble_ref(arr, method="arnold", iterations=iters)
        return scramble_ref(arr, method="arnold", iterations=iters)[0]
    if name == "xor":
        if intensity_bits is None:
            raise ValueError("'xor' key op requires intensity_bits to be set.")
        q = _validate_intensity_bits(intensity_bits)
        mask = int(op[1])
        max_level = (1 << q) - 1
        if not (0 <= mask <= max_level):
            raise ValueError(f"xor mask must lie in [0, {max_level}], got {mask}.")
        levels = quantise_levels(arr, q)
        return dequantise_levels(levels ^ mask, q)
    raise ValueError(f"Unknown geometric encryption key op {name!r}.")


def geometric_encrypt_ref(
    image: np.ndarray,
    key_ops: Sequence[Tuple],
    *,
    intensity_bits: Optional[int] = None,
) -> np.ndarray:
    """Encrypt an image via an ordered sequence of invertible geometric transforms.

    Supported key ops: ``("flip_h",)``, ``("flip_v",)``, ``("transpose",)``,
    ``("rot90", k)``, ``("shift", dr, dc)``, ``("arnold", k)``, and
    ``("xor", mask)`` (when ``intensity_bits`` is provided).
    """
    arr = _prepare_geom_cover(image, intensity_bits)
    out = arr.copy()
    for op in key_ops:
        out = _apply_key_op(out, op, inverse=False, intensity_bits=intensity_bits)
    return out


def geometric_decrypt_ref(
    encrypted: np.ndarray,
    key_ops: Sequence[Tuple],
    *,
    intensity_bits: Optional[int] = None,
) -> np.ndarray:
    """Exact inverse of :func:`geometric_encrypt_ref` (applies inverted ops in reverse)."""
    arr = _prepare_geom_cover(encrypted, intensity_bits)
    out = arr.copy()
    for op in reversed(key_ops):
        out = _apply_key_op(out, op, inverse=True, intensity_bits=intensity_bits)
    return out


# ---------------------------------------------------------------------------
# 9. Deterministic test fixtures for v0.3 verification
# ---------------------------------------------------------------------------


def make_seeded_greyscale(
    shape: Tuple[int, int] = (4, 4),
    *,
    intensity_bits: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Return a deterministic ``[0, 1]`` image whose pixels are exact ``q``-bit levels."""
    q = _validate_intensity_bits(intensity_bits)
    levels = np.random.default_rng(seed).integers(0, 1 << q, size=shape, dtype=np.int64)
    return dequantise_levels(levels, q)


def make_seeded_binary(
    shape: Tuple[int, int] = (4, 4),
    *,
    seed: int = 0,
    p: float = 0.5,
) -> np.ndarray:
    """Return a deterministic 2D binary ``uint8`` array."""
    return (np.random.default_rng(seed).random(shape) < p).astype(np.uint8)


def make_watermark_suite(
    shape: Tuple[int, int] = (4, 4),
    seeds: Iterable[int] = (0, 1, 2, 7, 42),
) -> dict[str, np.ndarray]:
    """Return all-0, all-1, and seeded random binary watermarks for the Done-When gate."""
    suite: dict[str, np.ndarray] = {
        "all_zeros": np.zeros(shape, dtype=np.uint8),
        "all_ones": np.ones(shape, dtype=np.uint8),
    }
    for s in seeds:
        suite[f"seed_{s}"] = make_seeded_binary(shape, seed=int(s))
    return suite


# Exact-multiple greyscale images (zero quantisation rounding error).
GREY_4X4_8BIT: np.ndarray = (np.arange(16, dtype=np.float64).reshape(4, 4) * 17.0) / 255.0
GREY_8X8_8BIT: np.ndarray = (np.arange(64, dtype=np.float64).reshape(8, 8) * 4.0) / 255.0
GREY_4X4_4BIT: np.ndarray = np.arange(16, dtype=np.float64).reshape(4, 4) / 15.0

# Structured binary images exercising both interior and periodic wrap-around boundaries.
BINARY_4X4: np.ndarray = np.array(
    [
        [1, 1, 0, 1],
        [1, 1, 1, 0],
        [0, 1, 1, 0],
        [1, 0, 0, 1],
    ],
    dtype=np.uint8,
)

BINARY_8X8: np.ndarray = np.array(
    [
        [0, 1, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [1, 0, 0, 1, 1, 1, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 1, 1],
    ],
    dtype=np.uint8,
)

# Bimodal 3x3 and 4x4 segmentation patches with exact known ground-truth cuts.
BIMODAL_3X3: np.ndarray = np.array(
    [
        [15, 20, 230],
        [25, 18, 240],
        [235, 245, 250],
    ],
    dtype=np.float64,
) / 255.0

BIMODAL_3X3_MASK: np.ndarray = np.array(
    [
        [0, 0, 1],
        [0, 0, 1],
        [1, 1, 1],
    ],
    dtype=np.uint8,
)

BIMODAL_4X4: np.ndarray = np.array(
    [
        [10, 15, 230, 240],
        [20, 12, 235, 245],
        [18, 22, 228, 250],
        [232, 238, 242, 248],
    ],
    dtype=np.float64,
) / 255.0

BIMODAL_4X4_MASK: np.ndarray = np.array(
    [
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [1, 1, 1, 1],
    ],
    dtype=np.uint8,
)

# Multi-level 4x4 patch with 3 cleanly separated intensity bands (dark / mid / bright).
MULTILEVEL_4X4: np.ndarray = np.array(
    [
        [10, 20, 120, 130],
        [15, 25, 125, 135],
        [128, 132, 235, 245],
        [122, 126, 240, 250],
    ],
    dtype=np.float64,
) / 255.0

# Greyscale patch with unambiguous isolated peak (1, 1) and valley (2, 2).
FEATURE_PATCH_4X4: np.ndarray = np.array(
    [
        [100, 100, 100, 100],
        [100, 220, 100, 100],
        [100, 100, 20, 100],
        [100, 100, 100, 100],
    ],
    dtype=np.float64,
) / 255.0

FEATURE_PATCH_8X8: np.ndarray = np.full((8, 8), 120.0, dtype=np.float64) / 255.0
FEATURE_PATCH_8X8[2, 2] = 240.0 / 255.0  # bright peak
FEATURE_PATCH_8X8[5, 6] = 15.0 / 255.0   # dark valley

# Pattern-search fixtures: 0 matches, 1 match, and multiple matches (including wrap-around).
PATTERN_2X2: np.ndarray = np.array([[1, 0], [0, 1]], dtype=np.uint8)

PATTERN_HOST_0_MATCH: np.ndarray = np.zeros((8, 8), dtype=np.uint8)
PATTERN_HOST_0_MATCH[1:4, 1:4] = 1  # solid 3x3 block has no [[1, 0], [0, 1]]

PATTERN_HOST_1_MATCH: np.ndarray = np.zeros((8, 8), dtype=np.uint8)
PATTERN_HOST_1_MATCH[3:5, 4:6] = PATTERN_2X2  # single match at (3, 4)
PATTERN_HOST_1_MATCH_POS: Tuple[int, int] = (3, 4)

PATTERN_HOST_MULTI_MATCH: np.ndarray = np.zeros((8, 8), dtype=np.uint8)
PATTERN_HOST_MULTI_MATCH[2:4, 1:3] = PATTERN_2X2  # valid match at (2, 1)
PATTERN_HOST_MULTI_MATCH[4:6, 5:7] = PATTERN_2X2  # valid match at (4, 5)
# Wrap-around match starting at (7, 7): (7,7)=1, (7,0)=0, (0,7)=0, (0,0)=1
PATTERN_HOST_MULTI_MATCH[7, 7] = 1
PATTERN_HOST_MULTI_MATCH[0, 0] = 1

# Overlapping matches along the diagonal: valid at (0,0),(1,1),(2,2); wrap adds (3,3).
PATTERN_HOST_OVERLAP: np.ndarray = np.eye(4, dtype=np.uint8)

# Watermark covers: strictly asymmetric 2x2 blocks vs deliberately symmetric 2x2 blocks.
# Every 2x2 block of GREY_4X4_8BIT has 4 distinct values -> asymmetric under H, V, rot180, T!
WATERMARK_COVER_4X4: np.ndarray = GREY_4X4_8BIT.copy()
WATERMARK_COVER_8X8: np.ndarray = GREY_8X8_8BIT.copy()

# Block (0, 0) is horizontally symmetric ([[10, 10], [40, 40]]);
# block (1, 1) is constant (symmetric under every flip and transpose).
WATERMARK_COVER_SYMMETRIC_4X4: np.ndarray = np.array(
    [
        [10, 10, 50, 90],
        [40, 40, 120, 180],
        [20, 60, 200, 200],
        [80, 140, 200, 200],
    ],
    dtype=np.float64,
) / 255.0

# Canonical geometric encryption key sequence for deterministic round-trip checks.
DEFAULT_GEOM_KEY: Tuple[Tuple, ...] = (
    ("flip_h",),
    ("shift", 1, -2),
    ("rot90", 1),
    ("arnold", 2),
    ("xor", 0xA5),
)
