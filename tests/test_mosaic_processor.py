"""Unit tests for MosaicProcessor (Task 2.2).

Covers the design's MosaicProcessor service guarantees:
* out-of-mask pixels are bit-identical (Req 5.6),
* block-size clamping at both bounds (Req 6.3),
* empty mask returns the input unchanged,
* ``composite([])`` equals a copy of the original,
* compositing two overlapping mosaics applies them in order,
* inputs are never mutated.
"""

from __future__ import annotations

import numpy as np

from mosaic_tool import config
from mosaic_tool.domain.mosaic_processor import MosaicProcessor
from mosaic_tool.domain.types import AppliedMosaic


def _gradient_image(h: int = 32, w: int = 40) -> np.ndarray:
    """Deterministic, non-uniform RGB image so pixelation is observable."""
    base = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    return base


def test_block_bounds_match_config() -> None:
    assert MosaicProcessor.MIN_BLOCK == config.MIN_BLOCK_SIZE
    assert MosaicProcessor.MAX_BLOCK == config.MAX_BLOCK_SIZE


def test_clamp_block_holds_at_both_bounds() -> None:
    # Below the minimum clamps up to MIN_BLOCK; above the maximum clamps down.
    assert MosaicProcessor.clamp_block(1) == config.MIN_BLOCK_SIZE == 4
    assert MosaicProcessor.clamp_block(999) == config.MAX_BLOCK_SIZE == 128
    # In-range values pass through.
    assert MosaicProcessor.clamp_block(16) == 16


def test_out_of_mask_pixels_are_bit_identical() -> None:
    proc = MosaicProcessor()
    image = _gradient_image()
    mask = np.zeros(image.shape[:2], dtype=np.bool_)
    mask[5:20, 8:25] = True

    out = proc.apply(image, mask, block_size=6)

    # Every pixel where the mask is False must be byte-for-byte unchanged.
    inv = ~mask
    assert np.array_equal(out[inv], image[inv])
    # And the masked region actually changed (sanity: pixelation happened).
    assert not np.array_equal(out[mask], image[mask])


def test_apply_does_not_mutate_inputs() -> None:
    proc = MosaicProcessor()
    image = _gradient_image()
    image_before = image.copy()
    mask = np.zeros(image.shape[:2], dtype=np.bool_)
    mask[2:10, 2:10] = True
    mask_before = mask.copy()

    out = proc.apply(image, mask, block_size=4)

    assert np.array_equal(image, image_before)
    assert np.array_equal(mask, mask_before)
    assert out is not image  # a new array is returned


def test_empty_mask_returns_input_unchanged_copy() -> None:
    proc = MosaicProcessor()
    image = _gradient_image()
    mask = np.zeros(image.shape[:2], dtype=np.bool_)

    out = proc.apply(image, mask, block_size=8)

    assert np.array_equal(out, image)
    assert out is not image  # must be a copy, not the same object


def test_composite_empty_list_equals_copy_of_original() -> None:
    proc = MosaicProcessor()
    image = _gradient_image()

    out = proc.composite(image, [])

    assert np.array_equal(out, image)
    assert out is not image


def test_composite_two_overlapping_mosaics_applies_in_order() -> None:
    proc = MosaicProcessor()
    image = _gradient_image()

    mask_a = np.zeros(image.shape[:2], dtype=np.bool_)
    mask_a[4:24, 4:24] = True
    mask_b = np.zeros(image.shape[:2], dtype=np.bool_)
    mask_b[12:30, 12:30] = True  # overlaps mask_a

    mosaics = [AppliedMosaic(mask_a, 5), AppliedMosaic(mask_b, 9)]
    composited = proc.composite(image, mosaics)

    # The fold must equal applying A then B by hand (order-dependent in overlap).
    expected = proc.apply(proc.apply(image, mask_a, 5), mask_b, 9)
    assert np.array_equal(composited, expected)

    # Order matters: B-then-A differs in the overlap region.
    reversed_order = proc.apply(proc.apply(image, mask_b, 9), mask_a, 5)
    assert not np.array_equal(composited, reversed_order)

    # In the overlap region, the last mosaic (B) governs the result: B is computed
    # over the A-mosaicked base (fold semantics), so the overlap matches the manual
    # A-then-B fold and differs from A applied alone.
    overlap = mask_a & mask_b
    only_a = proc.apply(image, mask_a, 5)
    assert np.array_equal(composited[overlap], expected[overlap])
    assert not np.array_equal(composited[overlap], only_a[overlap])


def test_composite_does_not_mutate_original_or_masks() -> None:
    proc = MosaicProcessor()
    image = _gradient_image()
    image_before = image.copy()
    mask = np.zeros(image.shape[:2], dtype=np.bool_)
    mask[1:15, 1:15] = True
    mask_before = mask.copy()

    proc.composite(image, [AppliedMosaic(mask, 4)])

    assert np.array_equal(image, image_before)
    assert np.array_equal(mask, mask_before)


def test_pixelation_uses_block_grid() -> None:
    # Within a single mosaic block, all pixels should share one source value.
    proc = MosaicProcessor()
    image = _gradient_image(h=16, w=16)
    mask = np.ones(image.shape[:2], dtype=np.bool_)

    out = proc.apply(image, mask, block_size=4)

    # Top-left 4x4 block should be uniform (all equal to the block's source pixel).
    block = out[0:4, 0:4]
    assert np.all(block == block[0, 0])


def test_mask_shape_mismatch_raises() -> None:
    proc = MosaicProcessor()
    image = _gradient_image(h=10, w=10)
    bad_mask = np.zeros((5, 5), dtype=np.bool_)

    try:
        proc.apply(image, bad_mask, block_size=4)
    except ValueError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("expected ValueError for mismatched mask shape")
