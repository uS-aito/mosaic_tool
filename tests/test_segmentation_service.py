"""Unit tests for SegmentationService (Task 2.4).

These tests inject FAKE encoder/decoder sessions (no real onnxruntime) via
``SegmentationService.from_sessions``. A "session" is any object exposing
``run(output_names, input_feed)``. They assert the decoder feed shapes/dtypes,
label mapping, highest-IoU selection, ``prev_low_res`` forwarding, that
``predict`` never re-encodes (Req 9.2), and empty-point rejection.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from mosaic_tool.config import SAM_INPUT_SIZE
from mosaic_tool.domain.coordinate_mapper import CoordinateMapper
from mosaic_tool.domain.segmentation_service import SegmentationService
from mosaic_tool.domain.types import LowResMask, PromptLabel, PromptPoint

_EMBED_SHAPE = (1, 256, 64, 64)
_LOW_RES_SHAPE = (1, 1, 256, 256)


class FakeDecoder:
    """Records the last feed and returns canned masks + IoU scores."""

    def __init__(
        self,
        masks: npt.NDArray[np.float32],
        ious: npt.NDArray[np.float32],
    ) -> None:
        self._masks = masks
        self._ious = ious
        self.last_feed: dict[str, npt.NDArray[np.float32]] | None = None
        self.call_count = 0

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, npt.NDArray[np.float32]],
    ) -> list[npt.NDArray[np.float32]]:
        self.last_feed = input_feed
        self.call_count += 1
        return [self._masks, self._ious]


class ExplodingEncoder:
    """Encoder whose ``run`` raises — proves predict never encodes."""

    def run(self, output_names, input_feed):  # type: ignore[no-untyped-def]
        raise AssertionError("encode must not be called during predict")


def _embedding() -> npt.NDArray[np.float32]:
    return np.zeros(_EMBED_SHAPE, dtype=np.float32)


def _decoder_masks(
    height: int, width: int, ious: list[float]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Build (1, M, H, W) mask logits and (1, M) IoU scores."""
    m = len(ious)
    masks = np.full((1, m, height, width), -1.0, dtype=np.float32)
    iou_arr = np.array([ious], dtype=np.float32)
    return masks, iou_arr


def _service(decoder: FakeDecoder) -> SegmentationService:
    return SegmentationService.from_sessions(ExplodingEncoder(), decoder)


# --------------------------------------------------------------------------- #
# Feed shape / dtype / label assertions                                       #
# --------------------------------------------------------------------------- #
def test_predict_builds_feed_with_correct_keys_shapes_dtypes() -> None:
    height, width = 480, 640
    masks, ious = _decoder_masks(height, width, [0.5, 0.9, 0.7])
    decoder = FakeDecoder(masks, ious)
    service = _service(decoder)

    points = [
        PromptPoint(x=10.0, y=20.0, label=PromptLabel.POSITIVE),
        PromptPoint(x=30.0, y=40.0, label=PromptLabel.NEGATIVE),
    ]
    service.predict(_embedding(), (height, width), points)

    feed = decoder.last_feed
    assert feed is not None
    expected_keys = {
        "image_embeddings",
        "point_coords",
        "point_labels",
        "mask_input",
        "has_mask_input",
        "orig_im_size",
    }
    assert set(feed.keys()) == expected_keys

    assert feed["image_embeddings"].shape == _EMBED_SHAPE
    assert feed["point_coords"].shape == (1, 2, 2)
    assert feed["point_labels"].shape == (1, 2)
    assert feed["mask_input"].shape == _LOW_RES_SHAPE
    assert feed["has_mask_input"].shape == (1,)
    assert feed["orig_im_size"].shape == (2,)

    for key in expected_keys:
        assert feed[key].dtype == np.float32, key

    np.testing.assert_array_equal(
        feed["orig_im_size"], np.array([height, width], dtype=np.float32)
    )


def test_predict_feed_maps_positive_and_negative_labels() -> None:
    masks, ious = _decoder_masks(50, 50, [0.9])
    decoder = FakeDecoder(masks, ious)
    service = _service(decoder)

    points = [
        PromptPoint(x=1.0, y=1.0, label=PromptLabel.POSITIVE),
        PromptPoint(x=2.0, y=2.0, label=PromptLabel.NEGATIVE),
    ]
    service.predict(_embedding(), (50, 50), points)

    labels = decoder.last_feed["point_labels"]
    assert labels[0, 0] == 1.0  # POSITIVE
    assert labels[0, 1] == 0.0  # NEGATIVE


def test_predict_point_coords_match_coordinate_mapper() -> None:
    masks, ious = _decoder_masks(50, 50, [0.9])
    decoder = FakeDecoder(masks, ious)
    service = _service(decoder)

    points = [PromptPoint(x=12.0, y=34.0, label=PromptLabel.POSITIVE)]
    service.predict(_embedding(), (100, 200), points)

    expected_coords, _ = CoordinateMapper.to_model_space(points, (100, 200))
    np.testing.assert_allclose(decoder.last_feed["point_coords"], expected_coords)


# --------------------------------------------------------------------------- #
# Highest-IoU selection + thresholding                                        #
# --------------------------------------------------------------------------- #
def test_predict_selects_highest_iou_mask_thresholded_to_bool() -> None:
    height, width = 8, 6
    # Three candidate masks; index 1 has highest IoU (0.9).
    masks = np.full((1, 3, height, width), -5.0, dtype=np.float32)
    # Distinct positive region only on the best (index 1) mask.
    masks[0, 0, 0, 0] = 9.0  # would be True if mask 0 were selected
    masks[0, 1, 2, 3] = 4.0  # the best mask's positive pixel
    masks[0, 2, 5, 5] = 8.0
    ious = np.array([[0.5, 0.9, 0.7]], dtype=np.float32)
    decoder = FakeDecoder(masks, ious)
    service = _service(decoder)

    points = [PromptPoint(x=1.0, y=1.0, label=PromptLabel.POSITIVE)]
    result = service.predict(_embedding(), (height, width), points)

    assert result.iou == pytest.approx(0.9)
    assert result.mask.dtype == np.bool_
    assert result.mask.shape == (height, width)
    # Only the best mask's positive pixel is True.
    assert result.mask[2, 3]
    assert not result.mask[0, 0]
    assert not result.mask[5, 5]
    assert int(result.mask.sum()) == 1


def test_predict_returns_low_res_mask_of_selected_candidate() -> None:
    height, width = 4, 4
    masks = np.zeros((1, 2, height, width), dtype=np.float32)
    masks[0, 1] = 3.0  # best candidate logits
    ious = np.array([[0.1, 0.8]], dtype=np.float32)
    decoder = FakeDecoder(masks, ious)
    service = _service(decoder)

    points = [PromptPoint(x=0.0, y=0.0, label=PromptLabel.POSITIVE)]
    result = service.predict(_embedding(), (height, width), points)

    assert result.low_res_mask.shape == (1, 1, height, width)
    assert result.low_res_mask.dtype == np.float32
    np.testing.assert_array_equal(result.low_res_mask[0, 0], masks[0, 1])


# --------------------------------------------------------------------------- #
# prev_low_res forwarding / has_mask_input                                     #
# --------------------------------------------------------------------------- #
def test_predict_without_prev_low_res_sets_has_mask_input_zero() -> None:
    masks, ious = _decoder_masks(10, 10, [0.9])
    decoder = FakeDecoder(masks, ious)
    service = _service(decoder)

    service.predict(
        _embedding(),
        (10, 10),
        [PromptPoint(x=1.0, y=1.0, label=PromptLabel.POSITIVE)],
    )

    feed = decoder.last_feed
    assert feed["has_mask_input"][0] == 0.0
    np.testing.assert_array_equal(
        feed["mask_input"], np.zeros(_LOW_RES_SHAPE, dtype=np.float32)
    )


def test_predict_forwards_prev_low_res_as_mask_input() -> None:
    masks, ious = _decoder_masks(10, 10, [0.9])
    decoder = FakeDecoder(masks, ious)
    service = _service(decoder)

    prev: LowResMask = np.full(_LOW_RES_SHAPE, 0.42, dtype=np.float32)
    service.predict(
        _embedding(),
        (10, 10),
        [PromptPoint(x=1.0, y=1.0, label=PromptLabel.POSITIVE)],
        prev_low_res=prev,
    )

    feed = decoder.last_feed
    assert feed["has_mask_input"][0] == 1.0
    assert feed["mask_input"].shape == _LOW_RES_SHAPE
    np.testing.assert_array_equal(feed["mask_input"], prev)


# --------------------------------------------------------------------------- #
# predict reuses embedding (never encodes) — Req 9.2                           #
# --------------------------------------------------------------------------- #
def test_predict_does_not_call_encode() -> None:
    masks, ious = _decoder_masks(10, 10, [0.9])
    decoder = FakeDecoder(masks, ious)
    # ExplodingEncoder.run raises if encode is triggered.
    service = SegmentationService.from_sessions(ExplodingEncoder(), decoder)

    # Should not raise: predict must reuse the passed embedding.
    service.predict(
        _embedding(),
        (10, 10),
        [PromptPoint(x=1.0, y=1.0, label=PromptLabel.POSITIVE)],
    )
    assert decoder.call_count == 1


# --------------------------------------------------------------------------- #
# Validation                                                                  #
# --------------------------------------------------------------------------- #
def test_predict_rejects_empty_points() -> None:
    masks, ious = _decoder_masks(10, 10, [0.9])
    service = _service(FakeDecoder(masks, ious))
    with pytest.raises(ValueError):
        service.predict(_embedding(), (10, 10), [])


def test_predict_rejects_wrong_embedding_shape() -> None:
    masks, ious = _decoder_masks(10, 10, [0.9])
    service = _service(FakeDecoder(masks, ious))
    bad = np.zeros((1, 256, 32, 32), dtype=np.float32)
    with pytest.raises(ValueError):
        service.predict(
            bad, (10, 10), [PromptPoint(x=1.0, y=1.0, label=PromptLabel.POSITIVE)]
        )


# --------------------------------------------------------------------------- #
# Encode (with a fake encoder)                                                 #
# --------------------------------------------------------------------------- #
def test_encode_runs_encoder_and_returns_embedding() -> None:
    class FakeEncoder:
        def __init__(self) -> None:
            self.last_feed: dict[str, npt.NDArray[np.float32]] | None = None

        def run(self, output_names, input_feed):  # type: ignore[no-untyped-def]
            self.last_feed = input_feed
            return [np.ones(_EMBED_SHAPE, dtype=np.float32)]

    encoder = FakeEncoder()
    service = SegmentationService.from_sessions(encoder, FakeDecoder(*_decoder_masks(4, 4, [0.9])))

    image = np.zeros((300, 200, 3), dtype=np.uint8)
    embedding = service.encode(image)

    assert embedding.shape == _EMBED_SHAPE
    assert embedding.dtype == np.float32
    # The encoder feed is the padded square SAM canvas in NCHW.
    blob = encoder.last_feed["images"]
    assert blob.shape == (1, 3, SAM_INPUT_SIZE, SAM_INPUT_SIZE)
    assert blob.dtype == np.float32


# --------------------------------------------------------------------------- #
# Import hygiene: module loads without onnxruntime / PySide6                   #
# --------------------------------------------------------------------------- #
def test_module_imports_without_onnxruntime_or_gui() -> None:
    import sys

    import mosaic_tool.domain.segmentation_service as seg  # noqa: F401

    mod = sys.modules["mosaic_tool.domain.segmentation_service"]
    assert "onnxruntime" not in vars(mod)
    assert "PySide6" not in vars(mod)
