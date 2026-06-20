"""Unit tests for shared domain types and typed errors (Task 1.2)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from mosaic_tool.domain.errors import (
    ImageDecodeError,
    ImageSaveError,
    ModelLoadError,
    MosaicToolError,
)
from mosaic_tool.domain.types import (
    AppliedMosaic,
    MaskResult,
    PromptLabel,
    PromptPoint,
)


def test_prompt_label_values_match_sam_decoder() -> None:
    # Values are the literal SAM decoder labels and must not change.
    assert PromptLabel.POSITIVE == 1
    assert PromptLabel.NEGATIVE == 0
    assert int(PromptLabel.POSITIVE) == 1
    assert int(PromptLabel.NEGATIVE) == 0


def test_prompt_point_instantiates_and_holds_label() -> None:
    p = PromptPoint(x=10.5, y=20.0, label=PromptLabel.POSITIVE)
    assert p.x == 10.5
    assert p.y == 20.0
    assert p.label is PromptLabel.POSITIVE


def test_mask_result_instantiates() -> None:
    mask = np.zeros((4, 5), dtype=np.bool_)
    low_res = np.zeros((1, 1, 256, 256), dtype=np.float32)
    result = MaskResult(mask=mask, low_res_mask=low_res, iou=0.87)
    assert result.mask.shape == (4, 5)
    assert result.low_res_mask.shape == (1, 1, 256, 256)
    assert result.iou == 0.87


def test_applied_mosaic_instantiates() -> None:
    mask = np.ones((3, 3), dtype=np.bool_)
    applied = AppliedMosaic(mask=mask, block_size=16)
    assert applied.block_size == 16
    assert applied.mask.shape == (3, 3)


@pytest.mark.parametrize(
    ("obj", "field", "value"),
    [
        (PromptPoint(1.0, 2.0, PromptLabel.NEGATIVE), "x", 9.0),
        (
            MaskResult(
                np.zeros((2, 2), dtype=np.bool_),
                np.zeros((1, 1, 256, 256), dtype=np.float32),
                0.5,
            ),
            "iou",
            0.1,
        ),
        (AppliedMosaic(np.zeros((2, 2), dtype=np.bool_), 8), "block_size", 32),
    ],
)
def test_value_objects_are_frozen(obj: object, field: str, value: object) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, field, value)


def test_errors_share_common_base_and_are_raisable() -> None:
    for exc_cls in (ModelLoadError, ImageDecodeError, ImageSaveError):
        assert issubclass(exc_cls, MosaicToolError)
        with pytest.raises(MosaicToolError):
            raise exc_cls("boom")


def test_errors_are_distinct_types() -> None:
    assert not issubclass(ModelLoadError, ImageDecodeError)
    assert not issubclass(ImageDecodeError, ImageSaveError)


def test_domain_layer_imports_no_gui_or_inference() -> None:
    import sys

    # Re-import in isolation should not pull in heavy/forbidden deps via these modules.
    import mosaic_tool.domain.types  # noqa: F401
    import mosaic_tool.domain.errors  # noqa: F401

    # types.py / errors.py themselves must not import PySide6 or onnxruntime.
    for mod_name in ("mosaic_tool.domain.types", "mosaic_tool.domain.errors"):
        mod = sys.modules[mod_name]
        source_globals = vars(mod)
        assert "PySide6" not in source_globals
        assert "onnxruntime" not in source_globals
