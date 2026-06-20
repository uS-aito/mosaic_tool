"""Unit tests for CoordinateMapper (Task 2.1).

Covers the SAM longest-side 1024 resize scaling for non-square images, the
decoder feed array shapes/dtypes, label mapping (POSITIVE->1, NEGATIVE->0), and
``in_bounds`` edge cases (Req 3.5).
"""

from __future__ import annotations

import numpy as np
import pytest

from mosaic_tool.config import SAM_INPUT_SIZE
from mosaic_tool.domain.coordinate_mapper import CoordinateMapper
from mosaic_tool.domain.types import PromptLabel, PromptPoint


def test_resize_scale_uses_longest_side_for_non_square_image() -> None:
    # (H, W) = (500, 1000) -> longest side 1000 -> scale = 1024 / 1000.
    scale = CoordinateMapper.resize_scale((500, 1000))
    assert scale == pytest.approx(SAM_INPUT_SIZE / 1000)


def test_resize_scale_longest_side_when_height_is_larger() -> None:
    # (H, W) = (1000, 500) -> longest side still 1000.
    scale = CoordinateMapper.resize_scale((1000, 500))
    assert scale == pytest.approx(SAM_INPUT_SIZE / 1000)


def test_to_model_space_scales_coordinates_for_non_square_image() -> None:
    image_size = (500, 1000)  # (H, W); scale = 1024 / 1000 = 1.024
    points = [
        PromptPoint(x=100.0, y=200.0, label=PromptLabel.POSITIVE),
        PromptPoint(x=0.0, y=0.0, label=PromptLabel.NEGATIVE),
    ]
    coords, labels = CoordinateMapper.to_model_space(points, image_size)

    scale = SAM_INPUT_SIZE / 1000
    np.testing.assert_allclose(
        coords[0, 0], np.array([100.0 * scale, 200.0 * scale], dtype=np.float32)
    )
    np.testing.assert_allclose(coords[0, 1], np.array([0.0, 0.0], dtype=np.float32))


def test_to_model_space_shapes_and_dtypes() -> None:
    points = [
        PromptPoint(x=10.0, y=20.0, label=PromptLabel.POSITIVE),
        PromptPoint(x=30.0, y=40.0, label=PromptLabel.NEGATIVE),
        PromptPoint(x=50.0, y=60.0, label=PromptLabel.POSITIVE),
    ]
    coords, labels = CoordinateMapper.to_model_space(points, (480, 640))

    assert coords.shape == (1, 3, 2)
    assert labels.shape == (1, 3)
    assert coords.dtype == np.float32
    assert labels.dtype == np.float32


def test_to_model_space_label_mapping() -> None:
    points = [
        PromptPoint(x=1.0, y=1.0, label=PromptLabel.POSITIVE),
        PromptPoint(x=2.0, y=2.0, label=PromptLabel.NEGATIVE),
    ]
    _coords, labels = CoordinateMapper.to_model_space(points, (100, 100))

    assert labels[0, 0] == 1.0  # POSITIVE -> 1.0
    assert labels[0, 1] == 0.0  # NEGATIVE -> 0.0


def test_to_model_space_rejects_empty_points() -> None:
    with pytest.raises(ValueError):
        CoordinateMapper.to_model_space([], (100, 100))


def test_in_bounds_interior_point() -> None:
    # image_size (H, W) = (480, 640)
    assert CoordinateMapper.in_bounds(320.0, 240.0, (480, 640)) is True


def test_in_bounds_top_left_corner_inclusive() -> None:
    assert CoordinateMapper.in_bounds(0.0, 0.0, (480, 640)) is True


def test_in_bounds_right_and_bottom_edges_exclusive() -> None:
    # x == W and y == H are out of range (valid indices are [0, W) / [0, H)).
    assert CoordinateMapper.in_bounds(640.0, 240.0, (480, 640)) is False
    assert CoordinateMapper.in_bounds(320.0, 480.0, (480, 640)) is False


def test_in_bounds_out_of_range_negative_and_beyond() -> None:
    assert CoordinateMapper.in_bounds(-1.0, 100.0, (480, 640)) is False
    assert CoordinateMapper.in_bounds(100.0, -1.0, (480, 640)) is False
    assert CoordinateMapper.in_bounds(1000.0, 1000.0, (480, 640)) is False


def test_coordinate_mapper_imports_no_gui_or_inference() -> None:
    import sys

    import mosaic_tool.domain.coordinate_mapper  # noqa: F401

    mod = sys.modules["mosaic_tool.domain.coordinate_mapper"]
    assert "PySide6" not in vars(mod)
    assert "onnxruntime" not in vars(mod)
