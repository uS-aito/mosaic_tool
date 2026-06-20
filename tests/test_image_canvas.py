"""pytest-qt tests for ImageCanvas (Task 4.1).

These run headless. We force the offscreen Qt platform at import time so the
suite needs no display server, then exercise the public render API and the
click/zoom/pan behavior.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
)

from mosaic_tool.config import DEFAULT_OVERLAY_COLORS
from mosaic_tool.domain.types import PromptLabel
from mosaic_tool.ui.image_canvas import CanvasPoint, ImageCanvas


IMG_H, IMG_W = 60, 80


def _make_image() -> np.ndarray:
    """A distinctive (H, W, 3) RGB uint8 gradient image."""
    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    img[..., 0] = np.linspace(0, 255, IMG_W, dtype=np.uint8)[None, :]
    img[..., 1] = np.linspace(0, 255, IMG_H, dtype=np.uint8)[:, None]
    img[..., 2] = 123
    return img


@pytest.fixture()
def canvas(qtbot):
    widget = ImageCanvas()
    qtbot.addWidget(widget)
    widget.resize(400, 300)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _pixmap_item(canvas: ImageCanvas) -> QGraphicsPixmapItem:
    items = [
        it
        for it in canvas.scene().items()
        if isinstance(it, QGraphicsPixmapItem)
    ]
    assert len(items) == 1
    return items[0]


def _click_at_scene(canvas: ImageCanvas, sx: float, sy: float, button) -> None:
    """Synthesize a mouse press at image/scene coords (sx, sy)."""
    view_point: QPoint = canvas.mapFromScene(QPointF(sx, sy))
    event = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(view_point),
        button,
        button,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(event)


# --------------------------------------------------------------------------- #
# set_image                                                                   #
# --------------------------------------------------------------------------- #


def test_set_image_displays_pixmap_with_right_dimensions(canvas):
    img = _make_image()
    canvas.set_image(img)

    item = _pixmap_item(canvas)
    pm = item.pixmap()
    assert pm.width() == IMG_W
    assert pm.height() == IMG_H

    rect = canvas.scene().sceneRect()
    assert rect.width() == IMG_W
    assert rect.height() == IMG_H
    assert canvas.image_size == (IMG_H, IMG_W)


def test_set_image_preserves_input_array(canvas):
    img = _make_image()
    original = img.copy()
    canvas.set_image(img)
    # The numpy array must be untouched (copied into the QImage).
    assert np.array_equal(img, original)


# --------------------------------------------------------------------------- #
# clicks                                                                       #
# --------------------------------------------------------------------------- #


def test_left_click_emits_positive_with_image_coords(canvas, qtbot):
    canvas.set_image(_make_image())
    target_x, target_y = 40.0, 30.0

    with qtbot.waitSignal(canvas.point_clicked, timeout=1000) as blocker:
        _click_at_scene(canvas, target_x, target_y, Qt.MouseButton.LeftButton)

    x, y, label = blocker.args
    assert label == int(PromptLabel.POSITIVE)
    assert x == pytest.approx(target_x, abs=1.5)
    assert y == pytest.approx(target_y, abs=1.5)


def test_right_click_emits_negative(canvas, qtbot):
    canvas.set_image(_make_image())
    target_x, target_y = 10.0, 12.0

    with qtbot.waitSignal(canvas.point_clicked, timeout=1000) as blocker:
        _click_at_scene(canvas, target_x, target_y, Qt.MouseButton.RightButton)

    x, y, label = blocker.args
    assert label == int(PromptLabel.NEGATIVE)
    assert x == pytest.approx(target_x, abs=1.5)
    assert y == pytest.approx(target_y, abs=1.5)


def test_separate_positive_negative_signals(canvas, qtbot):
    canvas.set_image(_make_image())
    with qtbot.waitSignal(canvas.positive_point_clicked, timeout=1000):
        _click_at_scene(canvas, 20.0, 20.0, Qt.MouseButton.LeftButton)
    with qtbot.waitSignal(canvas.negative_point_clicked, timeout=1000):
        _click_at_scene(canvas, 20.0, 20.0, Qt.MouseButton.RightButton)


def test_click_outside_image_emits_nothing(canvas, qtbot):
    canvas.set_image(_make_image())

    received: list = []
    canvas.point_clicked.connect(lambda *a: received.append(a))

    # A point well outside the image bounds in scene space.
    _click_at_scene(canvas, float(IMG_W + 50), float(IMG_H + 50), Qt.MouseButton.LeftButton)
    _click_at_scene(canvas, -25.0, -25.0, Qt.MouseButton.RightButton)

    qtbot.wait(50)
    assert received == []


def test_click_with_no_image_emits_nothing(canvas, qtbot):
    received: list = []
    canvas.point_clicked.connect(lambda *a: received.append(a))
    _click_at_scene(canvas, 5.0, 5.0, Qt.MouseButton.LeftButton)
    qtbot.wait(50)
    assert received == []


# --------------------------------------------------------------------------- #
# markers                                                                      #
# --------------------------------------------------------------------------- #


def _marker_items(canvas: ImageCanvas) -> list[QGraphicsEllipseItem]:
    return [
        it
        for it in canvas.scene().items()
        if isinstance(it, QGraphicsEllipseItem)
    ]


def test_set_points_adds_markers_in_distinct_colors(canvas):
    canvas.set_image(_make_image())
    points = [
        CanvasPoint(10.0, 10.0, PromptLabel.POSITIVE),
        CanvasPoint(20.0, 20.0, PromptLabel.NEGATIVE),
        CanvasPoint(30.0, 30.0, PromptLabel.POSITIVE),
    ]
    canvas.set_points(points)

    markers = _marker_items(canvas)
    assert len(markers) == 3

    brush_colors = {m.brush().color().getRgb() for m in markers}
    pos = DEFAULT_OVERLAY_COLORS.positive_marker
    neg = DEFAULT_OVERLAY_COLORS.negative_marker
    assert pos in brush_colors
    assert neg in brush_colors
    assert pos != neg


def test_set_points_replaces_previous(canvas):
    canvas.set_image(_make_image())
    canvas.set_points([CanvasPoint(10.0, 10.0, PromptLabel.POSITIVE)])
    assert len(_marker_items(canvas)) == 1
    canvas.set_points([])
    assert len(_marker_items(canvas)) == 0


# --------------------------------------------------------------------------- #
# mask                                                                         #
# --------------------------------------------------------------------------- #


def _path_items(canvas: ImageCanvas) -> list[QGraphicsPathItem]:
    return [
        it
        for it in canvas.scene().items()
        if isinstance(it, QGraphicsPathItem)
    ]


def test_set_mask_draws_outline_then_none_clears(canvas):
    canvas.set_image(_make_image())
    mask = np.zeros((IMG_H, IMG_W), dtype=bool)
    mask[20:40, 30:60] = True

    canvas.set_mask(mask)
    paths = _path_items(canvas)
    assert len(paths) == 1
    item = paths[0]
    # Contour is drawn as an outline (pink pen), not filled.
    assert item.brush().style() == Qt.BrushStyle.NoBrush
    assert item.pen().color().getRgb() == DEFAULT_OVERLAY_COLORS.mask_contour
    assert not item.path().isEmpty()

    canvas.set_mask(None)
    assert len(_path_items(canvas)) == 0


def test_set_mask_empty_mask_draws_nothing(canvas):
    canvas.set_image(_make_image())
    canvas.set_mask(np.zeros((IMG_H, IMG_W), dtype=bool))
    assert len(_path_items(canvas)) == 0


# --------------------------------------------------------------------------- #
# zoom / pan do not mutate the image array                                     #
# --------------------------------------------------------------------------- #


def test_zoom_does_not_alter_input_array(canvas, qtbot):
    from PySide6.QtGui import QWheelEvent

    img = _make_image()
    original = img.copy()
    canvas.set_image(img)

    before = canvas.transform().m11()
    wheel = QWheelEvent(
        QPointF(200, 150),
        QPointF(200, 150),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    canvas.wheelEvent(wheel)
    after = canvas.transform().m11()

    assert after > before  # view transform changed (zoom in)
    assert np.array_equal(img, original)  # image data untouched


def test_pan_does_not_alter_input_array(canvas):
    img = _make_image()
    original = img.copy()
    canvas.set_image(img)

    # Simulate a middle-button drag (pan).
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(100, 80),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(press)
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(140, 110),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mouseReleaseEvent(release)

    assert np.array_equal(img, original)
