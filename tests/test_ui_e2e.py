"""End-to-end UI tests driving the fully wired application graph (Task 6.2).

These exercise the real :class:`MainWindow`, :class:`ImageCanvas`,
:class:`ControlsPanel`, and :class:`SessionController` assembled by
``mosaic_tool.app.wiring.build_app`` — only the inference *worker* and the image
*service* are faked, so no onnxruntime / real SAM weights are required.

The fake worker completes encode/predict **synchronously** with canned numpy
masks (mirroring the ``AutoWorker`` style from ``test_wiring.py`` and the
``ManualWorker`` style from ``test_session_controller.py``). Assertions inspect
controller state plus the canvas scene items (counting ``QGraphicsEllipseItem``
markers and the ``QGraphicsPathItem`` contour) rather than peeking at pixels.

Requirement coverage:
    * Req 3.3, 4.3 — positive click -> green marker + mask contour overlay.
    * Req 4.2, 4.4 — negative (right) click -> distinct red marker + refined mask.
    * Req 5.1, 5.3 — apply/confirm composites a mosaic and clears the overlay.
    * Req 7.1      — undo (no active selection) reverts the last applied mosaic.
    * Req 1.5, 2.2 — interaction gated before load and while busy (encoding).
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsPathItem

from mosaic_tool.app.wiring import WiredApp, build_app
from mosaic_tool.config import DEFAULT_OVERLAY_COLORS
from mosaic_tool.domain.types import (
    Embedding,
    ImageRGB,
    LowResMask,
    MaskBool,
    MaskResult,
    PromptLabel,
    PromptPoint,
)

pytestmark = pytest.mark.usefixtures("qapp")

IMG_H, IMG_W = 8, 10


# --------------------------------------------------------------------------- #
# Factories                                                                    #
# --------------------------------------------------------------------------- #
def _image(h: int = IMG_H, w: int = IMG_W) -> ImageRGB:
    return np.ascontiguousarray(
        np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    )


def _embedding() -> Embedding:
    return np.zeros((1, 256, 64, 64), dtype=np.float32)


def _mask(rows: slice, cols: slice, h: int = IMG_H, w: int = IMG_W) -> MaskBool:
    m = np.zeros((h, w), dtype=np.bool_)
    m[rows, cols] = True
    return m


def _mask_result(mask: MaskBool, *, iou: float = 0.9) -> MaskResult:
    return MaskResult(
        mask=mask,
        low_res_mask=np.zeros((1, 1, 256, 256), dtype=np.float32),
        iou=iou,
    )


# A "big" mask and a strictly-smaller "refined" mask (subset of the big one).
_BIG_MASK = _mask(slice(2, 6), slice(3, 8))   # 4 x 5 = 20 true cells
_SMALL_MASK = _mask(slice(2, 4), slice(3, 6))  # 2 x 3 =  6 true cells


# --------------------------------------------------------------------------- #
# Fakes                                                                        #
# --------------------------------------------------------------------------- #
class FakeImageService:
    def __init__(self, image: ImageRGB) -> None:
        self._image = image
        self.save_calls: list[tuple[ImageRGB, str]] = []

    def load(self, path: str) -> ImageRGB:
        return self._image

    def save(self, image: ImageRGB, path: str) -> None:
        self.save_calls.append((image, path))


class ProgrammableWorker(QObject):
    """Synchronous fake worker.

    * ``request_encode`` completes immediately *iff* ``auto_encode`` is True; when
      False it merely records the request so a test can observe the busy/encoding
      state, then call :meth:`complete_encode` to release it.
    * ``request_predict`` always completes immediately, returning the next mask
      from ``mask_queue`` (or a default big mask once the queue is drained), so a
      click flows all the way to a rendered contour without an event loop.
    """

    encode_done = Signal(int, object)
    predict_done = Signal(int, object)
    failed = Signal(int, object)

    def __init__(self, *, auto_encode: bool = True) -> None:
        super().__init__()
        self.auto_encode = auto_encode
        self.mask_queue: deque[MaskBool] = deque()
        self.encode_count = 0
        self.predict_count = 0
        self.stopped = False
        self._encode_requests: list[int] = []

    def queue_masks(self, *masks: MaskBool) -> None:
        self.mask_queue.extend(masks)

    def request_encode(self, token: int, image: ImageRGB) -> None:
        self.encode_count += 1
        self._encode_requests.append(token)
        if self.auto_encode:
            self.encode_done.emit(token, _embedding())

    def complete_encode(self, token: Optional[int] = None) -> None:
        tok = token if token is not None else self._encode_requests[-1]
        self.encode_done.emit(tok, _embedding())

    def request_predict(
        self,
        token: int,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> None:
        self.predict_count += 1
        mask = self.mask_queue.popleft() if self.mask_queue else _BIG_MASK
        self.predict_done.emit(token, _mask_result(mask))

    def stop(self) -> None:
        self.stopped = True


def _build(
    *, auto_encode: bool = True
) -> tuple[WiredApp, ProgrammableWorker, FakeImageService]:
    worker = ProgrammableWorker(auto_encode=auto_encode)
    svc = FakeImageService(_image())
    wired = build_app(image_service=svc, worker=worker)  # type: ignore[arg-type]
    return wired, worker, svc


# --------------------------------------------------------------------------- #
# Scene-item helpers                                                           #
# --------------------------------------------------------------------------- #
def _markers(canvas) -> list[QGraphicsEllipseItem]:
    return [
        it
        for it in canvas.scene().items()
        if isinstance(it, QGraphicsEllipseItem)
    ]


def _contours(canvas) -> list[QGraphicsPathItem]:
    return [
        it
        for it in canvas.scene().items()
        if isinstance(it, QGraphicsPathItem)
    ]


def _marker_colors(canvas) -> set[tuple[int, int, int, int]]:
    return {m.brush().color().getRgb() for m in _markers(canvas)}


# --------------------------------------------------------------------------- #
# 1. Left-click -> green positive marker + mask contour overlay (Req 3.3, 4.3) #
# --------------------------------------------------------------------------- #
def test_positive_click_renders_marker_and_contour(qtbot):
    wired, worker, _svc = _build()
    worker.queue_masks(_BIG_MASK)
    wired.controller.open("img.png")  # encode auto-completes -> ready
    assert wired.controller.ready

    captured: list = []
    wired.controller.points_changed.connect(captured.append)

    # Simulate a LEFT/positive click inside the image.
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))

    # A predict ran and a positive CanvasPoint was published.
    assert worker.predict_count == 1
    assert len(wired.controller.points) == 1
    assert wired.controller.points[0].label is PromptLabel.POSITIVE
    assert captured and captured[-1][0].label is PromptLabel.POSITIVE

    # Canvas shows exactly one marker (green) and one mask contour.
    markers = _markers(wired.canvas)
    assert len(markers) == 1
    assert DEFAULT_OVERLAY_COLORS.positive_marker in _marker_colors(wired.canvas)
    contours = _contours(wired.canvas)
    assert len(contours) == 1
    assert not contours[0].path().isEmpty()
    assert wired.controller.current_mask is not None


# --------------------------------------------------------------------------- #
# 2. Right-click -> distinct red marker + refined/shrunk mask (Req 4.2, 4.4)  #
# --------------------------------------------------------------------------- #
def test_negative_click_adds_red_marker_and_shrinks_mask(qtbot):
    wired, worker, _svc = _build()
    # First predict returns the big mask, the refinement returns a smaller one.
    worker.queue_masks(_BIG_MASK, _SMALL_MASK)
    wired.controller.open("img.png")

    # Positive click establishes the initial (big) selection.
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    big = wired.controller.current_mask
    assert big is not None
    big_area = int(big.mask.sum())
    assert len(_markers(wired.canvas)) == 1

    # Right-click (negative) refines the selection -> smaller mask.
    wired.canvas.point_clicked.emit(7.0, 1.0, int(PromptLabel.NEGATIVE))

    assert worker.predict_count == 2
    # Two markers now exist, one positive (green) + one negative (red, distinct).
    markers = _markers(wired.canvas)
    assert len(markers) == 2
    colors = _marker_colors(wired.canvas)
    assert DEFAULT_OVERLAY_COLORS.positive_marker in colors
    assert DEFAULT_OVERLAY_COLORS.negative_marker in colors
    assert (
        DEFAULT_OVERLAY_COLORS.positive_marker
        != DEFAULT_OVERLAY_COLORS.negative_marker
    )

    # The mask updated and shrank.
    refined = wired.controller.current_mask
    assert refined is not None
    assert int(refined.mask.sum()) < big_area
    # Contour overlay still present (re-drawn for the smaller mask).
    assert len(_contours(wired.canvas)) == 1


# --------------------------------------------------------------------------- #
# 3. Confirm/apply composites a mosaic and clears the overlay (Req 5.1, 5.3)   #
# --------------------------------------------------------------------------- #
def test_apply_applies_mosaic_and_clears_overlay(qtbot):
    wired, worker, _svc = _build()
    worker.queue_masks(_BIG_MASK)
    wired.controller.open("img.png")

    displays: list = []
    wired.controller.image_changed.connect(displays.append)

    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    assert len(_markers(wired.canvas)) == 1
    assert len(_contours(wired.canvas)) == 1

    # Confirm/apply (Space intent on the window).
    wired.window.apply_requested.emit()

    # A mosaic was applied and the overlay (marker + contour) is cleared.
    assert len(wired.controller.applied_mosaics) == 1
    assert wired.controller.current_mask is None
    assert not wired.controller.points
    assert _markers(wired.canvas) == []
    assert _contours(wired.canvas) == []

    # The displayed image changed from the original (mosaic composited in).
    assert displays, "apply should re-emit the composited display image"
    assert not np.array_equal(displays[-1], _image())
    assert wired.window.is_dirty()


# --------------------------------------------------------------------------- #
# 4. Undo (no active selection) reverts the last applied mosaic (Req 7.1)      #
# --------------------------------------------------------------------------- #
def test_undo_reverts_last_mosaic(qtbot):
    wired, worker, _svc = _build()
    worker.queue_masks(_BIG_MASK)
    wired.controller.open("img.png")
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    wired.window.apply_requested.emit()
    assert len(wired.controller.applied_mosaics) == 1
    # No active selection remains after apply.
    assert not wired.controller.points
    assert wired.controller.current_mask is None

    displays: list = []
    wired.controller.image_changed.connect(displays.append)

    # Undo with no active selection -> the wiring routes to undo_mosaic.
    wired.window.undo_requested.emit()

    assert len(wired.controller.applied_mosaics) == 0
    # Display reverted to the original image (no mosaics left).
    assert displays, "undo should re-emit the (reverted) display image"
    np.testing.assert_array_equal(displays[-1], _image())
    assert not wired.window.is_dirty()


# --------------------------------------------------------------------------- #
# 5. Interaction gated before load and while busy (Req 1.5, 2.2)               #
# --------------------------------------------------------------------------- #
def test_interaction_gated_before_load(qtbot):
    wired, worker, _svc = _build()

    # Before any open: canvas interaction is disabled and clicks are no-ops.
    assert not wired.canvas.isEnabled()
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    assert worker.predict_count == 0
    assert wired.controller.points == []


def test_interaction_gated_while_encoding_busy(qtbot):
    # auto_encode=False so the encode stays in-flight (busy) until released.
    wired, worker, _svc = _build(auto_encode=False)

    wired.controller.open("img.png")  # encode requested, NOT completed -> busy
    assert worker.encode_count == 1
    assert wired.controller.busy is True
    assert wired.controller.ready is False
    # Interaction is gated while busy: canvas disabled + add_point is a no-op.
    assert not wired.canvas.isEnabled()
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    assert worker.predict_count == 0
    assert wired.controller.points == []

    # Releasing the encode makes the controller ready and re-enables interaction.
    worker.queue_masks(_BIG_MASK)
    worker.complete_encode()
    assert wired.controller.ready is True
    assert wired.canvas.isEnabled()
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    assert worker.predict_count == 1
    assert len(wired.controller.points) == 1
