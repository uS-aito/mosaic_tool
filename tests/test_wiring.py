"""Integration tests for the UI <-> controller wiring (Task 5.1).

These exercise the assembled object graph end-to-end with injected fakes so no
onnxruntime / real SAM weights are needed:

* ``AutoWorker`` — a synchronous fake worker that completes encode/predict
  immediately on request (emitting the same signals the real worker would), so a
  click flows all the way to a rendered mask without an event loop.
* ``FakeImageService`` — returns a preset image on ``load`` and records saves.

The real :class:`SessionController`, :class:`ImageCanvas`, :class:`ControlsPanel`,
and :class:`MainWindow` are used so the assertions cover the real wiring.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from mosaic_tool.app.wiring import (
    WiredApp,
    _panel_status_for,
    build_app,
    main,
)
from mosaic_tool.app_layer.session_controller import Status
from mosaic_tool.domain.errors import ModelLoadError
from mosaic_tool.domain.types import (
    Embedding,
    ImageRGB,
    LowResMask,
    MaskBool,
    MaskResult,
    PromptLabel,
    PromptPoint,
)
from mosaic_tool.ui.controls_panel import PanelStatus

pytestmark = pytest.mark.usefixtures("qapp")


# --------------------------------------------------------------------------- #
# Fakes                                                                        #
# --------------------------------------------------------------------------- #
def _image(h: int = 8, w: int = 10) -> ImageRGB:
    return np.ascontiguousarray(
        np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    )


def _embedding() -> Embedding:
    return np.zeros((1, 256, 64, 64), dtype=np.float32)


def _mask(h: int = 8, w: int = 10) -> MaskBool:
    m = np.zeros((h, w), dtype=np.bool_)
    m[2:5, 3:7] = True
    return m


def _mask_result(h: int = 8, w: int = 10) -> MaskResult:
    return MaskResult(
        mask=_mask(h, w),
        low_res_mask=np.zeros((1, 1, 256, 256), dtype=np.float32),
        iou=0.9,
    )


class FakeImageService:
    def __init__(self, image: ImageRGB) -> None:
        self._image = image
        self.save_calls: list[tuple[ImageRGB, str]] = []

    def load(self, path: str) -> ImageRGB:
        return self._image

    def save(self, image: ImageRGB, path: str) -> None:
        self.save_calls.append((image, path))


class AutoWorker(QObject):
    """Synchronous fake worker that completes requests immediately."""

    encode_done = Signal(int, object)
    predict_done = Signal(int, object)
    failed = Signal(int, object)

    def __init__(self, mask_result: Optional[MaskResult] = None) -> None:
        super().__init__()
        self._mask_result = mask_result
        self.encode_count = 0
        self.predict_count = 0
        self.stopped = False

    def request_encode(self, token: int, image: ImageRGB) -> None:
        self.encode_count += 1
        self.encode_done.emit(token, _embedding())

    def request_predict(
        self,
        token: int,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> None:
        self.predict_count += 1
        h, w = image_size
        result = self._mask_result or _mask_result(h, w)
        self.predict_done.emit(token, result)

    def stop(self) -> None:
        self.stopped = True


def _build(image: Optional[ImageRGB] = None) -> tuple[WiredApp, AutoWorker, FakeImageService]:
    img = image if image is not None else _image()
    worker = AutoWorker()
    svc = FakeImageService(img)
    wired = build_app(image_service=svc, worker=worker)  # type: ignore[arg-type]
    return wired, worker, svc


# --------------------------------------------------------------------------- #
# Status translation + undo routing (pure glue)                               #
# --------------------------------------------------------------------------- #
def test_status_mapping(qtbot):
    wired, _worker, _svc = _build()
    ctrl = wired.controller

    # Not ready + busy -> LOADING.
    assert not ctrl.ready
    assert _panel_status_for(Status.BUSY, ctrl) is PanelStatus.LOADING
    assert _panel_status_for(Status.READY, ctrl) is PanelStatus.READY
    assert _panel_status_for(Status.ERROR, ctrl) is PanelStatus.ERROR

    # Once ready, BUSY means a prediction is in flight -> INFERENCE.
    wired.controller.open("img.png")  # encode auto-completes -> ready
    assert ctrl.ready
    assert _panel_status_for(Status.BUSY, ctrl) is PanelStatus.INFERENCE


# --------------------------------------------------------------------------- #
# End-to-end: open -> encode -> ready                                         #
# --------------------------------------------------------------------------- #
def test_open_triggers_encode_and_reaches_ready(qtbot):
    wired, worker, _svc = _build()

    wired.controller.open("img.png")

    assert worker.encode_count == 1
    # Ready status reached the ControlsPanel via the wiring.
    assert wired.controls.status() is PanelStatus.READY
    # Image reached the canvas.
    assert wired.canvas.image_size == (8, 10)
    # Interaction enabled once ready.
    assert wired.canvas.isEnabled()


# --------------------------------------------------------------------------- #
# End-to-end: click -> predict -> mask reaches the canvas                      #
# --------------------------------------------------------------------------- #
def test_canvas_click_routes_to_predict_and_mask_renders(qtbot):
    wired, worker, _svc = _build()
    wired.controller.open("img.png")

    # Simulate a positive canvas click via the canvas signal (label = POSITIVE).
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))

    assert worker.predict_count == 1
    # The point was added through the wiring with the right label.
    assert len(wired.controller.points) == 1
    assert wired.controller.points[0].label is PromptLabel.POSITIVE
    # The predicted mask reached the canvas overlay (set_mask drew a contour).
    assert wired.controller.current_mask is not None
    assert wired.canvas._mask_item is not None


# --------------------------------------------------------------------------- #
# End-to-end: apply -> display updates + mask cleared                          #
# --------------------------------------------------------------------------- #
def test_apply_updates_display_and_clears_mask(qtbot):
    wired, worker, _svc = _build()
    wired.controller.open("img.png")
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    assert wired.canvas._mask_item is not None

    # Apply the mosaic (Space intent).
    wired.window.apply_requested.emit()

    # One mosaic applied; display re-composited (image still on canvas); no
    # re-encode triggered.
    assert len(wired.controller.applied_mosaics) == 1
    assert worker.encode_count == 1
    # Mask overlay cleared after apply.
    assert wired.controller.current_mask is None
    assert wired.canvas._mask_item is None
    # Dirty reflected in the window title.
    assert wired.window.is_dirty()


# --------------------------------------------------------------------------- #
# Undo routing: selection active -> undo_point; else -> undo_mosaic            #
# --------------------------------------------------------------------------- #
def test_undo_routes_to_undo_point_when_selection_active(qtbot):
    wired, worker, _svc = _build()
    wired.controller.open("img.png")
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    assert len(wired.controller.points) == 1
    assert wired.controller.current_mask is not None

    wired.window.undo_requested.emit()

    # Selection was active -> undo removed the point (not a mosaic).
    assert len(wired.controller.points) == 0
    assert len(wired.controller.applied_mosaics) == 0


def test_undo_routes_to_undo_mosaic_when_no_selection(qtbot):
    wired, worker, _svc = _build()
    wired.controller.open("img.png")
    wired.canvas.point_clicked.emit(4.0, 3.0, int(PromptLabel.POSITIVE))
    wired.window.apply_requested.emit()
    # Now no active selection, one applied mosaic.
    assert wired.controller.current_mask is None
    assert not wired.controller.points
    assert len(wired.controller.applied_mosaics) == 1

    wired.window.undo_requested.emit()

    # No selection -> undo popped the applied mosaic.
    assert len(wired.controller.applied_mosaics) == 0


# --------------------------------------------------------------------------- #
# Other intent wiring                                                          #
# --------------------------------------------------------------------------- #
def test_block_size_and_save_wiring(qtbot, tmp_path):
    wired, worker, svc = _build()
    wired.controller.open("img.png")

    wired.controls.block_size_changed.emit(40)
    assert wired.controller.block_size == 40

    out = str(tmp_path / "out.png")
    wired.window.save_requested.emit(out)
    assert svc.save_calls and svc.save_calls[-1][1] == out
    assert not wired.window.is_dirty()


# --------------------------------------------------------------------------- #
# Req 2.4 — app launches with segmentation disabled (ModelLoadError)          #
# --------------------------------------------------------------------------- #
def test_build_app_segmentation_unavailable_shows_error(qtbot):
    worker = AutoWorker()
    wired = build_app(
        image_service=FakeImageService(_image()),  # type: ignore[arg-type]
        worker=worker,
        segmentation_available=False,
    )
    # Window still created; error status visible.
    assert wired.window is not None
    assert wired.controls.status() is PanelStatus.ERROR
    assert not wired.segmentation_available


def test_main_launches_when_model_load_fails(qtbot, monkeypatch):
    """End-to-end Req 2.4: main() builds a window even when weights are missing.

    We stub SegmentationService construction to raise ModelLoadError (the dev-env
    default) and stub the window's show/exec so no real event loop runs.
    """
    import mosaic_tool.app.wiring as wiring_mod

    class _Boom:
        def __init__(self, *a, **k):
            raise ModelLoadError("no weights")

    monkeypatch.setattr(
        "mosaic_tool.domain.segmentation_service.SegmentationService", _Boom
    )

    built: dict[str, WiredApp] = {}
    real_build = wiring_mod.build_app

    def _capture_build(**kwargs):
        wired = real_build(**kwargs)
        built["wired"] = wired
        # Don't actually show the window or run the loop.
        wired.window.show = lambda: None  # type: ignore[method-assign]
        return wired

    monkeypatch.setattr(wiring_mod, "build_app", _capture_build)

    from PySide6.QtWidgets import QApplication

    monkeypatch.setattr(QApplication, "exec", lambda self: 0)

    rc = main()

    assert rc == 0
    wired = built["wired"]
    assert wired.window is not None  # app launched, no crash
    assert wired.segmentation_available is False
    assert wired.controls.status() is PanelStatus.ERROR
    # Worker was stopped on shutdown signal wiring (aboutToQuit not fired here,
    # but the real InferenceWorker was constructed and is joinable).
    wired.worker.stop()
