"""Application wiring and assembly (Task 5.1).

This is the single integration seam of the application. It is the ONE module
allowed to import all three layers at once — the UI views, the application layer
(controller + worker), and the domain services — and connect them together. The
pure view/controller modules stay free of cross-layer imports; every wire lives
here.

What this module does
---------------------
* :func:`build_app` constructs the whole object graph (window, canvas, controls,
  controller, worker, services) and connects:
    - controller *published* signals -> UI render calls;
    - UI *intent* signals -> controller intent methods.
  It returns the wired objects (a :class:`WiredApp`) so tests can drive the graph
  end-to-end without launching an event loop or needing real model weights.
* :func:`main` builds the :class:`QApplication`, attempts to construct the real
  :class:`SegmentationService` from the configured weight paths, and launches the
  window. If the weights / onnxruntime are missing (the normal dev case), the app
  STILL launches with segmentation disabled and a visible error status (Req 2.4).

Status translation & undo routing — the two pieces of cross-layer glue that have
nowhere else to live — are implemented here (see :func:`_panel_status_for` and
:meth:`_Wiring._route_undo`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

from PySide6.QtCore import QObject, Signal

from mosaic_tool import config
from mosaic_tool.app_layer.inference_worker import InferenceWorker
from mosaic_tool.app_layer.session_controller import SessionController, Status
from mosaic_tool.domain.errors import ModelLoadError
from mosaic_tool.domain.image_service import ImageService
from mosaic_tool.domain.mosaic_processor import MosaicProcessor
from mosaic_tool.domain.types import (
    Embedding,
    ImageRGB,
    LowResMask,
    MaskResult,
    PromptLabel,
    PromptPoint,
)
from mosaic_tool.ui.controls_panel import ControlsPanel, PanelStatus
from mosaic_tool.ui.image_canvas import CanvasPoint, ImageCanvas
from mosaic_tool.ui.main_window import MainWindow


class _WorkerLike(Protocol):
    """Duck type of the inference worker the controller/wiring depend on.

    Both the real :class:`InferenceWorker` and test fakes satisfy this, so
    :func:`build_app` can be driven with a synchronous fake worker (no
    onnxruntime, no real weights).
    """

    encode_done: Signal
    predict_done: Signal
    failed: Signal

    def request_encode(self, token: int, image: ImageRGB) -> None:
        ...

    def request_predict(
        self,
        token: int,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> None:
        ...

    def stop(self) -> None:
        ...


@dataclass(frozen=True)
class WiredApp:
    """The fully connected object graph returned by :func:`build_app`.

    Exposed for the entry point (which shows the window and runs the loop) and for
    tests (which drive the controller/UI and assert on the rendered widgets).
    """

    window: MainWindow
    controller: SessionController
    worker: _WorkerLike
    canvas: ImageCanvas
    controls: ControlsPanel
    segmentation_available: bool


def _panel_status_for(status: Status, controller: SessionController) -> PanelStatus:
    """Translate the controller :class:`Status` to a UI :class:`PanelStatus`.

    The controller exposes only three coarse states (``BUSY`` / ``READY`` /
    ``ERROR``). The panel distinguishes loading vs. inference busy states, so we
    refine ``BUSY`` using the controller's readiness: a busy controller that is
    not yet ``ready`` is still computing the image embedding (LOADING); a busy
    controller that is already ``ready`` is running a per-click prediction
    (INFERENCE).

    Mapping:
        * ``BUSY`` + not ready  -> ``LOADING``   (encoding the image embedding)
        * ``BUSY`` + ready      -> ``INFERENCE`` (a prediction is in progress)
        * ``READY``             -> ``READY``
        * ``ERROR``             -> ``ERROR``
    """
    if status is Status.READY:
        return PanelStatus.READY
    if status is Status.ERROR:
        return PanelStatus.ERROR
    # Status.BUSY: distinguish initial encode from a refinement prediction.
    return PanelStatus.INFERENCE if controller.ready else PanelStatus.LOADING


class _Wiring(QObject):
    """Holds the live signal connections between the controller and the UI.

    A small :class:`QObject` is used (rather than free functions) so the bound
    slot closures stay alive for the lifetime of the graph and so the undo-routing
    state lives somewhere coherent. Instances are referenced by :class:`WiredApp`
    via the objects they wire, but a strong reference is also kept on the window
    to guarantee the connections are not garbage-collected.
    """

    def __init__(
        self,
        window: MainWindow,
        controller: SessionController,
        canvas: ImageCanvas,
        controls: ControlsPanel,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._controller = controller
        self._canvas = canvas
        self._controls = controls

        self._connect_controller_to_ui()
        self._connect_ui_to_controller()

    # -- controller published signals -> UI render calls -------------------- #
    def _connect_controller_to_ui(self) -> None:
        self._controller.image_changed.connect(self._on_image_changed)
        self._controller.mask_changed.connect(self._on_mask_changed)
        self._controller.points_changed.connect(self._on_points_changed)
        self._controller.status_changed.connect(self._on_status_changed)
        self._controller.dirty_changed.connect(self._window.set_dirty)
        self._controller.actions_enabled_changed.connect(
            self._on_actions_enabled_changed
        )

    def _on_image_changed(self, display: object) -> None:
        if display is not None:
            self._canvas.set_image(display)  # type: ignore[arg-type]

    def _on_mask_changed(self, mask_result: object) -> None:
        if mask_result is None:
            self._canvas.set_mask(None)
        else:
            # mask_result is a MaskResult; render its boolean mask contour.
            self._canvas.set_mask(mask_result.mask)  # type: ignore[attr-defined]

    def _on_points_changed(self, points: object) -> None:
        canvas_points = [
            CanvasPoint(p.x, p.y, p.label)
            for p in points  # type: ignore[union-attr]
        ]
        self._canvas.set_points(canvas_points)

    def _on_status_changed(self, status: object, message: object) -> None:
        panel_status = _panel_status_for(status, self._controller)  # type: ignore[arg-type]
        self._controls.set_status(panel_status, str(message) if message else "")

    def _on_actions_enabled_changed(self, enabled: bool) -> None:
        # Reflect the gating in the canvas: disable click interaction while no
        # image is loaded or while busy. The canvas stays visible regardless.
        self._canvas.setEnabled(bool(enabled))

    # -- UI intent signals -> controller intent methods --------------------- #
    def _connect_ui_to_controller(self) -> None:
        # Canvas clicks: carry the integer label; convert to PromptLabel.
        self._canvas.point_clicked.connect(self._on_point_clicked)
        # Controls.
        self._controls.block_size_changed.connect(self._controller.set_block_size)
        # Window intents.
        self._window.open_requested.connect(self._controller.open)
        self._window.save_requested.connect(self._controller.save)
        self._window.apply_requested.connect(self._controller.apply_mosaic)
        self._window.clear_requested.connect(self._controller.clear_selection)
        self._window.reset_requested.connect(self._controller.reset)
        self._window.undo_requested.connect(self._route_undo)

    def _on_point_clicked(self, x: float, y: float, label: int) -> None:
        self._controller.add_point(x, y, PromptLabel(label))

    def _route_undo(self) -> None:
        """Route Ctrl+Z: undo the active point if a selection is active, else
        undo the last applied mosaic (design.md UI Layer note, Req 4.6 / 7.1).

        "A selection is active" means there are prompt points or a current mask;
        in that case the undo targets the selection (remove the last point).
        Otherwise it targets the applied-mosaic stack.
        """
        has_selection = bool(self._controller.points) or (
            self._controller.current_mask is not None
        )
        if has_selection:
            self._controller.undo_point()
        else:
            self._controller.undo_mosaic()


def build_app(
    *,
    image_service: Optional[ImageService] = None,
    mosaic_processor: Optional[MosaicProcessor] = None,
    worker: _WorkerLike,
    segmentation_available: bool = True,
) -> WiredApp:
    """Construct and connect the full object graph; return the wired objects.

    All collaborators are injectable so tests can supply a synchronous fake
    worker (and thus need no onnxruntime / real weights). The window is created
    but NOT shown — the caller (:func:`main` or a test) decides whether to show
    it and run the event loop.

    Parameters
    ----------
    image_service:
        The image load/save service. Defaults to a real :class:`ImageService`.
    mosaic_processor:
        The mosaic/composite processor. Defaults to a real
        :class:`MosaicProcessor`.
    worker:
        The inference worker (real :class:`InferenceWorker` or a fake). Required;
        the caller owns its lifecycle (constructing it lets the caller decide how
        to handle a missing segmentation service).
    segmentation_available:
        Whether a usable segmentation service backs ``worker``. When ``False`` the
        controls panel is initialised to an error status so segmentation being
        disabled is visible immediately (Req 2.4).

    Returns
    -------
    WiredApp
        The connected ``window`` / ``controller`` / ``worker`` / ``canvas`` /
        ``controls`` graph.
    """
    image_service = image_service or ImageService()
    mosaic_processor = mosaic_processor or MosaicProcessor()

    window = MainWindow()
    canvas = ImageCanvas()
    controls = ControlsPanel()
    window.set_central_widget(canvas)
    window.set_side_panel(controls)

    controller = SessionController(
        image_service=image_service,
        mosaic_processor=mosaic_processor,
        worker=worker,
        parent=window,
    )

    wiring = _Wiring(window, controller, canvas, controls)
    # Keep a strong reference so the connections survive for the window's life.
    window._wiring = wiring  # type: ignore[attr-defined]

    # Seed initial UI state.
    controls.set_block_size(controller.block_size)
    canvas.setEnabled(False)  # no image loaded yet -> interaction gated off.
    if not segmentation_available:
        controls.set_status(
            PanelStatus.ERROR,
            "Segmentation model unavailable — install SAM ONNX weights to enable "
            "click-to-segment.",
        )

    return WiredApp(
        window=window,
        controller=controller,
        worker=worker,
        canvas=canvas,
        controls=controls,
        segmentation_available=segmentation_available,
    )


class _UnavailableSegmentation:
    """Null segmentation service used when real weights cannot be loaded.

    Every operation raises, so the inference worker surfaces a ``failed`` signal
    which the controller turns into an error status — keeping the app alive with
    segmentation cleanly disabled (Req 2.4) instead of crashing at startup.
    """

    _MSG = (
        "Segmentation model is unavailable (SAM ONNX weights / onnxruntime not "
        "found)."
    )

    def encode(self, image: ImageRGB) -> Embedding:
        raise ModelLoadError(self._MSG)

    def predict(
        self,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> MaskResult:
        raise ModelLoadError(self._MSG)


def _build_segmentation_service() -> tuple[object, bool]:
    """Try to load the real SAM service; fall back to a null one (Req 2.4).

    Returns ``(service, available)`` where ``available`` is ``False`` when the
    weights / onnxruntime are missing and the null service is returned instead.
    """
    try:
        from mosaic_tool.domain.segmentation_service import SegmentationService

        service = SegmentationService(
            config.DEFAULT_ENCODER_PATH, config.DEFAULT_DECODER_PATH
        )
        return service, True
    except ModelLoadError:
        return _UnavailableSegmentation(), False


def main() -> int:
    """Build the :class:`QApplication`, assemble the app, and run it.

    Builds the QApplication, instantiates the domain services, and attempts to
    construct the real segmentation service. If the weights / onnxruntime are
    absent (``ModelLoadError``), the app STILL launches with a null segmentation
    service and a visible error status — the window opens and image loading still
    works; only click-to-segment is disabled (Req 2.4).
    """
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    service, available = _build_segmentation_service()
    worker = InferenceWorker(service)  # type: ignore[arg-type]

    wired = build_app(worker=worker, segmentation_available=available)

    # Clean shutdown: join the worker thread when the app is about to quit.
    app.aboutToQuit.connect(worker.stop)

    wired.window.show()
    return int(app.exec())


__all__ = ["WiredApp", "build_app", "main"]
