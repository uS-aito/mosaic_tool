"""Background inference worker (Task 3.1).

Runs the expensive SAM ``encode`` and the per-click ``predict`` (decode) calls
**off the UI thread** so the interface never freezes during inference (Req 9.1).
Each request carries a monotonic *request token* supplied by the caller; results
are emitted back tagged with that same token, so the controller (Task 3.2) can
drop superseded results by comparing tokens (Req 9.3). The worker itself never
inspects or supersedes tokens — it only echoes them.

Design (see design.md → "InferenceWorker"):

* A dedicated :class:`PySide6.QtCore.QThread` runs a private worker
  :class:`QObject` (``_InferenceTask``) moved onto it. Requests are delivered
  via **queued** signal/slot connections, so each ``encode``/``predict`` runs in
  the worker thread's event loop, serialized FIFO, with no shared mutable state.
* Public results are delivered via Qt signals:
  ``encode_done(token, embedding)``, ``predict_done(token, mask_result)``,
  ``failed(token, error)``. Payloads beyond the integer token are typed
  ``object`` (Qt has no first-class signal type for numpy arrays / dataclasses).
* The worker is stateless beyond the injected ``SegmentationService`` and never
  touches UI objects, keeping the threading seam isolated and testable.

This module is part of the application layer: it MAY import PySide6 and the
domain services, but MUST NOT import the UI layer.
"""

from __future__ import annotations

from typing import Optional, Protocol

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from mosaic_tool.domain.types import (
    Embedding,
    ImageRGB,
    LowResMask,
    MaskResult,
    PromptPoint,
)


class _SegmentationLike(Protocol):
    """Duck type of the injected segmentation service.

    Only the two methods the worker invokes are required, so tests can inject a
    fake with no onnxruntime dependency.
    """

    def encode(self, image: ImageRGB) -> Embedding:
        ...

    def predict(
        self,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> MaskResult:
        ...


class _InferenceTask(QObject):
    """Private QObject living on the worker thread; performs the actual work.

    Its slots are invoked through queued connections from
    :class:`InferenceWorker`, so their bodies execute on the worker thread. It
    re-emits results which :class:`InferenceWorker` forwards to its public
    signals. It owns no state beyond the injected service.
    """

    # token, embedding (object payload carries the numpy embedding)
    encode_done = Signal(int, object)
    # token, MaskResult (object payload carries the dataclass)
    predict_done = Signal(int, object)
    # token, exception
    failed = Signal(int, object)

    def __init__(self, service: _SegmentationLike) -> None:
        super().__init__()
        self._service = service

    @Slot(int, object)
    def encode(self, token: int, image: ImageRGB) -> None:
        """Run ``service.encode`` on the worker thread and emit the result."""
        try:
            embedding = self._service.encode(image)
        except Exception as exc:  # noqa: BLE001 - surfaced via the failed signal
            self.failed.emit(token, exc)
            return
        self.encode_done.emit(token, embedding)

    @Slot(int, object, object, object, object)
    def predict(
        self,
        token: int,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask],
    ) -> None:
        """Run ``service.predict`` on the worker thread and emit the result."""
        try:
            result = self._service.predict(
                embedding, image_size, points, prev_low_res
            )
        except Exception as exc:  # noqa: BLE001 - surfaced via the failed signal
            self.failed.emit(token, exc)
            return
        self.predict_done.emit(token, result)


class InferenceWorker(QObject):
    """Threading seam that runs encode/decode off the UI thread.

    Construct on the UI thread, connect to its signals, then submit requests via
    :meth:`request_encode` / :meth:`request_predict`. Each request is tagged with
    a caller-supplied monotonic ``token`` that is echoed back on the matching
    result signal. Call :meth:`stop` to join the worker thread at shutdown.

    Signals
    -------
    encode_done(int token, object embedding)
        Emitted when an encode request completes successfully.
    predict_done(int token, object mask_result)
        Emitted when a predict request completes successfully.
    failed(int token, object error)
        Emitted when the underlying service raises; carries the exception
        instance instead of crashing the thread.
    """

    encode_done = Signal(int, object)
    predict_done = Signal(int, object)
    failed = Signal(int, object)

    # Internal trigger signals; queued-connected to the task's slots so the
    # task runs on the worker thread regardless of the caller's thread.
    _encode_requested = Signal(int, object)
    _predict_requested = Signal(int, object, object, object, object)

    def __init__(
        self, service: _SegmentationLike, parent: Optional[QObject] = None
    ) -> None:
        super().__init__(parent)
        self._thread = QThread()
        self._thread.setObjectName("InferenceWorker")
        self._task = _InferenceTask(service)
        self._task.moveToThread(self._thread)

        # Trigger -> task slots, forced queued so bodies run on the worker thread.
        self._encode_requested.connect(
            self._task.encode, Qt.ConnectionType.QueuedConnection
        )
        self._predict_requested.connect(
            self._task.predict, Qt.ConnectionType.QueuedConnection
        )

        # Task results -> public signals (re-emitted on whatever thread the task
        # ran; the receiver's connection type governs delivery to the UI).
        self._task.encode_done.connect(self.encode_done)
        self._task.predict_done.connect(self.predict_done)
        self._task.failed.connect(self.failed)

        # Ensure the task is destroyed on the worker thread when it finishes.
        self._thread.finished.connect(self._task.deleteLater)

        self._thread.start()

    def request_encode(self, token: int, image: ImageRGB) -> None:
        """Submit an encode request; result arrives via :attr:`encode_done`.

        Returns immediately — the heavy work runs on the worker thread.
        """
        self._encode_requested.emit(token, image)

    def request_predict(
        self,
        token: int,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> None:
        """Submit a predict (decode) request; result arrives via
        :attr:`predict_done`.

        Returns immediately — the heavy work runs on the worker thread.
        """
        self._predict_requested.emit(
            token, embedding, image_size, points, prev_low_res
        )

    def stop(self) -> None:
        """Quit and join the worker thread (idempotent).

        Lets any in-flight request finish (the thread's event loop exits once it
        returns to idle), then waits for the OS thread to terminate.
        """
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()


__all__ = ["InferenceWorker"]
