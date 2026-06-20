"""Session controller and deferred-compositing state machine (Task 3.2).

The :class:`SessionController` is the single owner of all mutable session state
and the orchestrator between the UI (which emits intents) and the domain
services + inference worker (which do the work). It is a ``QObject`` living on
the UI thread; every state mutation happens here in response to either a UI
intent (a method call) or a worker-completion signal. The worker never mutates
controller state — it only reports results, which the controller applies or
discards.

State owned (single owner; no hidden shared ownership)
------------------------------------------------------
* ``original`` — the immutable loaded image (never mutated for the session).
* ``embedding`` — the cached SAM embedding of ``original``; computed exactly
  ONCE per loaded image and never invalidated by mosaic operations (Req 9.2).
* ``points`` — the ordered list of active prompt clicks.
* ``current_mask`` — the latest predicted :class:`MaskResult`, or ``None``.
* ``applied_mosaics`` — the ordered stack of confirmed mosaics.
* ``dirty`` — whether ``applied_mosaics`` differs from the last-saved snapshot.
* ``ready`` — whether the embedding is computed and segmentation is enabled.
* ``request_token`` — a monotonic counter bumped on every encode/predict
  request; stale predict results (older token) are discarded (Req 9.3).
* ``block_size`` — the clamped block size used by subsequent applies (Req 6.2).

Deferred (non-destructive) compositing
---------------------------------------
Applying a mosaic only appends to ``applied_mosaics`` and re-composites the
*display* image via ``MosaicProcessor.composite(original, applied_mosaics)``;
the original pixels and the cached embedding are untouched, so the next click is
immediately interactive with no re-encode (Req 5.3, 9.2). The flattened image is
produced once at save time by the same ``composite`` code path.

This module is part of the application layer: it MAY import PySide6, the domain
services/types, and the inference worker, but MUST NOT import the UI layer.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional, Protocol

from PySide6.QtCore import QObject, Signal, Slot

from mosaic_tool.config import DEFAULT_BLOCK_SIZE
from mosaic_tool.domain.coordinate_mapper import CoordinateMapper
from mosaic_tool.domain.errors import ImageDecodeError, ImageSaveError
from mosaic_tool.domain.types import (
    AppliedMosaic,
    Embedding,
    ImageRGB,
    LowResMask,
    MaskResult,
    PromptLabel,
    PromptPoint,
)


class Status(str, Enum):
    """The three session status states published via :attr:`status_changed`."""

    BUSY = "busy"
    READY = "ready"
    ERROR = "error"


class _ImageServiceLike(Protocol):
    """Duck type of the injected image service (only what the controller uses)."""

    def load(self, path: str) -> ImageRGB:
        ...

    def save(self, image: ImageRGB, path: str) -> None:
        ...


class _MosaicProcessorLike(Protocol):
    """Duck type of the injected mosaic processor."""

    def clamp_block(self, block_size: int) -> int:
        ...

    def composite(
        self, original: ImageRGB, mosaics: list[AppliedMosaic]
    ) -> ImageRGB:
        ...


class _WorkerLike(Protocol):
    """Duck type of the injected inference worker.

    Tests may substitute a synchronous fake exposing the same signals/methods so
    encode/predict complete immediately and token supersession is deterministic.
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


class SessionController(QObject):
    """Own all session state and orchestrate services + worker (Task 3.2).

    Construct with the domain collaborators and the inference worker injected;
    connect to the published signals; then drive it with the intent methods
    (:meth:`open`, :meth:`add_point`, :meth:`apply_mosaic`, ...). All collaborators
    are injectable so tests run with fakes (no onnxruntime / real models).

    Published signals (Event Contract)
    ----------------------------------
    image_changed(object)
        New display image (``original`` or the re-composited result).
    mask_changed(object)
        The current :class:`MaskResult`, or ``None`` when cleared.
    points_changed(object)
        The current ``list[PromptPoint]`` (a snapshot copy).
    status_changed(object, object)
        ``(Status, message)`` — busy | ready | error plus a human-readable string.
    dirty_changed(bool)
        Whether there are unsaved mosaic changes.
    actions_enabled_changed(bool)
        Whether segmentation / refine / apply actions are enabled (gating).
    """

    image_changed = Signal(object)
    mask_changed = Signal(object)
    points_changed = Signal(object)
    status_changed = Signal(object, object)
    dirty_changed = Signal(bool)
    actions_enabled_changed = Signal(bool)

    def __init__(
        self,
        image_service: _ImageServiceLike,
        mosaic_processor: _MosaicProcessorLike,
        worker: _WorkerLike,
        coordinate_mapper: Optional[CoordinateMapper] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._image_service = image_service
        self._mosaic = mosaic_processor
        self._worker = worker
        self._mapper = coordinate_mapper or CoordinateMapper()

        # --- Session state (single owner) ---------------------------------- #
        self._original: Optional[ImageRGB] = None
        self._embedding: Optional[Embedding] = None
        self._points: list[PromptPoint] = []
        self._current_mask: Optional[MaskResult] = None
        self._applied_mosaics: list[AppliedMosaic] = []
        # The applied-mosaic stack as of the last save (or load). ``dirty`` is
        # True iff ``applied_mosaics`` differs from this snapshot (Req 8.2).
        self._saved_snapshot: list[AppliedMosaic] = []
        self._dirty: bool = False
        self._ready: bool = False
        self._busy: bool = False
        self._block_size: int = self._mosaic.clamp_block(DEFAULT_BLOCK_SIZE)

        # Monotonic request token. Bumped on every encode/predict request.
        self._request_token: int = 0
        # The token of the in-flight encode (tracked separately so a later
        # predict bump does not clobber it). Encode results whose token does not
        # match this are ignored.
        self._encode_token: Optional[int] = None

        # Wire worker results -> controller slots (all run on the UI thread).
        self._worker.encode_done.connect(self._on_encode_done)
        self._worker.predict_done.connect(self._on_predict_done)
        self._worker.failed.connect(self._on_worker_failed)

    # ------------------------------------------------------------------ #
    # Read-only state accessors (handy for the UI and tests).            #
    # ------------------------------------------------------------------ #
    @property
    def original(self) -> Optional[ImageRGB]:
        return self._original

    @property
    def embedding(self) -> Optional[Embedding]:
        return self._embedding

    @property
    def points(self) -> list[PromptPoint]:
        return list(self._points)

    @property
    def current_mask(self) -> Optional[MaskResult]:
        return self._current_mask

    @property
    def applied_mosaics(self) -> list[AppliedMosaic]:
        return list(self._applied_mosaics)

    @property
    def dirty(self) -> bool:
        return self._dirty

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def request_token(self) -> int:
        return self._request_token

    # ------------------------------------------------------------------ #
    # Gating helpers.                                                     #
    # ------------------------------------------------------------------ #
    def _actions_enabled(self) -> bool:
        """Segmentation / refine / apply are enabled with an image, ready, idle.

        Disabled while no image is loaded (Req 1.5) or while busy (Req 2.2).
        """
        return self._original is not None and self._ready and not self._busy

    def _emit_actions_enabled(self) -> None:
        self.actions_enabled_changed.emit(self._actions_enabled())

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._emit_actions_enabled()

    def _set_dirty(self, dirty: bool) -> None:
        if dirty != self._dirty:
            self._dirty = dirty
            self.dirty_changed.emit(dirty)

    def _emit_display(self) -> None:
        """Re-composite the display image and publish it (Req 5.2)."""
        assert self._original is not None
        display = self._mosaic.composite(self._original, self._applied_mosaics)
        self.image_changed.emit(display)

    # ------------------------------------------------------------------ #
    # Intent: open / load an image.                                      #
    # ------------------------------------------------------------------ #
    @Slot(str)
    def open(self, path: str) -> None:
        """Load ``path`` and start the one-and-only encode for it (Req 1.1, 2.1).

        On decode failure the prior state is kept intact and an error status is
        emitted (Req 1.4). On success the session is reset (points / mask /
        applied mosaics cleared), the original is displayed, the UI is marked
        busy, and exactly ONE encode is requested for this image.
        """
        try:
            image = self._image_service.load(path)
        except ImageDecodeError as exc:
            # Keep prior state entirely; just report the error (Req 1.4).
            self.status_changed.emit(Status.ERROR, str(exc))
            return

        # New image -> reset all session state.
        self._original = image
        self._embedding = None
        self._points = []
        self._current_mask = None
        self._applied_mosaics = []
        self._saved_snapshot = []
        self._ready = False
        self._set_dirty(False)

        # Display the original and clear any stale overlay/markers.
        self.image_changed.emit(image)
        self.mask_changed.emit(None)
        self.points_changed.emit([])

        # Mark busy and kick off the single encode for this image.
        self._set_busy(True)
        token = self._next_token()
        self._encode_token = token
        self.status_changed.emit(Status.BUSY, "Computing image embedding…")
        self._worker.request_encode(token, image)

    def _next_token(self) -> int:
        self._request_token += 1
        return self._request_token

    # ------------------------------------------------------------------ #
    # Worker result slots.                                               #
    # ------------------------------------------------------------------ #
    @Slot(int, object)
    def _on_encode_done(self, token: int, embedding: Embedding) -> None:
        """Store the embedding and mark ready (Req 2.3).

        Ignored if the token does not match the in-flight encode (a newer image
        was loaded in the meantime).
        """
        if token != self._encode_token:
            return
        self._embedding = embedding
        self._encode_token = None
        self._ready = True
        self._set_busy(False)
        self.status_changed.emit(Status.READY, "Ready")
        # actions_enabled is re-emitted by _set_busy; emit once more is harmless
        # but unnecessary — _set_busy already published the latest gating value.

    @Slot(int, object)
    def _on_predict_done(self, token: int, mask_result: MaskResult) -> None:
        """Apply a mask result unless its token is superseded (Req 9.3)."""
        if token != self._request_token:
            # Superseded by a newer request — discard (Req 9.3).
            return
        self._current_mask = mask_result
        self.mask_changed.emit(mask_result)

    @Slot(int, object)
    def _on_worker_failed(self, token: int, error: object) -> None:
        """Surface inference failures as an error status.

        An encode failure additionally disables segmentation (Req 2.4): the
        session stays not-ready so actions remain gated off.
        """
        message = str(error) if error is not None else "Inference failed"
        if token == self._encode_token:
            # Encode failed: no embedding, segmentation disabled (Req 2.4).
            self._encode_token = None
            self._ready = False
            self._set_busy(False)
        self.status_changed.emit(Status.ERROR, message)

    # ------------------------------------------------------------------ #
    # Intent: add a prompt point (click).                                #
    # ------------------------------------------------------------------ #
    @Slot(float, float, object)
    def add_point(self, x: float, y: float, label: PromptLabel) -> None:
        """Add a labeled prompt point and request a re-decode (Req 3.1, 4.1, 4.2).

        Ignored when no image is loaded, the model is not ready, or the UI is
        busy (Req 1.5, 2.2). Clicks outside the image bounds are ignored silently
        (Req 3.5). Otherwise the point is appended, the request token is bumped,
        and a decode is requested reusing the prior low-res mask for refinement
        stability.
        """
        if not self._actions_enabled():
            return
        assert self._original is not None and self._embedding is not None

        image_size = (self._original.shape[0], self._original.shape[1])
        if not self._mapper.in_bounds(x, y, image_size):
            return  # Out-of-bounds click ignored silently (Req 3.5).

        self._points.append(PromptPoint(float(x), float(y), label))
        self.points_changed.emit(list(self._points))

        prev_low_res = (
            self._current_mask.low_res_mask
            if self._current_mask is not None
            else None
        )
        token = self._next_token()
        self._worker.request_predict(
            token,
            self._embedding,
            image_size,
            list(self._points),
            prev_low_res,
        )

    # ------------------------------------------------------------------ #
    # Intent: clear the current selection.                               #
    # ------------------------------------------------------------------ #
    @Slot()
    def clear_selection(self) -> None:
        """Drop all prompt points and the current mask (Req 4.5)."""
        if not self._points and self._current_mask is None:
            return
        self._points = []
        self._current_mask = None
        self.points_changed.emit([])
        self.mask_changed.emit(None)

    # ------------------------------------------------------------------ #
    # Intent: undo the most recent prompt point.                         #
    # ------------------------------------------------------------------ #
    @Slot()
    def undo_point(self) -> None:
        """Remove the last point and re-predict from the rest (Req 4.6).

        If points remain, a fresh decode is requested (the token is bumped so any
        in-flight result for the removed point is superseded). If no points
        remain, the current mask is cleared.
        """
        if not self._points:
            return
        self._points.pop()
        self.points_changed.emit(list(self._points))

        if not self._points:
            # No points left -> no mask.
            if self._current_mask is not None:
                self._current_mask = None
                self.mask_changed.emit(None)
            return

        # Re-predict from the remaining points. Reuse the prior low-res mask for
        # refinement stability; bump the token so stale results are discarded.
        if self._original is None or self._embedding is None:
            return
        image_size = (self._original.shape[0], self._original.shape[1])
        prev_low_res = (
            self._current_mask.low_res_mask
            if self._current_mask is not None
            else None
        )
        token = self._next_token()
        self._worker.request_predict(
            token,
            self._embedding,
            image_size,
            list(self._points),
            prev_low_res,
        )

    # ------------------------------------------------------------------ #
    # Intent: apply (confirm) the current mask as a mosaic.              #
    # ------------------------------------------------------------------ #
    @Slot()
    def apply_mosaic(self) -> None:
        """Confirm the current mask as a mosaic (Req 5.1–5.3, 5.5, 9.2).

        No-op when there is no current mask (Req 5.5). Otherwise an
        :class:`AppliedMosaic` (the mask + the clamped block size) is appended to
        the stack, the points/mask are cleared, the session is marked dirty, and
        the display is re-composited. NO encode is requested — the embedding is
        reused for the next selection (Req 5.3, 9.2).
        """
        if self._current_mask is None:
            return  # No mask -> no action (Req 5.5).
        assert self._original is not None

        block = self._mosaic.clamp_block(self._block_size)
        self._applied_mosaics.append(
            AppliedMosaic(self._current_mask.mask, block)
        )

        # Clear the active selection; leave the tool ready for a new one.
        self._points = []
        self._current_mask = None
        self.points_changed.emit([])
        self.mask_changed.emit(None)

        self._refresh_dirty_after_stack_change()
        self._emit_display()

    # ------------------------------------------------------------------ #
    # Intent: undo the most recent applied mosaic.                       #
    # ------------------------------------------------------------------ #
    @Slot()
    def undo_mosaic(self) -> None:
        """Pop the most recent applied mosaic (Req 7.1).

        No-op / stays gated when the stack is empty (Req 7.2). Otherwise the last
        mosaic is removed, the display re-composited, and the dirty flag updated
        (dirty whenever the stack differs from the last-saved snapshot).
        """
        if not self._applied_mosaics:
            return  # Gated when empty (Req 7.2).
        assert self._original is not None
        self._applied_mosaics.pop()
        self._refresh_dirty_after_stack_change()
        self._emit_display()

    # ------------------------------------------------------------------ #
    # Intent: reset to the original image.                               #
    # ------------------------------------------------------------------ #
    @Slot()
    def reset(self) -> None:
        """Clear all applied mosaics and the active selection (Req 7.3)."""
        if self._original is None:
            return
        had_selection = bool(self._points) or self._current_mask is not None
        self._applied_mosaics = []
        self._points = []
        self._current_mask = None
        if had_selection:
            self.points_changed.emit([])
            self.mask_changed.emit(None)
        self._refresh_dirty_after_stack_change()
        self._emit_display()

    def _refresh_dirty_after_stack_change(self) -> None:
        """Update ``dirty`` to reflect the stack vs. the last-saved snapshot.

        ``dirty`` is True iff the applied-mosaic stack differs from the snapshot
        captured at the last save (or load) (Req 8.2). Identity comparison of the
        ``AppliedMosaic`` entries is sufficient: undoing/resetting removes the
        exact objects that were appended, so an unchanged stack compares equal.
        """
        self._set_dirty(self._applied_mosaics != self._saved_snapshot)

    # ------------------------------------------------------------------ #
    # Intent: set the mosaic block size.                                 #
    # ------------------------------------------------------------------ #
    @Slot(int)
    def set_block_size(self, n: int) -> None:
        """Store the clamped block size for subsequent applies (Req 6.2, 6.3)."""
        self._block_size = self._mosaic.clamp_block(n)

    # ------------------------------------------------------------------ #
    # Intent: save the flattened composite.                              #
    # ------------------------------------------------------------------ #
    @Slot(str)
    def save(self, path: str) -> None:
        """Flatten via ``composite`` and write to ``path`` (Req 8.1–8.3).

        On success the session is marked clean. On :class:`ImageSaveError` the
        state is kept entirely in memory and an error status is emitted (Req 8.3).
        """
        if self._original is None:
            return
        image = self._mosaic.composite(self._original, self._applied_mosaics)
        try:
            self._image_service.save(image, path)
        except ImageSaveError as exc:
            # Keep state in memory; just report the error (Req 8.3).
            self.status_changed.emit(Status.ERROR, str(exc))
            return
        # Successful save: this stack is now the saved snapshot.
        self._saved_snapshot = list(self._applied_mosaics)
        self._set_dirty(False)
        self.status_changed.emit(Status.READY, "Saved")


__all__ = ["SessionController", "Status"]
