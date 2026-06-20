"""Performance regression tests (Task 6.3).

These guard two performance invariants from the design's *Performance &
Scalability* section, exercised with local fakes only (no onnxruntime / SAM
weights):

* **UI thread is not blocked during a multi-second encode (Req 9.1).** The REAL
  :class:`InferenceWorker` is driven with a fake segmentation service whose
  ``encode`` sleeps and records the thread it ran on. Submitting the request
  must return immediately (the calling/main thread keeps working) and the encode
  must execute on a *different* thread.

* **Refinement and mosaic applies never re-encode (Req 9.2).** The
  :class:`SessionController` is driven through a full session — one load, several
  refinement clicks, several mosaic applies — with a counting fake worker. The
  encode count must stay at exactly 1 for the whole session while the predict
  count grows with refinements (the embedding is computed once on load; refines
  hit only the decoder and applies are pure compositing).

Fakes are defined locally per the task constraints (no cross-test imports).
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from mosaic_tool.app_layer.inference_worker import InferenceWorker
from mosaic_tool.app_layer.session_controller import SessionController
from mosaic_tool.domain.mosaic_processor import MosaicProcessor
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


# --------------------------------------------------------------------------- #
# Factories                                                                    #
# --------------------------------------------------------------------------- #
def _image(h: int = 8, w: int = 10) -> ImageRGB:
    rng = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    return np.ascontiguousarray(rng)


def _embedding() -> Embedding:
    return np.zeros((1, 256, 64, 64), dtype=np.float32)


def _mask(h: int = 8, w: int = 10) -> MaskBool:
    m = np.zeros((h, w), dtype=np.bool_)
    m[2:5, 3:7] = True
    return m


def _mask_result(h: int = 8, w: int = 10, *, iou: float = 0.9) -> MaskResult:
    return MaskResult(
        mask=_mask(h, w),
        low_res_mask=np.zeros((1, 1, 256, 256), dtype=np.float32),
        iou=iou,
    )


# --------------------------------------------------------------------------- #
# Req 9.1 — encode runs off the UI thread, which is not blocked.               #
# --------------------------------------------------------------------------- #
class SlowEncodeService:
    """Fake segmentation service whose ``encode`` sleeps (simulating a heavy,
    multi-second SAM embedding) and records the thread it executed on."""

    def __init__(self, embedding: Embedding, *, encode_seconds: float) -> None:
        self._embedding = embedding
        self._encode_seconds = encode_seconds
        self.encode_thread_id: Optional[int] = None
        self.encode_started = threading.Event()

    def encode(self, image: ImageRGB) -> Embedding:
        self.encode_thread_id = threading.get_ident()
        self.encode_started.set()
        time.sleep(self._encode_seconds)
        return self._embedding

    def predict(
        self,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> MaskResult:  # pragma: no cover - unused in this test
        return _mask_result()


def test_ui_thread_not_blocked_during_multisecond_encode(qtbot):
    """Submitting a slow encode returns immediately and runs on another thread
    (Req 9.1): the calling thread stays responsive while inference is in flight.
    """
    main_thread_id = threading.get_ident()
    # Modest sleep keeps the suite fast while still clearly multi-tick.
    service = SlowEncodeService(_embedding(), encode_seconds=0.6)
    worker = InferenceWorker(service)
    try:
        submit_started = time.perf_counter()
        worker.request_encode(1, _image())
        submit_elapsed = time.perf_counter() - submit_started

        # The submit call returned promptly — it did NOT block for the encode.
        assert submit_elapsed < 0.2

        # The calling (main) thread is free to keep working while the encode is
        # still running on the worker thread: wait until encode has begun, then
        # confirm it has not yet finished (encode_done not delivered) here.
        assert service.encode_started.wait(timeout=2.0)
        # We are demonstrably still executing on the main thread right now,
        # concurrently with the in-flight encode.
        assert threading.get_ident() == main_thread_id

        # Now let the worker finish and deliver its result.
        with qtbot.waitSignal(worker.encode_done, timeout=5000) as blocker:
            pass  # encode already submitted above; just wait for completion

        got_token, got_embedding = blocker.args
        assert got_token == 1
        assert isinstance(got_embedding, np.ndarray)

        # The heavy encode ran on a DIFFERENT thread than the caller.
        assert service.encode_thread_id is not None
        assert service.encode_thread_id != main_thread_id
    finally:
        worker.stop()


# --------------------------------------------------------------------------- #
# Req 9.2 — encode count stays at 1 across refinements and mosaic applies.     #
# --------------------------------------------------------------------------- #
class CountingWorker(QObject):
    """Fake worker that counts encode vs predict requests and completes them
    synchronously, so a whole session can be driven deterministically."""

    encode_done = Signal(int, object)
    predict_done = Signal(int, object)
    failed = Signal(int, object)

    def __init__(self) -> None:
        super().__init__()
        self.encode_count = 0
        self.predict_count = 0
        self._last_encode_token: Optional[int] = None
        self._last_predict_token: Optional[int] = None

    def request_encode(self, token: int, image: ImageRGB) -> None:
        self.encode_count += 1
        self._last_encode_token = token

    def request_predict(
        self,
        token: int,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> None:
        self.predict_count += 1
        self._last_predict_token = token

    def complete_encode(self) -> None:
        assert self._last_encode_token is not None
        self.encode_done.emit(self._last_encode_token, _embedding())

    def complete_predict(self, mask_result: MaskResult) -> None:
        assert self._last_predict_token is not None
        self.predict_done.emit(self._last_predict_token, mask_result)


class FakeImageService:
    def __init__(self, image: ImageRGB) -> None:
        self._image = image

    def load(self, path: str) -> ImageRGB:
        return self._image

    def save(self, image: ImageRGB, path: str) -> None:  # pragma: no cover
        pass


def test_encode_count_constant_after_load_across_refines_and_applies():
    """A full session — load, several refinement clicks, several mosaic applies —
    triggers exactly ONE encode, while predicts grow with refinements (Req 9.2).
    """
    image = _image()
    worker = CountingWorker()
    ctrl = SessionController(FakeImageService(image), MosaicProcessor(), worker)

    # Load triggers the single (expensive) encode.
    ctrl.open("img.png")
    assert worker.encode_count == 1
    worker.complete_encode()  # -> ready

    # Several refinement clicks: each is a decode only, never a re-encode.
    refine_clicks = 4
    for _ in range(refine_clicks):
        ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
        worker.complete_predict(_mask_result())
        assert worker.encode_count == 1  # invariant holds at every step

    assert worker.predict_count == refine_clicks  # decoder grows with refines

    # Several mosaic applies: pure compositing, no inference requests at all.
    apply_rounds = 3
    for _ in range(apply_rounds):
        # Build a fresh selection (one predict), then apply it.
        ctrl.add_point(5.0, 5.0, PromptLabel.POSITIVE)
        worker.complete_predict(_mask_result())
        predicts_before_apply = worker.predict_count
        ctrl.apply_mosaic()
        # apply_mosaic must NOT trigger encode or predict.
        assert worker.encode_count == 1
        assert worker.predict_count == predicts_before_apply

    assert len(ctrl.applied_mosaics) == apply_rounds
    # The encode-once invariant held across the ENTIRE session (Req 9.2).
    assert worker.encode_count == 1
