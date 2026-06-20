"""pytest-qt tests for InferenceWorker (Task 3.1).

A FAKE segmentation service (duck-typed: ``encode`` + ``predict``) is injected so
the tests need no onnxruntime. Assertions cover:

* an encode request emits ``encode_done`` with the SAME token + the fake
  embedding;
* a predict request emits ``predict_done`` with the same token + the fake mask
  result;
* the heavy work runs OFF the calling/main thread (the fake records the thread id
  it ran on, which must differ from the test thread's);
* an exception in the service surfaces via ``failed(token, error)`` rather than
  crashing the worker thread;
* the worker stops cleanly.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np
import pytest

from mosaic_tool.app_layer.inference_worker import InferenceWorker
from mosaic_tool.domain.types import (
    Embedding,
    ImageRGB,
    LowResMask,
    MaskResult,
    PromptLabel,
    PromptPoint,
)


class FakeSegmentationService:
    """Duck-typed stand-in recording the thread it executed on."""

    def __init__(
        self,
        embedding: Embedding,
        mask_result: MaskResult,
        *,
        raise_on_encode: Optional[Exception] = None,
        raise_on_predict: Optional[Exception] = None,
    ) -> None:
        self._embedding = embedding
        self._mask_result = mask_result
        self._raise_on_encode = raise_on_encode
        self._raise_on_predict = raise_on_predict
        self.encode_calls = 0
        self.predict_calls = 0
        self.encode_thread_id: Optional[int] = None
        self.predict_thread_id: Optional[int] = None

    def encode(self, image: ImageRGB) -> Embedding:
        self.encode_calls += 1
        self.encode_thread_id = threading.get_ident()
        if self._raise_on_encode is not None:
            raise self._raise_on_encode
        return self._embedding

    def predict(
        self,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> MaskResult:
        self.predict_calls += 1
        self.predict_thread_id = threading.get_ident()
        if self._raise_on_predict is not None:
            raise self._raise_on_predict
        return self._mask_result


def _embedding() -> Embedding:
    return np.zeros((1, 256, 64, 64), dtype=np.float32)


def _mask_result() -> MaskResult:
    return MaskResult(
        mask=np.ones((4, 6), dtype=np.bool_),
        low_res_mask=np.zeros((1, 1, 256, 256), dtype=np.float32),
        iou=0.9,
    )


def _image() -> ImageRGB:
    return np.zeros((4, 6, 3), dtype=np.uint8)


@pytest.fixture
def worker(qtbot):
    """Provide an InferenceWorker wired to a default fake service."""
    service = FakeSegmentationService(_embedding(), _mask_result())
    w = InferenceWorker(service)
    w.service = service  # type: ignore[attr-defined]  # convenience handle
    yield w
    w.stop()


def test_encode_emits_done_with_same_token_and_embedding(qtbot, worker):
    token = 7
    with qtbot.waitSignal(worker.encode_done, timeout=5000) as blocker:
        worker.request_encode(token, _image())

    got_token, got_embedding = blocker.args
    assert got_token == token
    assert isinstance(got_embedding, np.ndarray)
    np.testing.assert_array_equal(got_embedding, worker.service._embedding)
    assert worker.service.encode_calls == 1


def test_predict_emits_done_with_same_token_and_result(qtbot, worker):
    token = 42
    points = [PromptPoint(1.0, 2.0, PromptLabel.POSITIVE)]
    with qtbot.waitSignal(worker.predict_done, timeout=5000) as blocker:
        worker.request_predict(token, _embedding(), (4, 6), points, None)

    got_token, got_result = blocker.args
    assert got_token == token
    assert isinstance(got_result, MaskResult)
    assert got_result is worker.service._mask_result
    assert worker.service.predict_calls == 1


def test_encode_runs_off_the_calling_thread(qtbot, worker):
    main_thread_id = threading.get_ident()
    with qtbot.waitSignal(worker.encode_done, timeout=5000):
        worker.request_encode(1, _image())

    assert worker.service.encode_thread_id is not None
    assert worker.service.encode_thread_id != main_thread_id


def test_predict_runs_off_the_calling_thread(qtbot, worker):
    main_thread_id = threading.get_ident()
    points = [PromptPoint(0.0, 0.0, PromptLabel.POSITIVE)]
    with qtbot.waitSignal(worker.predict_done, timeout=5000):
        worker.request_predict(2, _embedding(), (4, 6), points, None)

    assert worker.service.predict_thread_id is not None
    assert worker.service.predict_thread_id != main_thread_id


def test_service_exception_surfaces_via_failed_signal(qtbot):
    boom = RuntimeError("decode blew up")
    service = FakeSegmentationService(
        _embedding(), _mask_result(), raise_on_predict=boom
    )
    worker = InferenceWorker(service)
    try:
        points = [PromptPoint(0.0, 0.0, PromptLabel.POSITIVE)]
        with qtbot.waitSignal(worker.failed, timeout=5000) as blocker:
            worker.request_predict(99, _embedding(), (4, 6), points, None)

        got_token, got_error = blocker.args
        assert got_token == 99
        assert isinstance(got_error, RuntimeError)
        assert str(got_error) == "decode blew up"

        # Worker survives the failure: a subsequent encode still completes.
        with qtbot.waitSignal(worker.encode_done, timeout=5000) as ok:
            worker.request_encode(100, _image())
        assert ok.args[0] == 100
    finally:
        worker.stop()


def test_encode_failure_surfaces_via_failed_signal(qtbot):
    service = FakeSegmentationService(
        _embedding(), _mask_result(), raise_on_encode=ValueError("bad image")
    )
    worker = InferenceWorker(service)
    try:
        with qtbot.waitSignal(worker.failed, timeout=5000) as blocker:
            worker.request_encode(5, _image())
        token, error = blocker.args
        assert token == 5
        assert isinstance(error, ValueError)
    finally:
        worker.stop()


def test_worker_stops_cleanly(qtbot):
    service = FakeSegmentationService(_embedding(), _mask_result())
    worker = InferenceWorker(service)
    with qtbot.waitSignal(worker.encode_done, timeout=5000):
        worker.request_encode(1, _image())
    worker.stop()
    # Idempotent: a second stop is a harmless no-op.
    worker.stop()
    assert not worker._thread.isRunning()
