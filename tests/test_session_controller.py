"""Unit tests for SessionController (Task 3.2).

Collaborators are injected as fakes so the tests need no onnxruntime, no real
SAM weights, and no real image files:

* ``FakeImageService`` — returns a preset image on ``load`` (or raises a preset
  error), records ``save`` calls (or raises a preset error).
* ``MosaicProcessor`` — the REAL domain processor (pure NumPy, deterministic).
* ``ManualWorker`` — a synchronous fake exposing the worker's signals/methods.
  By default it does NOT auto-complete: tests call ``complete_encode`` /
  ``complete_predict`` explicitly so token supersession is fully deterministic.

A ``qapp`` fixture (from pytest-qt) provides the Qt event loop needed for
``QObject`` signal emission; signals here are emitted synchronously via direct
(non-queued) connections, so no event-loop pumping is required.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from mosaic_tool.app_layer.session_controller import SessionController, Status
from mosaic_tool.domain.errors import ImageDecodeError, ImageSaveError
from mosaic_tool.domain.mosaic_processor import MosaicProcessor
from mosaic_tool.domain.types import (
    AppliedMosaic,
    Embedding,
    ImageRGB,
    LowResMask,
    MaskBool,
    MaskResult,
    PromptLabel,
    PromptPoint,
)

# pytest-qt provides the qapp fixture; ensure a QApplication exists for QObjects.
pytestmark = pytest.mark.usefixtures("qapp")


# --------------------------------------------------------------------------- #
# Fakes                                                                        #
# --------------------------------------------------------------------------- #
class FakeImageService:
    def __init__(
        self,
        image: Optional[ImageRGB] = None,
        *,
        load_error: Optional[Exception] = None,
        save_error: Optional[Exception] = None,
    ) -> None:
        self._image = image
        self._load_error = load_error
        self._save_error = save_error
        self.load_calls = 0
        self.save_calls: list[tuple[ImageRGB, str]] = []

    def load(self, path: str) -> ImageRGB:
        self.load_calls += 1
        if self._load_error is not None:
            raise self._load_error
        assert self._image is not None
        return self._image

    def save(self, image: ImageRGB, path: str) -> None:
        if self._save_error is not None:
            raise self._save_error
        self.save_calls.append((image, path))


class ManualWorker(QObject):
    """Fake worker: records requests, completes them only when told to."""

    encode_done = Signal(int, object)
    predict_done = Signal(int, object)
    failed = Signal(int, object)

    def __init__(self) -> None:
        super().__init__()
        self.encode_requests: list[tuple[int, ImageRGB]] = []
        self.predict_requests: list[tuple] = []

    # Methods the controller calls.
    def request_encode(self, token: int, image: ImageRGB) -> None:
        self.encode_requests.append((token, image))

    def request_predict(
        self,
        token: int,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: Optional[LowResMask] = None,
    ) -> None:
        self.predict_requests.append(
            (token, embedding, image_size, list(points), prev_low_res)
        )

    # Test-driven completions.
    @property
    def encode_count(self) -> int:
        return len(self.encode_requests)

    def complete_encode(
        self, embedding: Optional[Embedding] = None, *, token: Optional[int] = None
    ) -> None:
        tok = token if token is not None else self.encode_requests[-1][0]
        emb = embedding if embedding is not None else _embedding()
        self.encode_done.emit(tok, emb)

    def complete_predict(
        self, mask_result: MaskResult, *, token: Optional[int] = None
    ) -> None:
        tok = token if token is not None else self.predict_requests[-1][0]
        self.predict_done.emit(tok, mask_result)

    def fail(self, token: int, error: Exception) -> None:
        self.failed.emit(token, error)


# --------------------------------------------------------------------------- #
# Factories                                                                    #
# --------------------------------------------------------------------------- #
def _image(h: int = 8, w: int = 10) -> ImageRGB:
    rng = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    return np.ascontiguousarray(rng)


def _embedding() -> Embedding:
    return np.zeros((1, 256, 64, 64), dtype=np.float32)


def _mask(h: int = 8, w: int = 10, *, fill: bool = True) -> MaskBool:
    m = np.zeros((h, w), dtype=np.bool_)
    if fill:
        m[2:5, 3:7] = True
    return m


def _mask_result(h: int = 8, w: int = 10, *, iou: float = 0.9) -> MaskResult:
    return MaskResult(
        mask=_mask(h, w),
        low_res_mask=np.zeros((1, 1, 256, 256), dtype=np.float32),
        iou=iou,
    )


@pytest.fixture
def env():
    """Provide a controller wired to fakes plus the real MosaicProcessor."""
    image = _image()
    img_service = FakeImageService(image)
    worker = ManualWorker()
    mosaic = MosaicProcessor()
    ctrl = SessionController(img_service, mosaic, worker)
    return ctrl, img_service, worker, mosaic, image


def _load_and_ready(env) -> None:
    """Helper: open an image and complete its encode so the controller is ready."""
    ctrl, _img_service, worker, _mosaic, _image = env
    ctrl.open("img.png")
    worker.complete_encode()


# --------------------------------------------------------------------------- #
# Load / encode                                                                #
# --------------------------------------------------------------------------- #
def test_open_triggers_exactly_one_encode_and_displays_original(env, qtbot):
    ctrl, _img_service, worker, _mosaic, image = env
    images: list = []
    ctrl.image_changed.connect(images.append)

    ctrl.open("img.png")

    assert worker.encode_count == 1
    assert ctrl.busy is True
    assert ctrl.ready is False
    np.testing.assert_array_equal(images[-1], image)


def test_encode_done_sets_ready_and_enables_actions(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    statuses: list = []
    enabled: list = []
    ctrl.status_changed.connect(lambda s, m: statuses.append(s))
    ctrl.actions_enabled_changed.connect(enabled.append)

    ctrl.open("img.png")
    worker.complete_encode()

    assert ctrl.ready is True
    assert ctrl.busy is False
    assert ctrl.embedding is not None
    assert Status.READY in statuses
    assert enabled[-1] is True  # actions enabled once ready (Req 2.3)


def test_stale_encode_done_is_ignored(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    ctrl.open("img.png")
    # A result for a non-current encode token must not mark ready.
    worker.complete_encode(token=999)
    assert ctrl.ready is False


def test_load_failure_keeps_prior_state_and_emits_error(qtbot):
    # First load a good image and get ready.
    good = _image()
    img_service = FakeImageService(good)
    worker = ManualWorker()
    ctrl = SessionController(img_service, MosaicProcessor(), worker)
    ctrl.open("good.png")
    worker.complete_encode()
    assert ctrl.ready is True

    # Now a load that fails: prior state kept, error emitted (Req 1.4).
    img_service._load_error = ImageDecodeError("corrupt")
    statuses: list = []
    ctrl.status_changed.connect(lambda s, m: statuses.append((s, m)))
    ctrl.open("bad.png")

    assert ctrl.ready is True  # prior ready state retained
    np.testing.assert_array_equal(ctrl.original, good)
    assert statuses and statuses[-1][0] is Status.ERROR


def test_encode_failure_disables_segmentation(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    statuses: list = []
    ctrl.status_changed.connect(lambda s, m: statuses.append(s))
    ctrl.open("img.png")
    token = worker.encode_requests[-1][0]
    worker.fail(token, RuntimeError("model load failed"))

    assert ctrl.ready is False  # segmentation disabled (Req 2.4)
    assert ctrl.busy is False
    assert Status.ERROR in statuses


# --------------------------------------------------------------------------- #
# Gating                                                                       #
# --------------------------------------------------------------------------- #
def test_add_point_ignored_with_no_image(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    assert worker.predict_requests == []
    assert ctrl.points == []


def test_add_point_ignored_when_not_ready(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    ctrl.open("img.png")  # busy, not ready yet
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    assert worker.predict_requests == []
    assert ctrl.points == []


def test_out_of_bounds_click_ignored(env):
    ctrl, _img_service, worker, _mosaic, image = env
    _load_and_ready(env)
    h, w = image.shape[:2]
    ctrl.add_point(float(w), float(h), PromptLabel.POSITIVE)  # exactly on edge -> out
    ctrl.add_point(-1.0, 2.0, PromptLabel.POSITIVE)
    assert worker.predict_requests == []
    assert ctrl.points == []


def test_add_point_in_bounds_requests_predict(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    pts: list = []
    ctrl.points_changed.connect(pts.append)

    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)

    assert len(worker.predict_requests) == 1
    assert len(ctrl.points) == 1
    assert pts[-1][0] == PromptPoint(3.0, 3.0, PromptLabel.POSITIVE)


# --------------------------------------------------------------------------- #
# Token supersession (Req 9.3)                                                 #
# --------------------------------------------------------------------------- #
def test_stale_predict_discarded_latest_applied(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)

    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    stale_token = worker.predict_requests[-1][0]
    ctrl.add_point(4.0, 4.0, PromptLabel.POSITIVE)
    latest_token = worker.predict_requests[-1][0]
    assert latest_token > stale_token

    masks: list = []
    ctrl.mask_changed.connect(masks.append)

    stale = _mask_result(iou=0.1)
    latest = _mask_result(iou=0.99)

    # Deliver the stale (older-token) result LAST; it must be discarded (Req 9.3).
    worker.complete_predict(latest, token=latest_token)
    worker.complete_predict(stale, token=stale_token)

    assert ctrl.current_mask is latest
    assert masks == [latest]  # stale never emitted


def test_predict_reuses_prev_low_res_on_refinement(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)

    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    first = _mask_result()
    worker.complete_predict(first)

    ctrl.add_point(4.0, 4.0, PromptLabel.POSITIVE)
    # The second predict request must carry the first result's low_res mask.
    prev_low_res = worker.predict_requests[-1][4]
    assert prev_low_res is first.low_res_mask


# --------------------------------------------------------------------------- #
# Apply mosaic (Req 5.3, 5.5, 9.2)                                             #
# --------------------------------------------------------------------------- #
def test_apply_mosaic_no_mask_is_noop(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    dirty: list = []
    ctrl.dirty_changed.connect(dirty.append)

    ctrl.apply_mosaic()

    assert ctrl.applied_mosaics == []
    assert ctrl.dirty is False
    assert dirty == []


def test_apply_mosaic_appends_clears_and_recomposites(env):
    ctrl, _img_service, worker, mosaic, image = env
    _load_and_ready(env)
    ctrl.set_block_size(8)
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    result = _mask_result()
    worker.complete_predict(result)

    images: list = []
    masks: list = []
    points: list = []
    ctrl.image_changed.connect(images.append)
    ctrl.mask_changed.connect(masks.append)
    ctrl.points_changed.connect(points.append)

    ctrl.apply_mosaic()

    assert len(ctrl.applied_mosaics) == 1
    am = ctrl.applied_mosaics[0]
    assert am.block_size == 8
    np.testing.assert_array_equal(am.mask, result.mask)
    assert ctrl.points == []  # points cleared (Req 5.3)
    assert ctrl.current_mask is None
    assert ctrl.dirty is True
    assert masks[-1] is None  # overlay cleared
    assert points[-1] == []
    # Display equals the deterministic composite.
    expected = mosaic.composite(image, ctrl.applied_mosaics)
    np.testing.assert_array_equal(images[-1], expected)


def test_multiple_applies_trigger_exactly_one_encode(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    assert worker.encode_count == 1

    for _ in range(3):
        ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
        worker.complete_predict(_mask_result())
        ctrl.apply_mosaic()

    assert len(ctrl.applied_mosaics) == 3
    # The embedding is computed ONCE on load; applies never re-encode (Req 9.2).
    assert worker.encode_count == 1


# --------------------------------------------------------------------------- #
# Clear / undo point                                                           #
# --------------------------------------------------------------------------- #
def test_clear_selection_drops_points_and_mask(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    assert ctrl.current_mask is not None

    ctrl.clear_selection()

    assert ctrl.points == []
    assert ctrl.current_mask is None


def test_undo_point_repredicts_when_points_remain(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    ctrl.add_point(4.0, 4.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    before = len(worker.predict_requests)

    ctrl.undo_point()

    assert len(ctrl.points) == 1
    assert len(worker.predict_requests) == before + 1  # re-predicted


def test_undo_last_point_clears_mask(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())

    ctrl.undo_point()

    assert ctrl.points == []
    assert ctrl.current_mask is None


# --------------------------------------------------------------------------- #
# Undo mosaic / reset (Req 7.1, 7.2, 7.3)                                       #
# --------------------------------------------------------------------------- #
def test_undo_mosaic_empty_is_noop(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    images: list = []
    ctrl.image_changed.connect(images.append)

    ctrl.undo_mosaic()  # gated when empty (Req 7.2)

    assert ctrl.applied_mosaics == []
    assert images == []


def test_undo_mosaic_pops_last(env):
    ctrl, _img_service, worker, mosaic, image = env
    _load_and_ready(env)
    for _ in range(2):
        ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
        worker.complete_predict(_mask_result())
        ctrl.apply_mosaic()
    assert len(ctrl.applied_mosaics) == 2

    images: list = []
    ctrl.image_changed.connect(images.append)
    ctrl.undo_mosaic()

    assert len(ctrl.applied_mosaics) == 1
    assert ctrl.dirty is True
    expected = mosaic.composite(image, ctrl.applied_mosaics)
    np.testing.assert_array_equal(images[-1], expected)


def test_undo_all_mosaics_clears_dirty(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    ctrl.apply_mosaic()
    assert ctrl.dirty is True

    ctrl.undo_mosaic()

    assert ctrl.applied_mosaics == []
    assert ctrl.dirty is False  # back to last-saved (load) snapshot


def test_reset_clears_all_mosaics(env):
    ctrl, _img_service, worker, _mosaic, image = env
    _load_and_ready(env)
    for _ in range(3):
        ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
        worker.complete_predict(_mask_result())
        ctrl.apply_mosaic()
    assert len(ctrl.applied_mosaics) == 3

    images: list = []
    ctrl.image_changed.connect(images.append)
    ctrl.reset()

    assert ctrl.applied_mosaics == []  # all discarded (Req 7.3)
    assert ctrl.dirty is False
    np.testing.assert_array_equal(images[-1], image)  # back to original


# --------------------------------------------------------------------------- #
# Block size (Req 6.2, 6.3)                                                     #
# --------------------------------------------------------------------------- #
def test_set_block_size_clamps_and_is_used_on_apply(env):
    ctrl, _img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    ctrl.set_block_size(9999)  # above MAX_BLOCK
    assert ctrl.block_size == MosaicProcessor.MAX_BLOCK

    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    ctrl.apply_mosaic()
    assert ctrl.applied_mosaics[0].block_size == MosaicProcessor.MAX_BLOCK


# --------------------------------------------------------------------------- #
# Save (Req 8.1-context, 8.2, 8.3)                                              #
# --------------------------------------------------------------------------- #
def test_save_writes_composite_and_clears_dirty(env):
    ctrl, img_service, worker, mosaic, image = env
    _load_and_ready(env)
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    ctrl.apply_mosaic()
    assert ctrl.dirty is True

    dirty: list = []
    ctrl.dirty_changed.connect(dirty.append)
    ctrl.save("out.png")

    assert len(img_service.save_calls) == 1
    written, path = img_service.save_calls[0]
    assert path == "out.png"
    expected = mosaic.composite(image, ctrl.applied_mosaics)
    np.testing.assert_array_equal(written, expected)
    assert ctrl.dirty is False
    assert dirty[-1] is False


def test_save_failure_keeps_state_and_emits_error(env):
    ctrl, img_service, worker, _mosaic, _image = env
    _load_and_ready(env)
    ctrl.add_point(3.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    ctrl.apply_mosaic()

    img_service._save_error = ImageSaveError("disk full")
    statuses: list = []
    ctrl.status_changed.connect(lambda s, m: statuses.append(s))

    ctrl.save("out.png")

    assert ctrl.dirty is True  # state retained (Req 8.3)
    assert len(ctrl.applied_mosaics) == 1
    assert statuses and statuses[-1] is Status.ERROR
