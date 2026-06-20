"""Integration tests for the core end-to-end session flows (Task 6.1).

These exercise the REAL collaborators wherever they are deterministic and
dependency-free — :class:`SessionController`, :class:`ImageService`, and
:class:`MosaicProcessor` — and substitute a synchronous FAKE worker for the
inference layer so the tests need no onnxruntime, no real SAM weights, and no
event loop. The fake worker mirrors the pattern from
``tests/test_session_controller.py`` (small fakes kept local to this file): it
records requests and completes them on demand, which makes the load/encode and
click/predict handshakes fully deterministic.

Covered flows (design "System Flows" + the deferred-compositing model):

1. Load -> encode -> ready                       (Req 2.1, 2.2, 2.3)
2. Click -> predict -> overlay -> confirm/apply  (Req 3.1, 5.1, 5.2, 9.2)
   without re-encoding.
3. Multi-mosaic, single encode for the session   (Req 9.2)
4. Save round-trip equals the flattened composite (Req 8.1)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from mosaic_tool.app_layer.session_controller import SessionController, Status
from mosaic_tool.domain.image_service import ImageService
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

# pytest-qt's qapp fixture provides a QApplication for QObject signal emission.
pytestmark = pytest.mark.usefixtures("qapp")


# --------------------------------------------------------------------------- #
# Local fakes (kept self-contained per file; do not share across test modules) #
# --------------------------------------------------------------------------- #
class ManualWorker(QObject):
    """Synchronous fake worker: records requests, completes them on demand.

    Completing explicitly (rather than auto-completing on request) keeps token
    supersession and the encode/predict ordering deterministic without an event
    loop, since the controller connects these signals directly.
    """

    encode_done = Signal(int, object)
    predict_done = Signal(int, object)
    failed = Signal(int, object)

    def __init__(self) -> None:
        super().__init__()
        self.encode_requests: list[tuple[int, ImageRGB]] = []
        self.predict_requests: list[tuple] = []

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


# --------------------------------------------------------------------------- #
# Factories                                                                    #
# --------------------------------------------------------------------------- #
def _image(h: int = 8, w: int = 10) -> ImageRGB:
    """A small, deterministic RGB image with non-uniform pixels."""
    return np.ascontiguousarray(
        np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    )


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


@pytest.fixture
def env(tmp_path):
    """Controller wired to the REAL ImageService + MosaicProcessor and a fake worker.

    A real image is written to ``tmp_path`` so ``open`` decodes it through the
    real ``ImageService`` (round-trip-able PNG).
    """
    image = _image()
    img_service = ImageService()
    src_path = str(tmp_path / "src.png")
    img_service.save(image, src_path)
    # Re-decode to get the exact pixels the controller will hold as "original".
    original = img_service.load(src_path)

    worker = ManualWorker()
    mosaic = MosaicProcessor()
    ctrl = SessionController(img_service, mosaic, worker)
    return ctrl, img_service, worker, mosaic, original, src_path, tmp_path


def _load_and_ready(env) -> None:
    ctrl, _svc, worker, _mosaic, _original, src_path, _tmp = env
    ctrl.open(src_path)
    worker.complete_encode()


# --------------------------------------------------------------------------- #
# Flow 1: Load -> encode -> ready (Req 2.1, 2.2, 2.3)                           #
# --------------------------------------------------------------------------- #
def test_load_encode_ready(env):
    ctrl, _svc, worker, _mosaic, original, src_path, _tmp = env
    images: list = []
    statuses: list = []
    ctrl.image_changed.connect(images.append)
    ctrl.status_changed.connect(lambda s, m: statuses.append(s))

    # Open the real image: exactly one encode requested, original displayed,
    # controller busy and not yet ready (Req 2.1, 2.2).
    ctrl.open(src_path)
    assert worker.encode_count == 1
    assert ctrl.busy is True
    assert ctrl.ready is False
    np.testing.assert_array_equal(images[-1], original)

    # Encode completes -> READY status reached and controller becomes ready (Req 2.3).
    worker.complete_encode()
    assert worker.encode_count == 1  # no additional encode triggered
    assert ctrl.ready is True
    assert ctrl.busy is False
    assert Status.READY in statuses


# --------------------------------------------------------------------------- #
# Flow 2: Click -> predict -> overlay -> apply, no re-encode                    #
# (Req 3.1, 5.1, 5.2, 9.2)                                                      #
# --------------------------------------------------------------------------- #
def test_click_predict_overlay_apply_without_reencode(env):
    ctrl, _svc, worker, mosaic, original, _src_path, _tmp = env
    _load_and_ready(env)
    assert worker.encode_count == 1

    masks: list = []
    images: list = []
    points: list = []
    ctrl.mask_changed.connect(masks.append)
    ctrl.image_changed.connect(images.append)
    ctrl.points_changed.connect(points.append)

    # Click -> a predict is requested (Req 3.1); no extra encode.
    ctrl.add_point(4.0, 3.0, PromptLabel.POSITIVE)
    assert len(worker.predict_requests) == 1
    assert worker.encode_count == 1

    # Predict completes -> an overlay mask exists and mask_changed fired.
    result = _mask_result()
    worker.complete_predict(result)
    assert ctrl.current_mask is result
    assert masks[-1] is result

    # Confirm/apply -> display recomposites (image_changed) and equals the
    # deterministic composite (Req 5.1, 5.2); selection (mask + points) cleared.
    images.clear()
    ctrl.apply_mosaic()

    assert len(ctrl.applied_mosaics) == 1
    assert ctrl.current_mask is None          # overlay cleared
    assert masks[-1] is None
    assert ctrl.points == []                  # points cleared
    assert points[-1] == []
    assert len(images) >= 1                    # image_changed emitted on apply
    expected = mosaic.composite(original, ctrl.applied_mosaics)
    np.testing.assert_array_equal(images[-1], expected)

    # The embedding is computed ONCE on load; apply never re-encodes (Req 9.2).
    assert worker.encode_count == 1


# --------------------------------------------------------------------------- #
# Flow 3: Multi-mosaic, single encode for the whole session (Req 9.2)          #
# --------------------------------------------------------------------------- #
def test_multiple_mosaics_single_encode(env):
    ctrl, _svc, worker, _mosaic, _original, _src_path, _tmp = env
    _load_and_ready(env)
    assert worker.encode_count == 1

    for _ in range(3):
        ctrl.add_point(4.0, 3.0, PromptLabel.POSITIVE)
        worker.complete_predict(_mask_result())
        ctrl.apply_mosaic()

    assert len(ctrl.applied_mosaics) == 3
    # Exactly one encode across the entire session (Req 9.2).
    assert worker.encode_count == 1


# --------------------------------------------------------------------------- #
# Flow 4: Save round-trip equals the flattened composite (Req 8.1)             #
# --------------------------------------------------------------------------- #
def test_save_round_trip_matches_composite(env):
    ctrl, img_service, worker, mosaic, original, _src_path, tmp_path = env
    _load_and_ready(env)
    ctrl.set_block_size(8)
    ctrl.add_point(4.0, 3.0, PromptLabel.POSITIVE)
    worker.complete_predict(_mask_result())
    ctrl.apply_mosaic()
    assert len(ctrl.applied_mosaics) == 1

    # The flattened output the controller will write.
    expected = mosaic.composite(original, ctrl.applied_mosaics)

    out_path = str(tmp_path / "out.png")
    ctrl.save(out_path)

    # The file re-decodes through the REAL ImageService with the same dimensions
    # as the original, and pixels equal the deterministic composite (Req 8.1).
    reloaded = img_service.load(out_path)
    assert reloaded.shape == original.shape
    np.testing.assert_array_equal(reloaded, expected)
    assert ctrl.dirty is False
