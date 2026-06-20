"""SAM ViT-B segmentation wrapper (Task 2.4).

Encode-once / decode-per-click interactive segmentation. The encoder embedding
is the single expensive operation per loaded image; ``predict`` reuses that
cached embedding for every refinement click (Req 9.2) and never re-encodes.

This module is Qt-agnostic. ``onnxruntime`` is imported **lazily** inside the
model-loading path so the module (and unit tests) import cleanly when
onnxruntime is not installed. Tests construct the service with stub sessions via
:meth:`SegmentationService.from_sessions`; a "session" is any object exposing a
``run(output_names, input_feed)`` method (the onnxruntime ``InferenceSession``
duck type).

References
----------
* design.md — SegmentationService Service Interface and the SAM decoder feed in
  "Data Models".
* requirements.md — Requirements 2 (model init/status), 3 (point segmentation),
  9 (reuse the embedding).
"""

from __future__ import annotations

from typing import Optional, Protocol, Sequence

import numpy as np
import numpy.typing as npt

from mosaic_tool.config import SAM_INPUT_SIZE
from mosaic_tool.domain.coordinate_mapper import CoordinateMapper
from mosaic_tool.domain.errors import ModelLoadError
from mosaic_tool.domain.types import (
    Embedding,
    ImageRGB,
    LowResMask,
    MaskBool,
    MaskResult,
    PromptPoint,
)

# --- SAM constants ----------------------------------------------------------
# Embedding shape produced by the SAM ViT-B encoder.
_EMBED_SHAPE: tuple[int, int, int, int] = (1, 256, 64, 64)
# Low-res mask shape produced/consumed by the decoder.
_LOW_RES_SHAPE: tuple[int, int, int, int] = (1, 1, 256, 256)

# SAM image normalization (ImageNet pixel mean/std, in RGB order).
_PIXEL_MEAN: npt.NDArray[np.float32] = np.array(
    [123.675, 116.28, 103.53], dtype=np.float32
)
_PIXEL_STD: npt.NDArray[np.float32] = np.array(
    [58.395, 57.12, 57.375], dtype=np.float32
)

# Decoder output/input names (X-AnyLabeling-style SAM decoder export).
_ENCODER_OUTPUT: str = "image_embeddings"
_DECODER_OUTPUTS: tuple[str, str] = ("masks", "iou_predictions")


class _Session(Protocol):
    """Minimal onnxruntime ``InferenceSession`` duck type used for inference."""

    def run(
        self,
        output_names: Optional[Sequence[str]],
        input_feed: dict[str, npt.NDArray[np.float32]],
    ) -> list[npt.NDArray[np.float32]]:
        ...


class SegmentationService:
    """Wrap the SAM ViT-B ONNX encoder/decoder.

    Construct via :meth:`__init__` (loads ONNX weights from disk) in production,
    or :meth:`from_sessions` (inject prepared sessions) in tests. The service
    owns no session/UI state: it is a pure function of its inputs plus the loaded
    model.
    """

    def __init__(self, encoder_path: str, decoder_path: str) -> None:
        """Load the encoder/decoder ONNX sessions from disk.

        Raises
        ------
        ModelLoadError
            If onnxruntime is unavailable or the weights cannot be loaded
            (missing/invalid) — Req 2.4.
        """
        self._encoder: _Session = _load_session(encoder_path)
        self._decoder: _Session = _load_session(decoder_path)

    @classmethod
    def from_sessions(
        cls, encoder_session: _Session, decoder_session: _Session
    ) -> "SegmentationService":
        """Build a service from already-constructed encoder/decoder sessions.

        This bypasses ONNX file loading (and the lazy onnxruntime import), which
        is the seam used by unit tests to inject fake sessions returning canned
        numpy arrays.
        """
        service = cls.__new__(cls)
        service._encoder = encoder_session
        service._decoder = decoder_session
        return service

    # -- Encode (expensive, once per image) ---------------------------------
    def encode(self, image: ImageRGB) -> Embedding:
        """Compute the SAM image embedding for ``image`` (Req 2.1).

        Preprocesses the RGB image as SAM expects — longest-side resize to
        ``SAM_INPUT_SIZE`` (scale delegated to :class:`CoordinateMapper`),
        normalize with the ImageNet mean/std, and pad to a square
        ``SAM_INPUT_SIZE`` canvas — then runs the encoder. This is the single
        expensive operation per loaded image; ``predict`` never calls it.

        Returns
        -------
        Embedding
            ``float32`` array of shape ``(1, 256, 64, 64)``.
        """
        blob = self._preprocess(image)
        outputs = self._encoder.run([_ENCODER_OUTPUT], {"images": blob})
        embedding = np.asarray(outputs[0], dtype=np.float32)
        if embedding.shape != _EMBED_SHAPE:
            raise ValueError(
                f"encoder produced embedding of shape {embedding.shape!r}, "
                f"expected {_EMBED_SHAPE!r}"
            )
        return embedding

    @staticmethod
    def _preprocess(image: ImageRGB) -> npt.NDArray[np.float32]:
        """Resize (longest side), normalize, pad, and NCHW-batch an RGB image."""
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:  # pragma: no cover - exercised only with cv2 absent
            cv2 = None

        height, width = int(image.shape[0]), int(image.shape[1])
        scale = CoordinateMapper.resize_scale((height, width))
        new_h = int(round(height * scale))
        new_w = int(round(width * scale))

        rgb = np.asarray(image, dtype=np.float32)
        if cv2 is not None:
            resized = cv2.resize(
                rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR
            ).astype(np.float32)
        else:  # pragma: no cover - numpy nearest-neighbour fallback
            ys = (np.arange(new_h) / scale).astype(np.int64).clip(0, height - 1)
            xs = (np.arange(new_w) / scale).astype(np.int64).clip(0, width - 1)
            resized = rgb[ys][:, xs]

        normalized = (resized - _PIXEL_MEAN) / _PIXEL_STD

        # Pad to a square SAM_INPUT_SIZE canvas (bottom/right padding).
        padded = np.zeros((SAM_INPUT_SIZE, SAM_INPUT_SIZE, 3), dtype=np.float32)
        padded[:new_h, :new_w, :] = normalized

        # HWC -> NCHW.
        blob = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :]
        return np.ascontiguousarray(blob, dtype=np.float32)

    # -- Decode (cheap, per click) ------------------------------------------
    def predict(
        self,
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: LowResMask | None = None,
    ) -> MaskResult:
        """Decode a mask from the cached ``embedding`` plus labeled ``points``.

        Builds the SAM decoder feed and runs the decoder. Reuses ``embedding``
        directly — it never calls :meth:`encode` (Req 9.2). When the decoder
        returns multiple candidate masks, the highest-IoU mask is selected. The
        chosen mask logits are thresholded at 0 to a boolean mask at the original
        image resolution.

        Parameters
        ----------
        embedding:
            ``(1, 256, 64, 64)`` embedding from :meth:`encode` on the original.
        image_size:
            Original image size ``(H, W)``.
        points:
            Non-empty list of labeled prompt clicks in image-pixel coordinates.
        prev_low_res:
            Prior ``(1, 1, 256, 256)`` low-res mask logits to reuse for
            refinement stability; fed as ``mask_input`` with
            ``has_mask_input=1`` when provided.
        """
        if not points:
            raise ValueError("predict requires a non-empty points list")

        embedding = np.asarray(embedding, dtype=np.float32)
        if embedding.shape != _EMBED_SHAPE:
            raise ValueError(
                f"embedding has shape {embedding.shape!r}, expected {_EMBED_SHAPE!r}"
            )

        feed = self._build_feed(embedding, image_size, points, prev_low_res)
        masks_out, iou_out = self._decoder.run(list(_DECODER_OUTPUTS), feed)

        masks = np.asarray(masks_out, dtype=np.float32)  # (1, M, H, W)
        ious = np.asarray(iou_out, dtype=np.float32).reshape(-1)  # (M,)

        best = int(np.argmax(ious))
        best_logits = masks[0, best]  # (H, W)
        mask: MaskBool = best_logits > 0.0

        low_res: LowResMask = np.ascontiguousarray(
            best_logits[np.newaxis, np.newaxis, :, :], dtype=np.float32
        )
        return MaskResult(mask=mask, low_res_mask=low_res, iou=float(ious[best]))

    @staticmethod
    def _build_feed(
        embedding: Embedding,
        image_size: tuple[int, int],
        points: list[PromptPoint],
        prev_low_res: LowResMask | None,
    ) -> dict[str, npt.NDArray[np.float32]]:
        """Assemble the SAM decoder input feed dict.

        Keys/shapes/dtypes (all ``float32``) per design.md "Data Models":
        ``image_embeddings (1,256,64,64)``, ``point_coords (1,N,2)``,
        ``point_labels (1,N)``, ``mask_input (1,1,256,256)``,
        ``has_mask_input (1,)``, ``orig_im_size (2,)``.
        """
        point_coords, point_labels = CoordinateMapper.to_model_space(
            points, image_size
        )

        if prev_low_res is not None:
            mask_input = np.ascontiguousarray(prev_low_res, dtype=np.float32)
            if mask_input.shape != _LOW_RES_SHAPE:
                raise ValueError(
                    f"prev_low_res has shape {mask_input.shape!r}, "
                    f"expected {_LOW_RES_SHAPE!r}"
                )
            has_mask_input = np.array([1.0], dtype=np.float32)
        else:
            mask_input = np.zeros(_LOW_RES_SHAPE, dtype=np.float32)
            has_mask_input = np.array([0.0], dtype=np.float32)

        height, width = image_size
        orig_im_size = np.array([height, width], dtype=np.float32)

        return {
            "image_embeddings": np.ascontiguousarray(embedding, dtype=np.float32),
            "point_coords": point_coords,
            "point_labels": point_labels,
            "mask_input": mask_input,
            "has_mask_input": has_mask_input,
            "orig_im_size": orig_im_size,
        }


def _load_session(path: str) -> _Session:
    """Build an onnxruntime ``InferenceSession`` from ``path`` (lazy import).

    onnxruntime is imported here, not at module scope, so the module imports
    without onnxruntime installed (tests inject sessions via ``from_sessions``).

    Raises
    ------
    ModelLoadError
        If onnxruntime is unavailable or the weights are missing/invalid.
    """
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ModelLoadError(
            "onnxruntime is required to load SAM weights but is not installed"
        ) from exc

    try:
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as exc:  # noqa: BLE001 - normalize any ORT load failure
        raise ModelLoadError(f"failed to load ONNX weights from {path!r}: {exc}") from exc


__all__ = ["SegmentationService"]
