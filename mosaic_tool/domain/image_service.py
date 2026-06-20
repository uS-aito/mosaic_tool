"""Image loading and saving (Task 2.3).

The :class:`ImageService` decodes supported image files into RGB ``uint8`` arrays
and writes a provided RGB image (the flattened composite produced by
``MosaicProcessor.composite``) back to disk in the format inferred from the path
extension.

OpenCV reads and writes images in BGR channel order; this service converts to and
from the RGB order used everywhere else in the domain so callers never deal with
BGR.

The service is **stateless**: it holds no image buffers. The original image is
owned by the ``SessionController``; reset (Req 7.3) is the controller clearing its
applied-mosaic stack, not anything this service does.

This module lives in the domain layer and therefore imports only ``numpy``,
``cv2`` (opencv-python), and existing domain types/errors/config. It must not
import PySide6 or onnxruntime.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from mosaic_tool.config import SUPPORTED_IMAGE_EXTENSIONS
from mosaic_tool.domain.errors import ImageDecodeError, ImageSaveError
from mosaic_tool.domain.types import ImageRGB


class ImageService:
    """Stateless decoder/encoder for supported image files (Reqs 1.1, 1.4, 8.1, 8.3)."""

    @staticmethod
    def is_supported(path: str) -> bool:
        """Return whether ``path``'s extension is a supported image format.

        The check is case-insensitive and based solely on the file extension; it
        does not touch the filesystem.
        """
        return os.path.splitext(path)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS

    def load(self, path: str) -> ImageRGB:
        """Decode ``path`` into a contiguous RGB ``uint8`` array of shape ``(H, W, 3)``.

        Raises
        ------
        ImageDecodeError
            If the extension is unsupported, or the file is missing, corrupt, or
            otherwise undecodable (Req 1.4).
        """
        if not self.is_supported(path):
            raise ImageDecodeError(
                f"Unsupported image format: {os.path.splitext(path)[1]!r}. "
                f"Supported extensions: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}."
            )

        # ``cv2.imread`` returns ``None`` for missing/corrupt files rather than
        # raising, so we detect decode failure by the ``None`` sentinel. Reading
        # bytes ourselves keeps non-ASCII paths working across platforms.
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError as exc:
            raise ImageDecodeError(f"Could not read image file {path!r}: {exc}") from exc

        buffer = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ImageDecodeError(f"Could not decode image file {path!r}: not a valid image.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def save(self, image: ImageRGB, path: str) -> None:
        """Write ``image`` (RGB ``uint8``) to ``path`` in the format from its extension.

        Raises
        ------
        ImageSaveError
            If the extension is unsupported or the encode/write fails (Req 8.3).
        """
        ext = os.path.splitext(path)[1]
        if not self.is_supported(path):
            raise ImageSaveError(
                f"Unsupported image format: {ext!r}. "
                f"Supported extensions: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}."
            )

        bgr = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)

        # Encode in-memory first so a failed encode is reported as a save error
        # without leaving a partially written file on disk.
        try:
            ok, encoded = cv2.imencode(ext, bgr)
        except cv2.error as exc:
            raise ImageSaveError(f"Could not encode image for {path!r}: {exc}") from exc
        if not ok:
            raise ImageSaveError(f"Could not encode image for {path!r}.")

        try:
            with open(path, "wb") as fh:
                fh.write(encoded.tobytes())
        except OSError as exc:
            raise ImageSaveError(f"Could not write image file {path!r}: {exc}") from exc


__all__ = ["ImageService"]
