"""Typed domain errors (Task 1.2).

Fail-fast, Qt-agnostic exceptions raised at domain boundaries. The application
layer translates these into ``status_changed(error, message)`` signals so the UI
can show actionable, non-fatal messages while retaining prior valid state.

All concrete errors subclass :class:`MosaicToolError` so callers can catch the
whole domain-error family with a single ``except``.
"""

from __future__ import annotations


class MosaicToolError(Exception):
    """Base class for all Interactive Mosaic Tool domain errors."""


class ModelLoadError(MosaicToolError):
    """Raised when SAM encoder/decoder ONNX weights cannot be loaded (Req 2.4)."""


class ImageDecodeError(MosaicToolError):
    """Raised when an image file cannot be decoded into an RGB array (Req 1.4)."""


class ImageSaveError(MosaicToolError):
    """Raised when the flattened composite cannot be written to disk (Req 8.3)."""


__all__ = [
    "MosaicToolError",
    "ModelLoadError",
    "ImageDecodeError",
    "ImageSaveError",
]
