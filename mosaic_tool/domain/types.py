"""Shared domain types (Task 1.2).

Immutable value objects, enums, and ``numpy``-typed array aliases used across the
UI, application, and domain layers. This module is Qt-agnostic and must not import
PySide6 or onnxruntime; it depends only on the standard library and ``numpy``.

These definitions mirror the SegmentationService and MosaicProcessor service
interfaces in the design document exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import numpy.typing as npt

# --- Array type aliases -----------------------------------------------------
# Shapes are documented in comments; numpy typing does not encode them.
ImageRGB = npt.NDArray[np.uint8]  # (H, W, 3) uint8 RGB image
Embedding = npt.NDArray[np.float32]  # (1, 256, 64, 64) SAM image embedding
MaskBool = npt.NDArray[np.bool_]  # (H, W) boolean mask at original resolution
LowResMask = npt.NDArray[np.float32]  # (1, 1, 256, 256) SAM low-res mask logits


class PromptLabel(IntEnum):
    """SAM decoder point label.

    The integer values are the literal labels fed to the SAM decoder's
    ``point_labels`` input, so they must not change: positive (foreground) is 1
    and negative (background) is 0. Padding points use -1, which is not a member
    of this enum since it is never a user-issued prompt.
    """

    POSITIVE = 1
    NEGATIVE = 0


@dataclass(frozen=True)
class PromptPoint:
    """A single labeled prompt click in image-pixel coordinates."""

    x: float
    y: float
    label: PromptLabel


@dataclass(frozen=True)
class MaskResult:
    """A decoded mask plus the low-res logits to reuse for refinement stability."""

    mask: MaskBool  # boolean mask at original image resolution
    low_res_mask: LowResMask  # (1, 1, 256, 256) logits for the next decode
    iou: float  # predicted quality score


@dataclass(frozen=True)
class AppliedMosaic:
    """A confirmed mosaic in the applied stack."""

    mask: MaskBool  # boolean mask at original image resolution
    block_size: int  # already clamped to the valid range


__all__ = [
    "ImageRGB",
    "Embedding",
    "MaskBool",
    "LowResMask",
    "PromptLabel",
    "PromptPoint",
    "MaskResult",
    "AppliedMosaic",
]
