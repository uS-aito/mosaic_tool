"""Application configuration: model paths and UI/processing defaults.

This module is the single source of truth for tunable constants that the rest of the
application references. Values are plain dataclasses/constants with no Qt or
onnxruntime dependencies so any layer may import them.

Notes
-----
* Model paths are *configurable* placeholders. The SAM ViT-B ``encoder.onnx`` and
  ``decoder.onnx`` weights are external assets and are **not** shipped with this repo;
  override :data:`DEFAULT_ENCODER_PATH` / :data:`DEFAULT_DECODER_PATH` (or set the
  environment variables below) to point at real weights.
* The mosaic block-size range mirrors :class:`MosaicProcessor` (min 4, max 128).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Model weights (external assets — configurable).                             #
# --------------------------------------------------------------------------- #

# Default location relative to the project root where users are expected to drop the
# pre-exported SAM ViT-B ONNX weights. These files are intentionally NOT created by
# the scaffold; they are supplied by the user.
MODELS_DIR: Path = Path(
    os.environ.get("MOSAIC_TOOL_MODELS_DIR", Path.cwd() / "models")
)

# Encoder/decoder ONNX paths. Override via environment for real deployments.
DEFAULT_ENCODER_PATH: str = os.environ.get(
    "MOSAIC_TOOL_ENCODER_PATH", str(MODELS_DIR / "sam_vit_b_encoder.onnx")
)
DEFAULT_DECODER_PATH: str = os.environ.get(
    "MOSAIC_TOOL_DECODER_PATH", str(MODELS_DIR / "sam_vit_b_decoder.onnx")
)

# SAM ViT-B resizes the long image side to this length before encoding.
SAM_INPUT_SIZE: int = 1024


# --------------------------------------------------------------------------- #
# Mosaic block-size range (mirrors MosaicProcessor.MIN_BLOCK / MAX_BLOCK).     #
# --------------------------------------------------------------------------- #

MIN_BLOCK_SIZE: int = 4
MAX_BLOCK_SIZE: int = 128
DEFAULT_BLOCK_SIZE: int = 16


def clamp_block_size(block_size: int) -> int:
    """Clamp ``block_size`` to ``[MIN_BLOCK_SIZE, MAX_BLOCK_SIZE]`` (Req 6.3)."""
    return max(MIN_BLOCK_SIZE, min(MAX_BLOCK_SIZE, int(block_size)))


# --------------------------------------------------------------------------- #
# Supported image formats (load + save).                                      #
# --------------------------------------------------------------------------- #

# Lower-case file extensions (including the leading dot) accepted for load/save.
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
)

# Human-readable filter suitable for a Qt file dialog (built in Task 4.3).
IMAGE_FILE_FILTER: str = (
    "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)"
)


# --------------------------------------------------------------------------- #
# Overlay / marker colors.                                                     #
# --------------------------------------------------------------------------- #

# RGBA tuples (0-255). Used by the canvas overlay (Task 4.1).
RGBAColor = tuple[int, int, int, int]


@dataclass(frozen=True)
class OverlayColors:
    """Colors for the mask contour overlay and prompt-point markers.

    * ``mask_contour`` — pink contour drawn around the predicted mask.
    * ``positive_marker`` — green marker for left-click positive prompts.
    * ``negative_marker`` — distinct (red) marker for right-click negative prompts.
    """

    mask_contour: RGBAColor = (255, 0, 200, 255)  # pink
    positive_marker: RGBAColor = (0, 220, 0, 255)  # green
    negative_marker: RGBAColor = (230, 20, 20, 255)  # red (distinct from positive)


DEFAULT_OVERLAY_COLORS: OverlayColors = OverlayColors()


# --------------------------------------------------------------------------- #
# Aggregate config object.                                                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AppConfig:
    """Immutable bundle of application configuration.

    Use :func:`default_config` for the standard defaults; construct directly to
    override (e.g. real model paths) in tests or at startup.
    """

    encoder_path: str = DEFAULT_ENCODER_PATH
    decoder_path: str = DEFAULT_DECODER_PATH
    sam_input_size: int = SAM_INPUT_SIZE
    min_block_size: int = MIN_BLOCK_SIZE
    max_block_size: int = MAX_BLOCK_SIZE
    default_block_size: int = DEFAULT_BLOCK_SIZE
    supported_extensions: tuple[str, ...] = SUPPORTED_IMAGE_EXTENSIONS
    colors: OverlayColors = field(default_factory=OverlayColors)


def default_config() -> AppConfig:
    """Return the standard :class:`AppConfig` with all defaults."""
    return AppConfig()
