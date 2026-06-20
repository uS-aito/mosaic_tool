"""Coordinate transforms between image-pixel and SAM model space (Task 2.1).

The :class:`CoordinateMapper` is the single source of truth for the SAM ViT-B
longest-side resize used before decoding. SAM rescales the longer image side to
:data:`~mosaic_tool.config.SAM_INPUT_SIZE` (1024) and the decoder expects prompt
coordinates expressed in that resized frame.

The transform is the standard SAM longest-side resize:

    scale = SAM_INPUT_SIZE / max(H, W)
    resized = original * scale

This module is Qt-agnostic and free of inference dependencies: it imports only
``numpy``, the shared domain types, and :mod:`mosaic_tool.config`. It must not
import PySide6 or onnxruntime.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from mosaic_tool.config import SAM_INPUT_SIZE
from mosaic_tool.domain.types import PromptPoint

# Decoder point arrays are always float32 (see the SAM decoder feed in design.md).
PointCoords = npt.NDArray[np.float32]  # (1, N, 2)
PointLabels = npt.NDArray[np.float32]  # (1, N)


class CoordinateMapper:
    """Single source of truth for image <-> SAM 1024-resized coordinate transforms.

    All methods are static: the mapper holds no state. The resize/normalize scale
    parameters are derived from :data:`SAM_INPUT_SIZE` here so every layer shares
    one definition of the image <-> model transform.
    """

    #: Longest image side after SAM resize (pixels). Mirrors ``config.SAM_INPUT_SIZE``.
    INPUT_SIZE: int = SAM_INPUT_SIZE

    @staticmethod
    def resize_scale(image_size: tuple[int, int]) -> float:
        """Return the longest-side resize scale for ``image_size`` ``(H, W)``.

        ``scale = SAM_INPUT_SIZE / max(H, W)``. This is the single source of truth
        for the image -> model-space factor; multiply image-pixel coordinates by it
        to obtain coordinates in the 1024-resized frame.
        """
        height, width = image_size
        longest_side = max(int(height), int(width))
        if longest_side <= 0:
            raise ValueError(f"image_size must be positive, got {image_size!r}")
        return float(SAM_INPUT_SIZE) / float(longest_side)

    @staticmethod
    def to_model_space(
        points: list[PromptPoint],
        image_size: tuple[int, int],
    ) -> tuple[PointCoords, PointLabels]:
        """Convert image-pixel prompt points into the SAM decoder feed arrays.

        Parameters
        ----------
        points:
            Non-empty list of labeled clicks in image-pixel coordinates.
        image_size:
            Original image size as ``(H, W)``.

        Returns
        -------
        (point_coords, point_labels):
            ``point_coords`` has shape ``(1, N, 2)`` ``float32`` in the
            1024-resized frame; ``point_labels`` has shape ``(1, N)`` ``float32``
            with ``PromptLabel.POSITIVE -> 1.0`` and ``PromptLabel.NEGATIVE -> 0.0``.

        Notes
        -----
        With a single batch entry SAM does not require padding points, so none are
        added here. (Padding points, if introduced, carry coordinate ``(0, 0)`` and
        label ``-1``.)
        """
        if not points:
            raise ValueError("to_model_space requires a non-empty points list")

        scale = CoordinateMapper.resize_scale(image_size)

        # (N, 2) in image-pixel space, then scale into the 1024-resized frame.
        coords = np.array(
            [(p.x, p.y) for p in points], dtype=np.float32
        )
        coords *= np.float32(scale)
        point_coords: PointCoords = coords[np.newaxis, :, :]

        labels = np.array(
            [float(int(p.label)) for p in points], dtype=np.float32
        )
        point_labels: PointLabels = labels[np.newaxis, :]

        return point_coords, point_labels

    @staticmethod
    def in_bounds(x: float, y: float, image_size: tuple[int, int]) -> bool:
        """Return whether ``(x, y)`` lies within the image (Req 3.5).

        ``image_size`` is ``(H, W)``. A point is in bounds when ``0 <= x < W`` and
        ``0 <= y < H``; the right/bottom edges (``x == W`` or ``y == H``) are out of
        range since valid pixel indices are ``[0, W)`` / ``[0, H)``.
        """
        height, width = image_size
        return 0.0 <= x < float(width) and 0.0 <= y < float(height)


__all__ = [
    "CoordinateMapper",
    "PointCoords",
    "PointLabels",
]
