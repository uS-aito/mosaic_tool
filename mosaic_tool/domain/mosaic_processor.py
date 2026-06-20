"""Mosaic pixelation and non-destructive compositing (Task 2.2).

The :class:`MosaicProcessor` is a pure, Qt-agnostic domain service. It pixelates a
masked region of an image and composites an ordered stack of :class:`AppliedMosaic`
over an original image. The *same* deterministic ``composite`` code path produces
both the on-screen display image and the flattened save output (design: deferred /
non-destructive compositing model).

Key guarantees (design "Service Interface" + Requirement 5.6):

* ``apply`` returns a NEW array and never mutates its inputs.
* Pixels where ``mask`` is ``False`` are bit-identical to the input image.
* The mosaic is computed by downscaling the mask's bounding box by ``1 / block``
  and upscaling back with nearest-neighbor sampling, then selected only where the
  mask is ``True`` via ``np.where(mask[..., None], mosaicked, image)``.
* An empty (all-``False``) mask returns the input unchanged (a copy).

This module depends only on ``numpy`` and existing domain types/config; it imports
no PySide6 or onnxruntime.
"""

from __future__ import annotations

import numpy as np

from .. import config
from .types import AppliedMosaic, ImageRGB, MaskBool


class MosaicProcessor:
    """Pixelate a single masked region and composite a stack of mosaics.

    Stateless: every method is a pure function of its arguments (``clamp_block`` is
    a ``staticmethod``; ``apply``/``composite`` hold no instance state).
    """

    # Mirrors config.MIN_BLOCK_SIZE / MAX_BLOCK_SIZE; kept here so callers can read
    # the bounds off the processor as documented in the design interface.
    MIN_BLOCK: int = config.MIN_BLOCK_SIZE
    MAX_BLOCK: int = config.MAX_BLOCK_SIZE

    @staticmethod
    def clamp_block(block_size: int) -> int:
        """Clamp ``block_size`` to ``[MIN_BLOCK, MAX_BLOCK]`` (Req 6.3).

        Delegates to :func:`config.clamp_block_size` so the valid range has a single
        source of truth.
        """
        return config.clamp_block_size(block_size)

    def apply(
        self, image: ImageRGB, mask: MaskBool, block_size: int
    ) -> ImageRGB:
        """Return a new image with the masked region pixelated (Req 5.1, 5.2, 5.6).

        The mosaic is built from the mask's bounding-box crop (for efficiency),
        downscaled by ``1 / block`` and upscaled back with nearest-neighbor
        sampling, then composited only where ``mask`` is ``True``. Pixels where
        ``mask`` is ``False`` are bit-identical to ``image``. Inputs are never
        mutated.

        An empty (all-``False``) mask returns a copy of ``image`` unchanged.
        """
        if mask.shape != image.shape[:2]:
            raise ValueError(
                f"mask shape {mask.shape!r} does not match image "
                f"spatial shape {image.shape[:2]!r}"
            )

        block = self.clamp_block(block_size)

        # Empty mask: nothing to pixelate. Return a copy so the caller never gets a
        # view aliasing the input (which it must not mutate).
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return image.copy()

        # Bounding box of the masked region (inclusive bounds -> +1 for the slice).
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1

        crop = image[y0:y1, x0:x1]
        mosaicked_crop = self._pixelate(crop, block)

        # Composite the mosaicked crop back into a fresh copy of the image, but only
        # where the mask is True. Slicing the boolean mask to the bounding box keeps
        # the np.where confined to the crop while leaving all other pixels identical.
        result = image.copy()
        crop_mask = mask[y0:y1, x0:x1]
        result[y0:y1, x0:x1] = np.where(
            crop_mask[..., None], mosaicked_crop, crop
        )
        return result

    def composite(
        self, original: ImageRGB, mosaics: list[AppliedMosaic]
    ) -> ImageRGB:
        """Fold :meth:`apply` over ``mosaics`` starting from ``original``.

        Later mosaics layer over earlier ones (order preserved). ``composite``
        with an empty list returns a *copy* of ``original``. This deterministic
        fold produces both the on-screen display image and the flattened save
        output (design: deferred compositing).
        """
        result = original.copy()
        for mosaic in mosaics:
            result = self.apply(result, mosaic.mask, mosaic.block_size)
        return result

    @staticmethod
    def _pixelate(crop: ImageRGB, block: int) -> ImageRGB:
        """Pixelate ``crop`` by downscaling by ``1 / block`` then nearest-upscaling.

        Pure NumPy nearest-neighbor sampling: each output pixel takes the value of
        the top-left source pixel of its ``block x block`` cell. This is fully
        deterministic and dependency-free, matching the design's "downscale by
        ``1/block``, upscale with nearest-neighbor" rule.
        """
        h, w = crop.shape[:2]

        # Source row/column index for each output pixel: the start of its block,
        # clamped to the last valid index. Using the block's top-left source pixel
        # is equivalent to a 1/block downscale followed by a nearest-neighbor
        # upscale, and covers crops whose size is not a multiple of ``block``.
        row_src = np.minimum(np.arange(h) // block * block, h - 1)
        col_src = np.minimum(np.arange(w) // block * block, w - 1)

        # Advanced indexing broadcasts the per-axis source indices over the crop,
        # replicating each block's representative pixel across the block.
        return crop[row_src[:, None], col_src[None, :]]


__all__ = ["MosaicProcessor"]
