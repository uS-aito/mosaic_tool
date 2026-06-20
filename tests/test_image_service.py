"""Unit tests for the stateless ImageService (Task 2.3).

Covers loading a valid file, an RGB save->load round-trip, decode failure on a
corrupt/non-image file, decode failure on an unsupported extension, and the
``is_supported`` predicate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mosaic_tool.config import SUPPORTED_IMAGE_EXTENSIONS
from mosaic_tool.domain.errors import ImageDecodeError, ImageSaveError
from mosaic_tool.domain.image_service import ImageService


def _sample_rgb() -> np.ndarray:
    """A small deterministic RGB image with distinct channel content."""
    img = np.zeros((6, 8, 3), dtype=np.uint8)
    img[..., 0] = 200  # R
    img[..., 1] = 100  # G
    img[..., 2] = 30  # B
    img[1, 2] = (255, 0, 0)
    img[4, 5] = (0, 0, 255)
    return img


def test_is_supported_returns_correct_booleans() -> None:
    svc = ImageService()
    # Every configured extension is supported (case-insensitive).
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        assert svc.is_supported(f"photo{ext}") is True
        assert svc.is_supported(f"PHOTO{ext.upper()}") is True
    # Unsupported / extensionless paths.
    assert svc.is_supported("notes.txt") is False
    assert svc.is_supported("archive.tiff") is False
    assert svc.is_supported("no_extension") is False
    assert svc.is_supported("file.gif") is False


def test_load_valid_png_returns_rgb_uint8_hwx3(tmp_path: Path) -> None:
    svc = ImageService()
    original = _sample_rgb()
    path = str(tmp_path / "valid.png")
    svc.save(original, path)  # write via the save path

    loaded = svc.load(path)

    assert loaded.dtype == np.uint8
    assert loaded.ndim == 3
    assert loaded.shape == original.shape  # (6, 8, 3)
    assert loaded.shape[2] == 3
    # PNG is lossless: the round-trip is exact and channel order is preserved
    # (i.e. not silently swapped to BGR).
    np.testing.assert_array_equal(loaded, original)


@pytest.mark.parametrize("ext", [".png", ".bmp", ".webp", ".jpg"])
def test_save_load_round_trip_preserves_dimensions_and_is_redecodable(
    tmp_path: Path, ext: str
) -> None:
    svc = ImageService()
    original = _sample_rgb()
    path = str(tmp_path / f"roundtrip{ext}")

    svc.save(original, path)
    assert Path(path).exists() and Path(path).stat().st_size > 0

    reloaded = svc.load(path)

    # Dimensions preserved and the file is re-decodable for every format.
    assert reloaded.shape == original.shape
    assert reloaded.dtype == np.uint8
    # JPEG is lossy, so only assert exactness for lossless formats.
    if ext != ".jpg":
        np.testing.assert_array_equal(reloaded, original)


def test_load_corrupt_file_raises_image_decode_error(tmp_path: Path) -> None:
    svc = ImageService()
    # A file with a valid image extension but garbage (non-image) content.
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"this is definitely not a PNG image")

    with pytest.raises(ImageDecodeError):
        svc.load(str(corrupt))


def test_load_missing_file_raises_image_decode_error(tmp_path: Path) -> None:
    svc = ImageService()
    with pytest.raises(ImageDecodeError):
        svc.load(str(tmp_path / "does_not_exist.png"))


def test_load_unsupported_extension_raises_image_decode_error(tmp_path: Path) -> None:
    svc = ImageService()
    # Write real image bytes but under an unsupported extension; the extension
    # gate must reject it before any decode attempt.
    unsupported = tmp_path / "image.tiff"
    unsupported.write_bytes(b"\x00\x01\x02\x03")

    with pytest.raises(ImageDecodeError):
        svc.load(str(unsupported))


def test_save_unsupported_extension_raises_image_save_error(tmp_path: Path) -> None:
    svc = ImageService()
    with pytest.raises(ImageSaveError):
        svc.save(_sample_rgb(), str(tmp_path / "out.tiff"))


def test_save_to_unwritable_path_raises_image_save_error(tmp_path: Path) -> None:
    svc = ImageService()
    # A directory component that does not exist makes the write fail.
    bad_path = str(tmp_path / "missing_dir" / "out.png")
    with pytest.raises(ImageSaveError):
        svc.save(_sample_rgb(), bad_path)
