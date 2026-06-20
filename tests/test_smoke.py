"""Smoke tests for the project scaffold (Task 1.1).

These assert that the package layout imports cleanly and that the configuration
defaults are importable and well-formed. They keep the suite green on the otherwise
empty greenfield project.
"""

from __future__ import annotations

import importlib


def test_top_level_package_imports() -> None:
    pkg = importlib.import_module("mosaic_tool")
    assert pkg.__version__


def test_layer_packages_import() -> None:
    for module in (
        "mosaic_tool.domain",
        "mosaic_tool.app_layer",
        "mosaic_tool.ui",
        "mosaic_tool.app",
        "mosaic_tool.app.main",
    ):
        assert importlib.import_module(module) is not None


def test_config_block_size_range() -> None:
    from mosaic_tool import config

    assert config.MIN_BLOCK_SIZE == 4
    assert config.MAX_BLOCK_SIZE == 128
    assert config.MIN_BLOCK_SIZE <= config.DEFAULT_BLOCK_SIZE <= config.MAX_BLOCK_SIZE


def test_config_block_size_clamping() -> None:
    from mosaic_tool import config

    assert config.clamp_block_size(0) == config.MIN_BLOCK_SIZE
    assert config.clamp_block_size(9999) == config.MAX_BLOCK_SIZE
    assert config.clamp_block_size(16) == 16


def test_config_model_paths_present() -> None:
    from mosaic_tool import config

    assert config.DEFAULT_ENCODER_PATH
    assert config.DEFAULT_DECODER_PATH
    assert config.DEFAULT_ENCODER_PATH != config.DEFAULT_DECODER_PATH


def test_config_supported_formats() -> None:
    from mosaic_tool import config

    exts = config.SUPPORTED_IMAGE_EXTENSIONS
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        assert ext in exts


def test_config_overlay_colors_distinct() -> None:
    from mosaic_tool.config import DEFAULT_OVERLAY_COLORS

    colors = DEFAULT_OVERLAY_COLORS
    # Three distinct colors: pink mask contour, green positive, distinct negative.
    assert colors.mask_contour != colors.positive_marker
    assert colors.positive_marker != colors.negative_marker
    assert colors.mask_contour != colors.negative_marker


def test_default_config_bundle() -> None:
    from mosaic_tool.config import default_config

    cfg = default_config()
    assert cfg.min_block_size == 4
    assert cfg.max_block_size == 128
    assert cfg.encoder_path
    assert cfg.colors.positive_marker == (0, 220, 0, 255)
