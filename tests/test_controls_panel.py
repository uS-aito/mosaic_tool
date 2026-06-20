"""Tests for the presentational ControlsPanel widget (Task 4.2).

Run headless via the Qt ``offscreen`` platform plugin (forced below so the suite
needs no display server).
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from mosaic_tool.config import (
    DEFAULT_BLOCK_SIZE,
    MAX_BLOCK_SIZE,
    MIN_BLOCK_SIZE,
)
from mosaic_tool.ui.controls_panel import ControlsPanel, PanelStatus


@pytest.fixture()
def panel(qtbot) -> ControlsPanel:
    widget = ControlsPanel()
    qtbot.addWidget(widget)
    return widget


# --------------------------------------------------------------------------- #
# Block-size control
# --------------------------------------------------------------------------- #
def test_default_block_size(panel: ControlsPanel) -> None:
    assert panel.block_size() == DEFAULT_BLOCK_SIZE


def test_slider_change_emits_signal_with_new_value(
    qtbot, panel: ControlsPanel
) -> None:
    target = DEFAULT_BLOCK_SIZE + 8
    with qtbot.waitSignal(panel.block_size_changed, timeout=1000) as blocker:
        panel._slider.setValue(target)
    assert blocker.args == [target]
    assert panel.block_size() == target


def test_spin_change_emits_signal_and_syncs_slider(
    qtbot, panel: ControlsPanel
) -> None:
    target = 32
    with qtbot.waitSignal(panel.block_size_changed, timeout=1000) as blocker:
        panel._spin.setValue(target)
    assert blocker.args == [target]
    # Slider stays in sync with the spin box.
    assert panel._slider.value() == target


def test_set_block_size_clamps_and_emits(qtbot, panel: ControlsPanel) -> None:
    with qtbot.waitSignal(panel.block_size_changed, timeout=1000) as blocker:
        panel.set_block_size(9999)
    assert blocker.args == [MAX_BLOCK_SIZE]
    assert panel.block_size() == MAX_BLOCK_SIZE


def test_control_respects_range(panel: ControlsPanel) -> None:
    assert panel._slider.minimum() == MIN_BLOCK_SIZE
    assert panel._slider.maximum() == MAX_BLOCK_SIZE
    assert panel._spin.minimum() == MIN_BLOCK_SIZE
    assert panel._spin.maximum() == MAX_BLOCK_SIZE
    # Out-of-range values are pinned by the widget range.
    panel._spin.setValue(MAX_BLOCK_SIZE + 500)
    assert panel.block_size() == MAX_BLOCK_SIZE
    panel._spin.setValue(MIN_BLOCK_SIZE - 500)
    assert panel.block_size() == MIN_BLOCK_SIZE


def test_no_signal_when_value_unchanged(qtbot, panel: ControlsPanel) -> None:
    # set_block_size to the existing default must not emit.
    received: list[int] = []
    panel.block_size_changed.connect(received.append)
    panel.set_block_size(DEFAULT_BLOCK_SIZE)
    assert received == []


# --------------------------------------------------------------------------- #
# Status / busy indicator
# --------------------------------------------------------------------------- #
def test_default_status_is_ready(panel: ControlsPanel) -> None:
    assert panel.status() == PanelStatus.READY
    assert panel.is_busy() is False


def test_set_status_switches_between_busy_and_ready(panel: ControlsPanel) -> None:
    panel.set_status(PanelStatus.READY)
    ready_text = panel.status_text()
    assert panel.is_busy() is False

    panel.set_status(PanelStatus.LOADING)
    busy_text = panel.status_text()
    assert panel.is_busy() is True
    # Observably different label text between busy and ready.
    assert busy_text != ready_text

    panel.set_status(PanelStatus.READY)
    assert panel.is_busy() is False
    assert panel.status_text() == ready_text


@pytest.mark.parametrize(
    "state, busy",
    [
        (PanelStatus.LOADING, True),
        (PanelStatus.BUSY, True),
        (PanelStatus.INFERENCE, True),
        (PanelStatus.READY, False),
        (PanelStatus.ERROR, False),
    ],
)
def test_status_busy_classification(
    panel: ControlsPanel, state: PanelStatus, busy: bool
) -> None:
    panel.set_status(state)
    assert panel.status() is state
    assert panel.is_busy() is busy


def test_set_status_custom_message(panel: ControlsPanel) -> None:
    panel.set_status(PanelStatus.ERROR, "weights missing")
    assert panel.status_text() == "weights missing"
    assert panel.status() == PanelStatus.ERROR
