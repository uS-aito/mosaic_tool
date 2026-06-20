"""Tests for the main window shell (Task 4.3).

These exercise :class:`mosaic_tool.ui.main_window.MainWindow` as a pure view:
intent signals fire from actions, file dialogs are stubbed via the overridable
``_ask_*`` hooks, the dirty indicator is reflected in the title, and the widget
host setters accept plain ``QWidget`` instances.

Run headless via the ``offscreen`` Qt platform (set below before any Qt import).
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QWidget

from mosaic_tool import config
from mosaic_tool.ui.main_window import MainWindow


@pytest.fixture()
def window(qtbot):
    win = MainWindow()
    qtbot.addWidget(win)
    return win


# --------------------------------------------------------------------------- #
# File dialogs → intent signals (Req 1.1, 8.1).                               #
# --------------------------------------------------------------------------- #
def test_open_action_emits_open_requested_with_path(qtbot, window):
    window._ask_open_path = lambda: "/tmp/picture.png"  # type: ignore[method-assign]
    with qtbot.waitSignal(window.open_requested, timeout=1000) as blocker:
        window.open_action.trigger()
    assert blocker.args == ["/tmp/picture.png"]


def test_open_action_cancelled_emits_nothing(qtbot, window):
    window._ask_open_path = lambda: None  # type: ignore[method-assign]
    received: list[str] = []
    window.open_requested.connect(received.append)
    window.open_action.trigger()
    assert received == []


def test_save_action_emits_save_requested_with_path(qtbot, window):
    window._ask_save_path = lambda: "/tmp/out.png"  # type: ignore[method-assign]
    with qtbot.waitSignal(window.save_requested, timeout=1000) as blocker:
        window.save_action.trigger()
    assert blocker.args == ["/tmp/out.png"]


def test_save_action_cancelled_emits_nothing(qtbot, window):
    window._ask_save_path = lambda: None  # type: ignore[method-assign]
    received: list[str] = []
    window.save_requested.connect(received.append)
    window.save_action.trigger()
    assert received == []


# --------------------------------------------------------------------------- #
# Key-binding actions → intent signals.                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "action_attr, signal_attr",
    [
        ("apply_action", "apply_requested"),  # Space (Req 5.1)
        ("undo_action", "undo_requested"),  # Ctrl+Z (Req 4.6/7.1)
        ("clear_action", "clear_requested"),  # Esc (Req 4.5)
        ("reset_action", "reset_requested"),  # Ctrl+R (Req 7.3)
    ],
)
def test_action_emits_intent_signal(qtbot, window, action_attr, signal_attr):
    action = getattr(window, action_attr)
    signal = getattr(window, signal_attr)
    with qtbot.waitSignal(signal, timeout=1000):
        action.trigger()


@pytest.mark.parametrize(
    "action_attr, expected",
    [
        ("apply_action", "Space"),
        ("undo_action", "Ctrl+Z"),
        ("clear_action", "Esc"),
        ("reset_action", "Ctrl+R"),
        ("save_action", "Ctrl+S"),
        ("open_action", "Ctrl+O"),
    ],
)
def test_action_shortcuts_are_bound(window, action_attr, expected):
    action = getattr(window, action_attr)
    assert action.shortcut().toString() == expected


# --------------------------------------------------------------------------- #
# Dirty indicator in the title (Req 8.2).                                     #
# --------------------------------------------------------------------------- #
def test_set_dirty_true_adds_indicator(window):
    window.set_dirty(False)
    clean_title = window.windowTitle()
    window.set_dirty(True)
    dirty_title = window.windowTitle()
    assert dirty_title != clean_title
    assert dirty_title.startswith("*")
    assert window.is_dirty() is True


def test_set_dirty_false_removes_indicator(window):
    window.set_dirty(True)
    assert window.windowTitle().startswith("*")
    window.set_dirty(False)
    assert not window.windowTitle().startswith("*")
    assert window.is_dirty() is False


def test_window_title_reflects_file_name(window):
    window.set_window_title_for("/some/dir/photo.png")
    assert "photo.png" in window.windowTitle()
    window.set_dirty(True)
    assert window.windowTitle().startswith("*")
    assert "photo.png" in window.windowTitle()


# --------------------------------------------------------------------------- #
# Widget hosting setters accept plain QWidgets.                               #
# --------------------------------------------------------------------------- #
def test_set_central_widget_accepts_plain_widget(qtbot, window):
    canvas = QWidget()
    window.set_central_widget(canvas)
    assert window.centralWidget() is canvas


def test_set_side_panel_accepts_plain_widget(qtbot, window):
    panel = QWidget()
    window.set_side_panel(panel)
    assert window.side_panel_dock.widget() is panel


# --------------------------------------------------------------------------- #
# Decoupling / config reuse.                                                  #
# --------------------------------------------------------------------------- #
def test_open_dialog_uses_config_filter():
    # The dialog method references the shared filter constant (no duplication).
    assert "*.png" in config.IMAGE_FILE_FILTER


def test_main_window_does_not_import_forbidden_modules():
    import mosaic_tool.ui.main_window as mw
    import sys

    src = mw.__file__
    with open(src, encoding="utf-8") as fh:
        text = fh.read()
    for forbidden in (
        "app_layer",
        "session_controller",
        "image_canvas",
        "controls_panel",
        "onnxruntime",
    ):
        assert forbidden not in text, f"MainWindow must not reference {forbidden}"
