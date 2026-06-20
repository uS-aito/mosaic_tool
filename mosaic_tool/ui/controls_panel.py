"""Controls panel: block-size control and a status/busy indicator (Task 4.2).

Presentational widget only. It holds no application state beyond its own widget
values, emits *intents* (the :pydata:`ControlsPanel.block_size_changed` signal),
and renders status updates pushed in via :meth:`ControlsPanel.set_status`.

Layering rules (see ``CLAUDE.md`` / design.md):
    * This module imports **PySide6** and :mod:`mosaic_tool.config` only.
    * It must **not** import ``app_layer`` or any ``domain`` service.

Because importing the controller's ``Status`` enum would violate the dependency
direction, this module defines its own lightweight :class:`PanelStatus` enum. The
wiring task (5.1) is responsible for translating the controller's status into one
of these values before calling :meth:`set_status`.
"""

from __future__ import annotations

from enum import Enum

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mosaic_tool.config import (
    DEFAULT_BLOCK_SIZE,
    MAX_BLOCK_SIZE,
    MIN_BLOCK_SIZE,
    clamp_block_size,
)

__all__ = ["PanelStatus", "ControlsPanel"]


class PanelStatus(Enum):
    """Lightweight, UI-local status states for the busy indicator.

    Deliberately decoupled from the application controller's ``Status`` enum to
    keep the UI layer free of an ``app_layer`` import. Task 5.1 maps the
    controller's status onto these values.

    Members:
        LOADING: The model/embedding is loading or computing (busy).
        BUSY: Generic busy state (alias semantics for LOADING-style work).
        INFERENCE: A segmentation prediction is in progress (busy).
        READY: Idle and ready for user interaction.
        ERROR: A non-fatal error occurred; surfaced to the user.
    """

    LOADING = "loading"
    BUSY = "busy"
    INFERENCE = "inference"
    READY = "ready"
    ERROR = "error"

    @property
    def is_busy(self) -> bool:
        """Whether this state represents in-progress work (not idle/error)."""
        return self in (PanelStatus.LOADING, PanelStatus.BUSY, PanelStatus.INFERENCE)


# Default human-readable text shown for each status when no override is given.
_DEFAULT_STATUS_TEXT: dict[PanelStatus, str] = {
    PanelStatus.LOADING: "Loading model…",
    PanelStatus.BUSY: "Working…",
    PanelStatus.INFERENCE: "Segmenting…",
    PanelStatus.READY: "Ready",
    PanelStatus.ERROR: "Error",
}


class ControlsPanel(QWidget):
    """Presentational controls: a block-size control plus a status indicator.

    Signals:
        block_size_changed(int): Emitted whenever the user changes the block-size
            control. The payload is the new, range-valid block size (Req 6.1, 6.2).

    The widget owns no app state beyond its widget values; it emits intents and
    reflects status pushed via :meth:`set_status`.
    """

    block_size_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # --- Block-size control (slider + spin box, kept in sync) ----------- #
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE)
        self._slider.setValue(DEFAULT_BLOCK_SIZE)
        self._slider.setObjectName("blockSizeSlider")

        self._spin = QSpinBox()
        self._spin.setRange(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE)
        self._spin.setValue(DEFAULT_BLOCK_SIZE)
        self._spin.setObjectName("blockSizeSpin")

        block_row = QHBoxLayout()
        block_row.addWidget(self._slider, stretch=1)
        block_row.addWidget(self._spin)

        block_form = QFormLayout()
        block_form.addRow("Block size", block_row)

        # --- Status / busy indicator --------------------------------------- #
        self._status_label = QLabel(_DEFAULT_STATUS_TEXT[PanelStatus.READY])
        self._status_label.setObjectName("statusLabel")
        self._status: PanelStatus = PanelStatus.READY
        self._apply_status_style(PanelStatus.READY)

        root = QVBoxLayout(self)
        root.addLayout(block_form)
        root.addWidget(self._status_label)

        # Wire up: keep slider/spin in sync and emit the public intent once. The
        # internal sync uses blockSignals so each user change emits exactly one
        # block_size_changed.
        self._slider.valueChanged.connect(self._on_slider_changed)
        self._spin.valueChanged.connect(self._on_spin_changed)

    # ------------------------------------------------------------------ #
    # Block-size control
    # ------------------------------------------------------------------ #
    def block_size(self) -> int:
        """Return the current block size (always range-valid)."""
        return int(self._spin.value())

    def set_block_size(self, value: int) -> None:
        """Programmatically set the block size, clamped to the valid range.

        Emits :pydata:`block_size_changed` if the effective value changes.
        """
        clamped = clamp_block_size(value)
        if clamped == self.block_size():
            return
        self._set_controls(clamped)
        self.block_size_changed.emit(clamped)

    def _on_slider_changed(self, value: int) -> None:
        clamped = clamp_block_size(value)
        self._set_controls(clamped)
        self.block_size_changed.emit(clamped)

    def _on_spin_changed(self, value: int) -> None:
        clamped = clamp_block_size(value)
        self._set_controls(clamped)
        self.block_size_changed.emit(clamped)

    def _set_controls(self, value: int) -> None:
        """Set both sub-controls to ``value`` without re-emitting their signals."""
        for widget in (self._slider, self._spin):
            blocked = widget.blockSignals(True)
            try:
                widget.setValue(value)
            finally:
                widget.blockSignals(blocked)

    # ------------------------------------------------------------------ #
    # Status / busy indicator
    # ------------------------------------------------------------------ #
    def set_status(self, state: PanelStatus, message: str = "") -> None:
        """Update the status indicator.

        Args:
            state: The :class:`PanelStatus` to display.
            message: Optional override text. When empty, a sensible default for
                ``state`` is shown.
        """
        self._status = state
        text = message if message else _DEFAULT_STATUS_TEXT[state]
        self._status_label.setText(text)
        self._apply_status_style(state)

    def status(self) -> PanelStatus:
        """Return the currently displayed status state."""
        return self._status

    def status_text(self) -> str:
        """Return the currently displayed status label text."""
        return self._status_label.text()

    def is_busy(self) -> bool:
        """Whether the indicator currently reflects in-progress work."""
        return self._status.is_busy

    def _apply_status_style(self, state: PanelStatus) -> None:
        """Apply a coarse visual style distinguishing busy / ready / error."""
        if state == PanelStatus.ERROR:
            color = "#c0392b"  # red
        elif state.is_busy:
            color = "#d35400"  # orange — busy
        else:
            color = "#1e7d32"  # green — ready
        self._status_label.setStyleSheet(f"color: {color};")
        # Expose state for stylesheet selectors / tooling without leaking widgets.
        self._status_label.setProperty("status", state.value)
