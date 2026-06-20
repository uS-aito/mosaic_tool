"""Main application window shell (Task 4.3).

:class:`MainWindow` is a *pure view*: it builds the menu/toolbar, registers key
bindings, and shows the file open/save dialogs, but it contains **no** application
or domain logic. Every user intent is forwarded to interested parties as a Qt
signal, and the controller (wired up later in Task 5.1) decides what to do.

Design constraints (see ``.kiro/specs/interactive-mosaic-tool/design.md``):

* UI layer may import :mod:`PySide6` and :mod:`mosaic_tool.config` only. It must
  not import the controller, the application layer, the domain services, or the
  sibling widgets (``ImageCanvas`` / ``ControlsPanel``). The canvas and side panel
  are injected as plain :class:`~PySide6.QtWidgets.QWidget` objects via setters so
  this module stays decoupled from those (parallel-built) widgets.
* Dialog calls are funneled through small overridable methods
  (:meth:`_ask_open_path` / :meth:`_ask_save_path`) so tests can stub the native
  file dialogs without a display.

Signals (intents emitted to the controller):

* ``open_requested(str)`` — user chose a file to open (Req 1.1, 8.1).
* ``save_requested(str)`` — user chose a destination to save to (Req 8.1).
* ``apply_requested()`` — Space: confirm/apply the current mask (Req 5.1).
* ``undo_requested()`` — Ctrl+Z: undo the most recent operation (Req 4.6/7.1).
* ``clear_requested()`` — Esc: clear the current selection (Req 4.5).
* ``reset_requested()`` — Ctrl+R: reset to the originally loaded image (Req 7.3).
"""

from __future__ import annotations

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QToolBar,
    QWidget,
)
from PySide6.QtCore import Qt, Signal

from mosaic_tool import config

#: Base text shown in the title bar (without file name / dirty indicator).
_APP_TITLE = "Interactive Mosaic Tool"

#: Leading marker that flags unsaved changes in the window title (Req 8.2).
_DIRTY_MARK = "*"


class MainWindow(QMainWindow):
    """Top-level window shell: menus, toolbar, shortcuts, dialogs, title.

    The window owns no authoritative state beyond presentation details (the
    current file path and dirty flag used to render the title). It emits intent
    signals; a controller connects to them and drives the session.
    """

    # --- Intent signals (emitted to the controller) ----------------------- #
    open_requested = Signal(str)
    save_requested = Signal(str)
    apply_requested = Signal()
    undo_requested = Signal()
    clear_requested = Signal()
    reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Presentation-only state backing the window title.
        self._current_path: str | None = None
        self._dirty: bool = False

        self._build_actions()
        self._build_menus()
        self._build_toolbar()

        self._refresh_title()

    # ------------------------------------------------------------------ #
    # Construction helpers.                                               #
    # ------------------------------------------------------------------ #
    def _build_actions(self) -> None:
        """Create the QActions and bind their keyboard shortcuts.

        Actions are stored as attributes so the controller (and tests) can
        enable/disable or trigger them directly.
        """
        self.open_action = QAction("&Open…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)  # Ctrl+O
        self.open_action.triggered.connect(self._on_open)

        self.save_action = QAction("&Save…", self)
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)  # Ctrl+S
        self.save_action.triggered.connect(self._on_save)

        self.apply_action = QAction("&Apply Mosaic", self)
        self.apply_action.setShortcut(QKeySequence(Qt.Key.Key_Space))
        self.apply_action.triggered.connect(self.apply_requested.emit)

        self.undo_action = QAction("&Undo", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)  # Ctrl+Z
        self.undo_action.triggered.connect(self.undo_requested.emit)

        self.clear_action = QAction("&Clear Selection", self)
        self.clear_action.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        self.clear_action.triggered.connect(self.clear_requested.emit)

        self.reset_action = QAction("&Reset Image", self)
        self.reset_action.setShortcut(QKeySequence("Ctrl+R"))
        self.reset_action.triggered.connect(self.reset_requested.emit)

        # Make shortcuts fire regardless of which child widget has focus.
        for action in self._all_actions():
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            self.addAction(action)

    def _all_actions(self) -> tuple[QAction, ...]:
        return (
            self.open_action,
            self.save_action,
            self.apply_action,
            self.undo_action,
            self.clear_action,
            self.reset_action,
        )

    def _build_menus(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("&File")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.save_action)

        edit_menu = menu_bar.addMenu("&Edit")
        edit_menu.addAction(self.apply_action)
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.clear_action)
        edit_menu.addAction(self.reset_action)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main", self)
        toolbar.setObjectName("main_toolbar")
        toolbar.addAction(self.open_action)
        toolbar.addAction(self.save_action)
        toolbar.addSeparator()
        toolbar.addAction(self.apply_action)
        toolbar.addAction(self.undo_action)
        toolbar.addAction(self.clear_action)
        toolbar.addAction(self.reset_action)
        self.addToolBar(toolbar)
        self.toolbar = toolbar

    # ------------------------------------------------------------------ #
    # Widget hosting (injected by Task 5.1 — generic QWidget params).     #
    # ------------------------------------------------------------------ #
    def set_central_widget(self, widget: QWidget) -> None:
        """Host the central canvas widget (e.g. ``ImageCanvas``).

        Accepts a plain :class:`QWidget`; this module never imports the concrete
        canvas type, keeping the shell decoupled.
        """
        self.setCentralWidget(widget)

    def set_side_panel(self, widget: QWidget) -> None:
        """Host the side controls widget (e.g. ``ControlsPanel``) in a dock."""
        from PySide6.QtWidgets import QDockWidget

        dock = QDockWidget("Controls", self)
        dock.setObjectName("controls_dock")
        dock.setWidget(widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.side_panel_dock = dock

    # ------------------------------------------------------------------ #
    # File dialogs (overridable for testing).                            #
    # ------------------------------------------------------------------ #
    def _ask_open_path(self) -> str | None:
        """Prompt for a file to open; return the path or ``None`` if cancelled.

        Override or monkeypatch in tests to bypass the native dialog.
        """
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            config.IMAGE_FILE_FILTER,
        )
        return path or None

    def _ask_save_path(self) -> str | None:
        """Prompt for a destination to save to; return the path or ``None``."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "",
            config.IMAGE_FILE_FILTER,
        )
        return path or None

    # ------------------------------------------------------------------ #
    # Action handlers.                                                    #
    # ------------------------------------------------------------------ #
    def _on_open(self) -> None:
        path = self._ask_open_path()
        if path:
            self.open_requested.emit(path)

    def _on_save(self) -> None:
        path = self._ask_save_path()
        if path:
            self.save_requested.emit(path)

    # ------------------------------------------------------------------ #
    # Window title / dirty indicator (Req 8.2).                           #
    # ------------------------------------------------------------------ #
    def set_window_title_for(self, path: str | None) -> None:
        """Record the current file path and refresh the window title."""
        self._current_path = path or None
        self._refresh_title()

    def set_dirty(self, dirty: bool) -> None:
        """Flag/clear unsaved changes and refresh the title (Req 8.2)."""
        self._dirty = bool(dirty)
        self._refresh_title()

    def is_dirty(self) -> bool:
        """Return whether the window currently reflects unsaved changes."""
        return self._dirty

    def _refresh_title(self) -> None:
        if self._current_path is not None:
            from pathlib import Path

            name = Path(self._current_path).name
            title = f"{name} - {_APP_TITLE}"
        else:
            title = _APP_TITLE
        if self._dirty:
            title = f"{_DIRTY_MARK}{title}"
        self.setWindowTitle(title)
