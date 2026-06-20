"""Interactive image canvas (Task 4.1).

``ImageCanvas`` is a ``QGraphicsView`` / ``QGraphicsScene`` widget that renders the
composited display image, a pink mask-contour overlay, and green/red prompt
markers, and captures clicks (left = positive, right = negative), zoom (wheel),
and pan. It holds **no authoritative application state**: it renders exactly what
it is told via :meth:`set_image` / :meth:`set_mask` / :meth:`set_points` and emits
intents via :attr:`positive_point_clicked` / :attr:`negative_point_clicked`.

Layer boundary
--------------
This module belongs to the UI layer. It imports only PySide6 plus
:mod:`mosaic_tool.config` (overlay colors) and :mod:`mosaic_tool.domain.types`
(``PromptLabel`` and array aliases). It must NOT import ``app_layer`` or any
domain service, nor onnxruntime.

Coordinates
-----------
* The scene coordinate system is set to the *image pixel* space (the scene rect is
  ``(0, 0, W, H)`` and the pixmap is placed at the origin). Mapping a viewport
  click through :meth:`mapToScene` therefore yields image-pixel coordinates
  directly, independent of the current zoom/pan transform (Req 1.3, 3.5).
* Zoom and pan only mutate the *view transform*; the numpy array handed to
  :meth:`set_image` is never modified (Req 1.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

from mosaic_tool.config import DEFAULT_OVERLAY_COLORS, OverlayColors
from mosaic_tool.domain.types import ImageRGB, MaskBool, PromptLabel

__all__ = ["CanvasPoint", "ImageCanvas"]


@dataclass(frozen=True)
class CanvasPoint:
    """A prompt point to render, in image-pixel coordinates."""

    x: float
    y: float
    label: PromptLabel


def _rgba_to_qcolor(rgba: tuple[int, int, int, int]) -> QColor:
    """Convert an RGBA 0-255 tuple (config color) to a :class:`QColor`."""
    r, g, b, a = rgba
    return QColor(r, g, b, a)


# Radius (in image-pixel/scene units) of a prompt marker dot.
_MARKER_RADIUS: float = 6.0
# Zoom factor applied per wheel notch.
_ZOOM_STEP: float = 1.25
_MIN_SCALE: float = 0.05
_MAX_SCALE: float = 40.0


class ImageCanvas(QGraphicsView):
    """Renders the display image + overlays and emits click intents.

    Signals
    -------
    positive_point_clicked(float, float)
        Emitted on a LEFT click inside the image, with image-pixel ``(x, y)``.
    negative_point_clicked(float, float)
        Emitted on a RIGHT click inside the image, with image-pixel ``(x, y)``.
    point_clicked(float, float, int)
        Convenience combined signal carrying ``(x, y, label)`` where ``label`` is
        the integer value of :class:`~mosaic_tool.domain.types.PromptLabel`.
    """

    positive_point_clicked = Signal(float, float)
    negative_point_clicked = Signal(float, float)
    point_clicked = Signal(float, float, int)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        colors: OverlayColors = DEFAULT_OVERLAY_COLORS,
    ) -> None:
        super().__init__(parent)
        self._colors = colors

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # Rendered items (None until first set).
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._mask_item: QGraphicsPathItem | None = None
        self._marker_items: list[QGraphicsEllipseItem] = []

        # Authoritative image size (None until an image is set).
        self._image_size: tuple[int, int] | None = None  # (H, W)

        # Manual middle-button pan state (view-position in viewport pixels).
        self._panning: bool = False
        self._pan_anchor: QPointF | None = None

        # View configuration: high-quality rendering.
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        # Left click is reserved for positive prompts, so the built-in
        # ScrollHandDrag (which pans with the left button) is disabled; panning
        # is handled manually via the middle button (see mouse handlers).
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    # ------------------------------------------------------------------ #
    # Public render API (driven by controller signals).                  #
    # ------------------------------------------------------------------ #

    def set_image(self, image: ImageRGB) -> None:
        """Display ``image`` (numpy RGB ``uint8`` ``(H, W, 3)``), fit to view.

        The image is copied into a :class:`QImage`/:class:`QPixmap`; the input
        numpy array is never retained or mutated. Fitting preserves the aspect
        ratio (Req 1.2).
        """
        pixmap = self._image_to_pixmap(image)
        h, w = int(image.shape[0]), int(image.shape[1])
        self._image_size = (h, w)

        if self._pixmap_item is None:
            self._pixmap_item = QGraphicsPixmapItem(pixmap)
            self._pixmap_item.setZValue(0)
            self._scene.addItem(self._pixmap_item)
        else:
            self._pixmap_item.setPixmap(pixmap)
        self._pixmap_item.setOffset(0, 0)

        # Scene rect == image-pixel space, so scene coords == image coords.
        self._scene.setSceneRect(QRectF(0, 0, w, h))
        self._fit_image()

    def set_mask(self, mask: MaskBool | None) -> None:
        """Draw ``mask`` as a pink contour overlay; ``None`` clears it.

        The contour is the set of mask-boundary edges (a true cell adjacent to a
        false cell or the image border), drawn as outlines only — never filled —
        so the underlying pixels stay visible (Req 3.2, 4.3).
        """
        # Clear any existing overlay first.
        if self._mask_item is not None:
            self._scene.removeItem(self._mask_item)
            self._mask_item = None

        if mask is None:
            return

        path = self._mask_contour_path(np.asarray(mask, dtype=bool))
        if path.isEmpty():
            return

        pen = QPen(_rgba_to_qcolor(self._colors.mask_contour))
        pen.setWidthF(2.0)
        pen.setCosmetic(True)  # constant on-screen width regardless of zoom
        item = QGraphicsPathItem(path)
        item.setPen(pen)
        item.setBrush(QBrush(Qt.BrushStyle.NoBrush))  # outline only
        item.setZValue(1)
        self._scene.addItem(item)
        self._mask_item = item

    def set_points(self, points: list[CanvasPoint]) -> None:
        """Render prompt markers: green for positive, red for negative.

        Marker colors come from the configured :class:`OverlayColors` so positive
        and negative are visually distinct (Req 3.3, 4.4).
        """
        for item in self._marker_items:
            self._scene.removeItem(item)
        self._marker_items.clear()

        for point in points:
            color = (
                self._colors.positive_marker
                if point.label is PromptLabel.POSITIVE
                else self._colors.negative_marker
            )
            qcolor = _rgba_to_qcolor(color)
            r = _MARKER_RADIUS
            item = QGraphicsEllipseItem(
                point.x - r, point.y - r, 2 * r, 2 * r
            )
            item.setBrush(QBrush(qcolor))
            outline = QPen(QColor(255, 255, 255, 255))
            outline.setWidthF(1.5)
            outline.setCosmetic(True)
            item.setPen(outline)
            item.setZValue(2)
            self._scene.addItem(item)
            self._marker_items.append(item)

    def clear_overlays(self) -> None:
        """Remove the mask contour and all markers (keeps the image)."""
        self.set_mask(None)
        self.set_points([])

    @property
    def image_size(self) -> tuple[int, int] | None:
        """The current image size as ``(H, W)`` or ``None`` if unset."""
        return self._image_size

    # ------------------------------------------------------------------ #
    # Conversion + geometry helpers.                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _image_to_pixmap(image: ImageRGB) -> QPixmap:
        """Convert a numpy RGB ``uint8`` array to a :class:`QPixmap` (a copy)."""
        arr = np.ascontiguousarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                "set_image expects an (H, W, 3) RGB array, got shape "
                f"{arr.shape!r}"
            )
        if arr.dtype != np.uint8:
            raise ValueError(
                f"set_image expects a uint8 array, got dtype {arr.dtype!r}"
            )
        h, w, _ = arr.shape
        bytes_per_line = 3 * w
        qimage = QImage(
            arr.data, w, h, bytes_per_line, QImage.Format.Format_RGB888
        )
        # .copy() detaches the QImage from the numpy buffer so the array can be
        # garbage-collected/mutated elsewhere without affecting the pixmap.
        return QPixmap.fromImage(qimage.copy())

    @staticmethod
    def _mask_contour_path(mask: np.ndarray) -> QPainterPath:
        """Build a contour path of mask-boundary edges (image-pixel space).

        For every ``True`` cell, any of its four sides that borders a ``False``
        cell (or the image edge) is added as a unit segment. This yields a closed
        outline of the mask without filling its interior.
        """
        path = QPainterPath()
        if mask.ndim != 2 or not mask.any():
            return path

        h, w = mask.shape
        # Padded view so border cells are treated as having False neighbors.
        padded = np.zeros((h + 2, w + 2), dtype=bool)
        padded[1:-1, 1:-1] = mask
        core = padded[1:-1, 1:-1]

        up = core & ~padded[0:-2, 1:-1]
        down = core & ~padded[2:, 1:-1]
        left = core & ~padded[1:-1, 0:-2]
        right = core & ~padded[1:-1, 2:]

        def _add_segments(
            ys: np.ndarray,
            xs: np.ndarray,
            dx0: int,
            dy0: int,
            dx1: int,
            dy1: int,
        ) -> None:
            for y, x in zip(ys.tolist(), xs.tolist()):
                path.moveTo(x + dx0, y + dy0)
                path.lineTo(x + dx1, y + dy1)

        ys, xs = np.nonzero(up)
        _add_segments(ys, xs, 0, 0, 1, 0)  # top edge: (x,y)->(x+1,y)
        ys, xs = np.nonzero(down)
        _add_segments(ys, xs, 0, 1, 1, 1)  # bottom edge
        ys, xs = np.nonzero(left)
        _add_segments(ys, xs, 0, 0, 0, 1)  # left edge
        ys, xs = np.nonzero(right)
        _add_segments(ys, xs, 1, 0, 1, 1)  # right edge
        return path

    def _fit_image(self) -> None:
        """Fit the image inside the viewport, preserving aspect ratio."""
        if self._pixmap_item is None:
            return
        self.resetTransform()
        self.fitInView(
            self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio
        )

    def _in_image_bounds(self, scene_pos: QPointF) -> bool:
        """Whether ``scene_pos`` (image-pixel coords) lies within the image."""
        if self._image_size is None:
            return False
        h, w = self._image_size
        x, y = scene_pos.x(), scene_pos.y()
        return 0.0 <= x < float(w) and 0.0 <= y < float(h)

    # ------------------------------------------------------------------ #
    # Input: clicks, zoom, pan (view-only).                              #
    # ------------------------------------------------------------------ #

    def mousePressEvent(self, event: QMouseEvent) -> None:
        button = event.button()
        if button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            scene_pos = self.mapToScene(event.position().toPoint())
            if self._in_image_bounds(scene_pos):
                x, y = float(scene_pos.x()), float(scene_pos.y())
                if button == Qt.MouseButton.LeftButton:
                    self.positive_point_clicked.emit(x, y)
                    self.point_clicked.emit(x, y, int(PromptLabel.POSITIVE))
                else:
                    self.negative_point_clicked.emit(x, y)
                    self.point_clicked.emit(x, y, int(PromptLabel.NEGATIVE))
            # Out-of-bounds clicks are ignored silently (Req 3.5).
            event.accept()
            return
        if button == Qt.MouseButton.MiddleButton:
            # Begin a manual pan; record the anchor in viewport coordinates.
            self._panning = True
            self._pan_anchor = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning and self._pan_anchor is not None:
            pos = event.position()
            delta = pos - self._pan_anchor
            self._pan_anchor = pos
            # Pan affects only the view (scrollbars); image data is untouched.
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()
            h_bar.setValue(h_bar.value() - int(delta.x()))
            v_bar.setValue(v_bar.value() - int(delta.y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._panning:
            self._panning = False
            self._pan_anchor = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom the view about the cursor; never touches image data (Req 1.3)."""
        if self._pixmap_item is None:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        factor = _ZOOM_STEP if delta > 0 else 1.0 / _ZOOM_STEP

        current = self.transform().m11()
        target = current * factor
        if target < _MIN_SCALE or target > _MAX_SCALE:
            event.accept()
            return
        self.scale(factor, factor)
        event.accept()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Re-fit the image when the viewport size changes (view-only)."""
        super().resizeEvent(event)
        if self._pixmap_item is not None:
            self._fit_image()
