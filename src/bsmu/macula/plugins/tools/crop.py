from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QGraphicsItem, QHBoxLayout, QLabel, QPushButton

from bsmu.vision.core.data.layered import LayeredData
from bsmu.vision.core.data.raster import SpatialAttrs
from bsmu.vision.core.layers import RasterLayer
from bsmu.vision.core.visibility import Visibility
from bsmu.vision.plugins.tools import CursorConfig, ViewerToolPlugin
from bsmu.vision.plugins.tools.layered import LayeredDataViewerTool, LayeredDataViewerToolSettings

from bsmu.macula.plugins.images import icons_rc  # noqa: F401
from bsmu.macula.plugins.tools.bscan_regions import find_bscan_regions

if TYPE_CHECKING:
    from pathlib import Path

    from PySide6.QtWidgets import QStyleOptionGraphicsItem, QWidget

    from bsmu.vision.core.config.united import UnitedConfig
    from bsmu.vision.core.data.raster import Raster
    from bsmu.vision.plugins.doc_interfaces.mdi import MdiPlugin
    from bsmu.vision.plugins.palette.settings import PalettePackSettings, PalettePackSettingsPlugin
    from bsmu.vision.plugins.tools import ViewerTool, ViewerToolSettings, ViewerToolSettingsWidget
    from bsmu.vision.plugins.undo import UndoManager, UndoPlugin
    from bsmu.vision.plugins.visualizers.manager import DataVisualizationManager, DataVisualizationManagerPlugin
    from bsmu.vision.plugins.windows.main import MainWindowPlugin
    from bsmu.vision.widgets.viewers.layered import LayeredDataViewer

DIM_COLOR = QColor(0, 0, 0, 150)
FRAME_COLOR = QColor(255, 255, 255)
SELECTED_COLOR = QColor('#3b82f6')
BADGE_COLOR = QColor(0, 0, 0, 170)

HANDLE_SIZE_PX = 8
EDGE_GRAB_TOLERANCE_PX = 6
MIN_FRAME_SIZE_PX = 6
OVERLAY_MARGIN_FRACTION = 0.05

TOOLBAR_MARGIN_PX = 12
TOOLBAR_STYLE = """
QFrame#cropToolbar, QLabel#cropHint {
    background: rgba(32, 32, 32, 225);
    border-radius: 8px;
}
QLabel { color: #f0f0f0; font-size: 12px; }
QLabel#cropHint { color: #d0d0d0; padding: 6px 12px; }
QPushButton {
    color: #f0f0f0; background: transparent; border: 1px solid transparent;
    border-radius: 5px; padding: 5px 12px; font-size: 12px;
}
QPushButton:hover { background: rgba(255, 255, 255, 30); }
QPushButton:disabled { color: #808080; }
QPushButton#cropButton { background: #3b82f6; font-weight: bold; }
QPushButton#cropButton:hover { background: #5b97f8; }
QPushButton#cropButton:disabled { background: #3a4a66; color: #a0a0a0; }
"""


class EditMode(Enum):
    IDLE = auto()
    DRAWING = auto()
    MOVING = auto()
    RESIZING = auto()


@dataclass(eq=False)
class CropFrame:
    rect: QRectF
    selected: bool = False


@dataclass(frozen=True)
class FrameEdges:
    x: int
    y: int

    @property
    def cursor_shape(self) -> Qt.CursorShape:
        if self.x == 0:
            return Qt.CursorShape.SizeVerCursor
        if self.y == 0:
            return Qt.CursorShape.SizeHorCursor
        if self.x == self.y:
            return Qt.CursorShape.SizeFDiagCursor
        return Qt.CursorShape.SizeBDiagCursor


class CropOverlay(QGraphicsItem):
    def __init__(self, tool: CropTool):
        super().__init__()

        self._tool = tool
        self.setZValue(1_000_000)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def boundingRect(self) -> QRectF:
        rect = self._tool.image_rect
        margin = OVERLAY_MARGIN_FRACTION * max(rect.width(), rect.height())
        return rect.adjusted(-margin, -margin, margin, margin)

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget: QWidget | None = None) -> None:
        transform = painter.worldTransform()
        image_rect = transform.mapRect(self._tool.image_rect)
        frames = [(transform.mapRect(frame.rect), frame.selected) for frame in self._tool.frames]
        drawing_rect = self._tool.drawing_rect

        painter.save()
        painter.resetTransform()

        dimmed = QPainterPath()
        dimmed.addRect(image_rect)
        holes = QPainterPath()
        for rect, _ in frames:
            holes.addRect(rect)
        if drawing_rect is not None:
            holes.addRect(transform.mapRect(drawing_rect))
        painter.fillPath(dimmed.subtracted(holes), DIM_COLOR)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for number, (rect, selected) in enumerate(frames, start=1):
            self._paint_frame(painter, rect, number, selected)

        if drawing_rect is not None:
            rect = transform.mapRect(drawing_rect)
            pen = QPen(SELECTED_COLOR, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            self._paint_size_label(painter, rect, self._tool.size_in_pixels(drawing_rect))

        active_frame = self._tool.active_frame
        if active_frame is not None:
            rect = transform.mapRect(active_frame.rect)
            self._paint_size_label(painter, rect, self._tool.size_in_pixels(active_frame.rect))

        painter.restore()

    def _paint_frame(self, painter: QPainter, rect: QRectF, number: int, selected: bool) -> None:
        color = SELECTED_COLOR if selected else FRAME_COLOR
        painter.setPen(QPen(color, 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)

        self._paint_badge(painter, rect, str(number), SELECTED_COLOR if selected else BADGE_COLOR)

        if selected:
            painter.setPen(QPen(SELECTED_COLOR, 1.5))
            painter.setBrush(QColor(255, 255, 255))
            half = HANDLE_SIZE_PX / 2
            for x in (rect.left(), rect.center().x(), rect.right()):
                for y in (rect.top(), rect.center().y(), rect.bottom()):
                    if x == rect.center().x() and y == rect.center().y():
                        continue
                    painter.drawRect(QRectF(x - half, y - half, HANDLE_SIZE_PX, HANDLE_SIZE_PX))

    @staticmethod
    def _paint_badge(painter: QPainter, rect: QRectF, text: str, color: QColor) -> None:
        font = QFont()
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        text_width = painter.fontMetrics().horizontalAdvance(text)
        badge = QRectF(rect.left() + 6, rect.top() + 6, max(20, text_width + 10), 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(badge, 4, 4)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _paint_size_label(painter: QPainter, rect: QRectF, size: tuple[int, int]) -> None:
        font = QFont()
        font.setPixelSize(11)
        painter.setFont(font)
        text = f'{size[0]} × {size[1]} px'
        text_width = painter.fontMetrics().horizontalAdvance(text)
        label = QRectF(rect.right() - text_width - 16, rect.bottom() + 6, text_width + 10, 18)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(BADGE_COLOR)
        painter.drawRoundedRect(label, 4, 4)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(label, Qt.AlignmentFlag.AlignCenter, text)


class CropToolbar(QFrame):
    detect_requested = Signal()
    select_all_requested = Signal()
    delete_requested = Signal()
    crop_requested = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent)

        self.setObjectName('cropToolbar')
        self.setStyleSheet(TOOLBAR_STYLE)

        self._status_label = QLabel()
        self._detect_button = self._create_button(self.tr('Find B-scans'), self.detect_requested)
        self._select_all_button = self._create_button(self.tr('Select All'), self.select_all_requested)
        self._delete_button = self._create_button(self.tr('Delete'), self.delete_requested)
        self._crop_button = self._create_button('', self.crop_requested)
        self._crop_button.setObjectName('cropButton')

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 6, 6)
        layout.setSpacing(4)
        layout.addWidget(self._status_label)
        layout.addSpacing(8)
        for button in (self._detect_button, self._select_all_button, self._delete_button, self._crop_button):
            layout.addWidget(button)

    def _create_button(self, text: str, signal: Signal) -> QPushButton:
        button = QPushButton(text, self)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(signal)
        return button

    def update_state(self, frame_count: int, selected_count: int) -> None:
        if frame_count == 0:
            self._status_label.setText(self.tr('No areas'))
        else:
            self._status_label.setText(self.tr('Areas: {0}').format(frame_count))

        self._select_all_button.setEnabled(frame_count > 0 and selected_count < frame_count)
        self._delete_button.setEnabled(selected_count > 0)
        self._crop_button.setEnabled(frame_count > 0)
        if selected_count > 0:
            self._crop_button.setText(self.tr('Crop Selected ({0})').format(selected_count))
        else:
            self._crop_button.setText(self.tr('Crop All ({0})').format(frame_count))
        self.adjustSize()


class CropTool(LayeredDataViewerTool):
    data_visualization_manager: DataVisualizationManager | None = None

    def __init__(self, viewer: LayeredDataViewer, undo_manager: UndoManager, settings: CropToolSettings):
        super().__init__(viewer, undo_manager, settings)

        self._frames: list[CropFrame] = []
        self._frames_data: LayeredData | None = None

        self._mode = EditMode.IDLE
        self._press_scene_pos = QPointF()
        self._drawing_rect: QRectF | None = None
        self._active_frame: CropFrame | None = None
        self._resized_edges: FrameEdges | None = None
        self._rects_before_edit: list[tuple[CropFrame, QRectF]] = []

        self._overlay: CropOverlay | None = None
        self._toolbar: CropToolbar | None = None
        self._hint: QLabel | None = None

    @property
    def frames(self) -> list[CropFrame]:
        return self._frames

    @property
    def drawing_rect(self) -> QRectF | None:
        return self._drawing_rect

    @property
    def active_frame(self) -> CropFrame | None:
        return self._active_frame if self._mode in (EditMode.MOVING, EditMode.RESIZING) else None

    @property
    def image_rect(self) -> QRectF:
        raster = self._base_raster()
        return QRectF() if raster is None else _scene_rect(raster)

    def activate(self) -> None:
        super().activate()

        self.viewer.viewport.setMouseTracking(True)
        if self._frames_data is not self.viewer.data:
            self._reset_frames()

        self._overlay = CropOverlay(self)
        self.viewer.add_graphics_item(self._overlay)

        self._toolbar = CropToolbar(self.viewer.viewport)
        self._toolbar.detect_requested.connect(self._detect_frames)
        self._toolbar.select_all_requested.connect(self._select_all)
        self._toolbar.delete_requested.connect(self._delete_selected)
        self._toolbar.crop_requested.connect(self._crop)

        self._hint = QLabel(
            self.tr(
                'Drag: new area · Drag edge: resize · Ctrl+click: select several · '
                'Double-click or Enter: crop · Delete: remove'
            ),
            self.viewer.viewport,
        )
        self._hint.setObjectName('cropHint')
        self._hint.setWordWrap(True)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setStyleSheet(TOOLBAR_STYLE)
        self._hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self._toolbar.show()
        self._hint.show()
        self._on_frames_changed()

    def deactivate(self) -> None:
        self._cancel_edit()

        self.viewer.remove_graphics_item(self._overlay)
        self._overlay = None
        for widget in (self._toolbar, self._hint):
            widget.hide()
            widget.deleteLater()
        self._toolbar = None
        self._hint = None
        self.viewer.viewport.setMouseTracking(False)

        super().deactivate()

    def cancel_active_operations(self) -> None:
        self._cancel_edit()
        self._frames = []
        self._frames_data = None
        if self._overlay is not None:
            self._overlay.prepareGeometryChange()

    def _set_viewer_cursor(self) -> None:
        self.viewer.cursor_owner = self
        self.viewer.viewport.setCursor(Qt.CursorShape.CrossCursor)

    def eventFilter(self, watched_obj: QObject, event: QEvent) -> bool:
        if self._overlay is not None:
            if self._frames_data is not self.viewer.data:
                self._reset_frames()
                self._on_frames_changed()

            if isinstance(event, QMouseEvent):
                if self._handle_mouse_event(event):
                    return True
            elif isinstance(event, QKeyEvent) and event.type() == QEvent.Type.KeyPress:
                if self._handle_key_event(event):
                    return True
            elif event.type() == QEvent.Type.Resize:
                self._place_floating_widgets()

        return super().eventFilter(watched_obj, event)

    def _handle_mouse_event(self, event: QMouseEvent) -> bool:
        viewport_pos = event.position()
        match event.type():
            case QEvent.Type.MouseButtonPress if event.button() == Qt.MouseButton.LeftButton:
                self._on_press(viewport_pos, event.modifiers())
                return True
            case QEvent.Type.MouseMove:
                if event.buttons() & Qt.MouseButton.LeftButton and self._mode is not EditMode.IDLE:
                    self._on_drag(viewport_pos)
                else:
                    self._update_cursor(viewport_pos)
                return self._mode is not EditMode.IDLE
            case QEvent.Type.MouseButtonRelease if event.button() == Qt.MouseButton.LeftButton:
                self._on_release()
                return True
            case QEvent.Type.MouseButtonDblClick if event.button() == Qt.MouseButton.LeftButton:
                frame = self._frame_at(viewport_pos)
                if frame is not None:
                    self._crop_frames([frame])
                return True
        return False

    def _handle_key_event(self, event: QKeyEvent) -> bool:
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._crop()
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self._delete_selected()
        elif key == Qt.Key.Key_Escape:
            if self._mode is EditMode.IDLE:
                self._set_selection([])
            else:
                self._cancel_edit()
        elif key == Qt.Key.Key_A and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._select_all()
        else:
            return False
        return True

    def _on_press(self, viewport_pos: QPointF, modifiers: Qt.KeyboardModifier) -> None:
        scene_pos = self._clamped_scene_pos(viewport_pos)
        self._press_scene_pos = scene_pos
        toggle = bool(modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))

        frame, edges = self._frame_edges_at(viewport_pos)
        if frame is not None and edges is not None:
            if not frame.selected:
                self._set_selection([frame] if not toggle else [*self._selected_frames(), frame])
            self._start_edit(EditMode.RESIZING, frame, [frame])
            self._resized_edges = edges
            return

        frame = self._frame_at(viewport_pos)
        if frame is not None:
            if toggle:
                frame.selected = not frame.selected
                self._on_frames_changed()
                return
            if not frame.selected:
                self._set_selection([frame])
            self._start_edit(EditMode.MOVING, frame, self._selected_frames())
            return

        if not toggle:
            self._set_selection([])
        self._mode = EditMode.DRAWING
        self._drawing_rect = QRectF(scene_pos, scene_pos)
        self._overlay.update()

    def _start_edit(self, mode: EditMode, active_frame: CropFrame, edited_frames: list[CropFrame]) -> None:
        self._mode = mode
        self._active_frame = active_frame
        self._rects_before_edit = [(frame, QRectF(frame.rect)) for frame in edited_frames]

    def _on_drag(self, viewport_pos: QPointF) -> None:
        scene_pos = self._clamped_scene_pos(viewport_pos)
        match self._mode:
            case EditMode.DRAWING:
                self._drawing_rect = QRectF(self._press_scene_pos, scene_pos).normalized()
            case EditMode.MOVING:
                self._move_frames(scene_pos - self._press_scene_pos)
            case EditMode.RESIZING:
                self._resize_active_frame(scene_pos)
        self._overlay.update()

    def _move_frames(self, offset: QPointF) -> None:
        image_rect = self.image_rect
        moved = QRectF()
        for _, rect in self._rects_before_edit:
            moved = moved.united(rect)
        dx = min(max(offset.x(), image_rect.left() - moved.left()), image_rect.right() - moved.right())
        dy = min(max(offset.y(), image_rect.top() - moved.top()), image_rect.bottom() - moved.bottom())
        for frame, rect in self._rects_before_edit:
            frame.rect = rect.translated(dx, dy)

    def _resize_active_frame(self, scene_pos: QPointF) -> None:
        rect = QRectF(self._rects_before_edit[0][1])
        edges = self._resized_edges
        if edges.x < 0:
            rect.setLeft(scene_pos.x())
        elif edges.x > 0:
            rect.setRight(scene_pos.x())
        if edges.y < 0:
            rect.setTop(scene_pos.y())
        elif edges.y > 0:
            rect.setBottom(scene_pos.y())
        self._active_frame.rect = rect.normalized()

    def _on_release(self) -> None:
        if self._mode is EditMode.DRAWING:
            viewport_rect = self._viewport_rect(self._drawing_rect)
            if viewport_rect.width() >= MIN_FRAME_SIZE_PX and viewport_rect.height() >= MIN_FRAME_SIZE_PX:
                self._frames.append(CropFrame(self._drawing_rect, selected=True))
        self._finish_edit()

    def _cancel_edit(self) -> None:
        for frame, rect in self._rects_before_edit:
            frame.rect = rect
        self._finish_edit()

    def _finish_edit(self) -> None:
        self._mode = EditMode.IDLE
        self._drawing_rect = None
        self._active_frame = None
        self._resized_edges = None
        self._rects_before_edit = []
        self._on_frames_changed()

    def _update_cursor(self, viewport_pos: QPointF) -> None:
        frame, edges = self._frame_edges_at(viewport_pos)
        if edges is not None:
            shape = edges.cursor_shape
        elif self._frame_at(viewport_pos) is not None:
            shape = Qt.CursorShape.SizeAllCursor
        else:
            shape = Qt.CursorShape.CrossCursor
        self.viewer.viewport.setCursor(shape)

    def _frame_at(self, viewport_pos: QPointF) -> CropFrame | None:
        for frame in reversed(self._frames):
            if self._viewport_rect(frame.rect).contains(viewport_pos):
                return frame
        return None

    def _frame_edges_at(self, viewport_pos: QPointF) -> tuple[CropFrame | None, FrameEdges | None]:
        ordered = sorted(self._frames, key=lambda f: f.selected)
        for frame in reversed(ordered):
            rect = self._viewport_rect(frame.rect)
            grab = rect.adjusted(
                -EDGE_GRAB_TOLERANCE_PX, -EDGE_GRAB_TOLERANCE_PX, EDGE_GRAB_TOLERANCE_PX, EDGE_GRAB_TOLERANCE_PX
            )
            if not grab.contains(viewport_pos):
                continue
            x = _near_edge(viewport_pos.x(), rect.left(), rect.right())
            y = _near_edge(viewport_pos.y(), rect.top(), rect.bottom())
            if x or y:
                return frame, FrameEdges(x, y)
        return None, None

    def _selected_frames(self) -> list[CropFrame]:
        return [frame for frame in self._frames if frame.selected]

    def _set_selection(self, frames: list[CropFrame]) -> None:
        for frame in self._frames:
            frame.selected = frame in frames
        self._on_frames_changed()

    def _select_all(self) -> None:
        self._set_selection(self._frames)

    def _delete_selected(self) -> None:
        self._frames = [frame for frame in self._frames if not frame.selected]
        self._on_frames_changed()

    def _reset_frames(self) -> None:
        self._frames_data = self.viewer.data
        self._frames = []
        if self.settings.auto_detect:
            self._frames = self._found_frames()

    def _detect_frames(self) -> None:
        self._frames = self._found_frames()
        self._on_frames_changed()

    def _found_frames(self) -> list[CropFrame]:
        raster = self._base_raster()
        if raster is None or raster.is_tiled or raster.pixels.dtype != np.uint8:
            return []
        frames = []
        for x, y, w, h in find_bscan_regions(raster.pixels):
            top_left = raster.map_pixel_coords_to_spatial(np.array([y, x], dtype=float))
            bottom_right = raster.map_pixel_coords_to_spatial(np.array([y + h, x + w], dtype=float))
            frames.append(
                CropFrame(QRectF(QPointF(top_left[1], top_left[0]), QPointF(bottom_right[1], bottom_right[0])))
            )
        return frames

    def _crop(self) -> None:
        frames = self._selected_frames() or self._frames
        self._crop_frames(frames)

    def _crop_frames(self, frames: list[CropFrame]) -> None:
        manager = CropTool.data_visualization_manager
        data = self.viewer.data
        if manager is None or data is None:
            return
        for frame in frames:
            number = self._frames.index(frame) + 1
            cropped = crop_layered_data(data, frame.rect, f'crop{number}')
            if cropped.layers:
                manager.visualize_data(cropped)

    def _on_frames_changed(self) -> None:
        if self._overlay is not None:
            self._overlay.update()
        if self._toolbar is not None:
            self._toolbar.update_state(len(self._frames), len(self._selected_frames()))
            self._place_floating_widgets()

    def _place_floating_widgets(self) -> None:
        viewport = self.viewer.viewport
        self._toolbar.adjustSize()
        self._toolbar.move((viewport.width() - self._toolbar.width()) // 2, TOOLBAR_MARGIN_PX)
        self._toolbar.raise_()
        self._hint.setWordWrap(False)
        hint_width = min(self._hint.sizeHint().width(), viewport.width() - 2 * TOOLBAR_MARGIN_PX)
        self._hint.setWordWrap(True)
        self._hint.setFixedWidth(max(0, hint_width))
        self._hint.adjustSize()
        self._hint.move((viewport.width() - self._hint.width()) // 2, self._toolbar.geometry().bottom() + 6)
        self._hint.raise_()

    def size_in_pixels(self, scene_rect: QRectF) -> tuple[int, int]:
        raster = self._base_raster()
        if raster is None:
            return 0, 0
        spacing = raster.spacing
        return round(scene_rect.width() / spacing[1]), round(scene_rect.height() / spacing[0])

    def _base_raster(self) -> Raster | None:
        data = self.viewer.data
        layer = data.base_layer if data is not None else None
        if not isinstance(layer, RasterLayer) or layer.data is None:
            return None
        return layer.data

    def _clamped_scene_pos(self, viewport_pos: QPointF) -> QPointF:
        scene_pos = self.viewer.map_viewport_to_scene(viewport_pos.toPoint())
        image_rect = self.image_rect
        return QPointF(
            min(max(scene_pos.x(), image_rect.left()), image_rect.right()),
            min(max(scene_pos.y(), image_rect.top()), image_rect.bottom()),
        )

    def _viewport_rect(self, scene_rect: QRectF) -> QRectF:
        top_left = self.viewer.map_scene_to_viewport(scene_rect.topLeft())
        bottom_right = self.viewer.map_scene_to_viewport(scene_rect.bottomRight())
        return QRectF(QPointF(top_left), QPointF(bottom_right))


def crop_layered_data(data: LayeredData, scene_rect: QRectF, name_suffix: str) -> LayeredData:
    cropped = LayeredData(path=data.path)
    for layer in data.layers:
        if not isinstance(layer, RasterLayer) or layer.data is None or layer.data.is_tiled:
            continue
        raster = layer.data
        top_left = raster.map_spatial_to_pixel_coords(np.array([scene_rect.top(), scene_rect.left()]))
        bottom_right = raster.map_spatial_to_pixel_coords(np.array([scene_rect.bottom(), scene_rect.right()]))
        height, width = raster.shape[:2]
        row_0, col_0 = np.clip(np.round(top_left).astype(int), 0, [height, width])
        row_1, col_1 = np.clip(np.round(bottom_right).astype(int), 0, [height, width])
        if row_1 <= row_0 or col_1 <= col_0:
            continue

        spatial = SpatialAttrs(
            raster.spatial.origin.copy(), raster.spatial.spacing.copy(), raster.spatial.direction.copy()
        )
        cropped_raster = type(raster)(
            np.ascontiguousarray(raster.pixels[row_0:row_1, col_0:col_1]),
            raster.palette,
            _cropped_path(raster.path, name_suffix),
            spatial,
        )
        visibility = Visibility(layer.visible, layer.opacity)
        cropped.add_layer(RasterLayer(cropped_raster, layer.name, layer.path, visibility))
    return cropped


def _cropped_path(path: Path | None, name_suffix: str) -> Path | None:
    return None if path is None else path.with_name(f'{path.stem}-{name_suffix}.png')


def _scene_rect(raster: Raster) -> QRectF:
    height, width = raster.shape[:2]
    top_left = raster.map_pixel_coords_to_spatial(np.array([0.0, 0.0]))
    bottom_right = raster.map_pixel_coords_to_spatial(np.array([height, width], dtype=float))
    return QRectF(QPointF(top_left[1], top_left[0]), QPointF(bottom_right[1], bottom_right[0]))


def _near_edge(pos: float, low: float, high: float) -> int:
    if abs(pos - low) <= EDGE_GRAB_TOLERANCE_PX:
        return -1
    if abs(pos - high) <= EDGE_GRAB_TOLERANCE_PX:
        return 1
    return 0


class CropToolSettings(LayeredDataViewerToolSettings):
    def __init__(
        self,
        layers_props: dict,
        palette_pack_settings: PalettePackSettings,
        auto_detect: bool = True,
        cursor_config: CursorConfig | None = None,
        action_icon_file_name: str = ':/icons/crop-action.svg',
    ):
        super().__init__(layers_props, palette_pack_settings, cursor_config, action_icon_file_name)

        self.auto_detect = auto_detect

    @classmethod
    def from_config(cls, config: UnitedConfig, palette_pack_settings: PalettePackSettings) -> CropToolSettings:
        return cls(config.value('layers') or {}, palette_pack_settings, config.value('auto_detect', True))


class CropToolPlugin(ViewerToolPlugin):
    _DEFAULT_DEPENDENCY_PLUGIN_FULL_NAME_BY_KEY = {
        **ViewerToolPlugin._DEFAULT_DEPENDENCY_PLUGIN_FULL_NAME_BY_KEY,
        'data_visualization_manager_plugin': 'bsmu.vision.plugins.visualizers.manager.DataVisualizationManagerPlugin',
    }

    def __init__(
        self,
        main_window_plugin: MainWindowPlugin,
        mdi_plugin: MdiPlugin,
        undo_plugin: UndoPlugin,
        palette_pack_settings_plugin: PalettePackSettingsPlugin,
        data_visualization_manager_plugin: DataVisualizationManagerPlugin,
        tool_cls: type[ViewerTool] = CropTool,
        tool_settings_cls: type[ViewerToolSettings] = CropToolSettings,
        tool_settings_widget_cls: type[ViewerToolSettingsWidget] | None = None,
        action_name: str = QObject.tr('Crop'),
        action_shortcut: Qt.Key = Qt.Key.Key_5,
    ):
        super().__init__(
            main_window_plugin,
            mdi_plugin,
            undo_plugin,
            palette_pack_settings_plugin,
            tool_cls,
            tool_settings_cls,
            tool_settings_widget_cls,
            action_name,
            action_shortcut,
        )

        self._data_visualization_manager_plugin = data_visualization_manager_plugin

    def _enable(self):
        super()._enable()

        CropTool.data_visualization_manager = self._data_visualization_manager_plugin.data_visualization_manager


__all__ = ['CropTool', 'CropToolPlugin', 'CropToolSettings', 'crop_layered_data']
