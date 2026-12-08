"""
Tkinter Canvas-based image viewer with zoom, pan, interactive rotated ROI drawing,
and multi-point control point placement.

Supports four modes:
  - BROWSE: Pan and zoom the image
  - DRAW_ROI: Draw and edit a rotated rectangular ROI
  - DRAW_CONTROL_POINTS: Place/move/delete alignment control points
  - VIEW_RESULT: View inspection results (read-only)
"""

from __future__ import annotations

import tkinter as tk
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from measure.rectify import compute_rotated_box_corners
from .utils import cv2_to_tk


_CP_COLORS = [
    "#00FF00", "#FFFF00", "#FF00FF", "#00FFFF",
    "#FF8800", "#8800FF", "#88FF00", "#FF0088",
]
_CP_MARKER_SIZE = 16


class CanvasMode(Enum):
    BROWSE = auto()
    DRAW_ROI = auto()
    DRAW_CONTROL_POINTS = auto()
    #: Draw rectangular control *regions* (multi-point alignment).  Separate from
    #: ``DRAW_CONTROL_POINTS`` because that mode is still used by the calibration
    #: dialog to place symmetric-control-point corners, and its click-to-add
    #: behaviour must not change underneath it.
    DRAW_CONTROL_BOXES = auto()
    VIEW_RESULT = auto()


class ImageCanvas(tk.Frame):
    """
    Scrollable, zoomable image viewer with interactive rotated ROI drawing.

    Usage:
        canvas = ImageCanvas(parent)
        canvas.load_image(image)
        canvas.set_mode(CanvasMode.DRAW_ROI)
        canvas.on_roi_changed = lambda center, size, angle: print("ROI updated")
    """

    MIN_ZOOM = 0.05
    MAX_ZOOM = 20.0
    ZOOM_STEP = 1.1
    ZOOM_DEBOUNCE_MS = 80      # ms between zoom redraws (prevents UI freeze from rapid scrolling)
    HANDLE_RADIUS = 6          # pixel radius of control handles on canvas
    ROTATE_HANDLE_OFFSET = 30  # pixels from top edge midpoint on canvas
    #: Smallest control region the canvas will commit, in image pixels.  Below
    #: this the drawn rectangle is a stray click, not an attempt at a region.
    MIN_CONTROL_BOX_PX = 8.0

    def __init__(
        self,
        parent: tk.Widget,
        width: int = 800,
        height: int = 600,
        bg: str = "#2d2d2d",
        **kwargs,
    ):
        super().__init__(parent, **kwargs)

        self._width = width
        self._height = height

        # Image data
        self._image: Optional[np.ndarray] = None           # original (BGR or grayscale)
        self._display_image: Optional[np.ndarray] = None   # scaled for display

        # View transform: canvas_x = img_col * zoom + offset_x, canvas_y = img_row * zoom + offset_y
        self._zoom: float = 1.0
        self._offset_x: float = 0.0
        self._offset_y: float = 0.0

        # Zoom debounce
        self._zoom_after_id: Optional[str] = None  # tkinter after ID
        self._accumulated_factor: float = 1.0
        self._zoom_cursor_x: float = 0.0
        self._zoom_cursor_y: float = 0.0

        # ROI state
        self._mode: CanvasMode = CanvasMode.BROWSE
        self._roi_center: Optional[Tuple[float, float]] = None  # (row, col) in image coords
        self._roi_size: Tuple[float, float] = (100.0, 100.0)    # (height, width) in image coords
        self._roi_angle: float = 0.0                             # degrees
        self._roi_confirmed: bool = False

        # Interaction state
        self._drag_start: Optional[Tuple[float, float]] = None   # canvas coords
        self._drag_what: Optional[str] = None  # 'pan', 'move', 'resize_tl', ..., 'rotate'
        self._drawing_phase: int = 0  # 0=wait_center, 1=wait_size

        # Callbacks
        self.on_roi_changed: Optional[Callable] = None
        # Signature: (center_row, center_col, height, width, angle_deg) -> None
        self.on_roi_confirmed: Optional[Callable] = None
        # Signature: (center_row, center_col, height, width, angle_deg) -> None
        self.on_mode_changed: Optional[Callable] = None

        # Canvas items (IDs for update/delete)
        self._img_item: Optional[int] = None
        self._roi_items: dict = {}     # polygon, handles, center_cross, direction_arrow
        self._overlay_items: list = []  # result overlay items
        self._cp_items: List[int] = []  # control-point canvas items (per-mode)

        # Control point state (DRAW_CONTROL_POINTS mode)
        self._control_points: List[Tuple[float, float]] = []  # (row, col) image coords
        self._cp_drag_idx: int = -1  # index being dragged, -1 = none
        self.on_control_points_changed: Optional[Callable] = None
        # Signature: (points: List[Tuple[float, float]]) -> None
        self.on_control_points_confirmed: Optional[Callable] = None
        # Signature: (points: List[Tuple[float, float]]) -> None

        # Control *regions* (DRAW_CONTROL_BOXES mode, multi-point alignment).
        # Kept in reference-image coordinates: this canvas only ever knows the
        # image it displays.  The app converts to straightened-patch coordinates
        # when it builds the model (see measure.alignment.reference_box_to_patch).
        self._control_boxes: List[Dict[str, float]] = []
        self._cb_items: List[int] = []
        self._cb_draft: Optional[Dict[str, float]] = None
        self._cb_drag_idx: int = -1
        self._cb_drag_origin: Optional[Tuple[float, float]] = None
        self.on_control_boxes_changed: Optional[Callable] = None
        # Signature: (boxes: List[Dict[str, float]]) -> None
        self.on_control_boxes_confirmed: Optional[Callable] = None
        # Signature: (boxes: List[Dict[str, float]]) -> None
        self.on_control_box_selected: Optional[Callable] = None
        # Signature: (index: int) -> None

        # Build UI
        self._build_ui(bg)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self, bg: str):
        # Canvas
        self._canvas = tk.Canvas(
            self,
            width=self._width,
            height=self._height,
            bg=bg,
            highlightthickness=0,
            cursor="crosshair",
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)

        # Bindings
        self._canvas.bind("<Button-1>", self._on_mouse_down)
        self._canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self._canvas.bind("<Double-Button-1>", self._on_double_click)
        self._canvas.bind("<Button-4>", self._on_scroll_up)     # Linux scroll up
        self._canvas.bind("<Button-5>", self._on_scroll_down)   # Linux scroll down
        self._canvas.bind("<MouseWheel>", self._on_mousewheel)  # Windows/Mac
        self._canvas.bind("<Configure>", self._on_resize)
        self._canvas.bind("<Button-3>", self._on_right_click)       # right-click: delete CP
        self._canvas.bind("<Motion>", self._on_mouse_move)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_image(self, image: np.ndarray):
        """Load a new image (BGR uint8 or grayscale uint8)."""
        self._image = image
        self._zoom = self._compute_fit_zoom()
        self._offset_x = 0.0
        self._offset_y = 0.0
        self._redraw()
        self._update_title()

    def set_mode(self, mode: CanvasMode):
        """Switch interaction mode."""
        old = self._mode
        self._mode = mode

        if mode == CanvasMode.DRAW_ROI:
            self._canvas.config(cursor="crosshair")
            self._drawing_phase = 0
        elif mode == CanvasMode.DRAW_CONTROL_POINTS:
            self._canvas.config(cursor="tcross")
            self._clear_control_point_items()
            self._redraw_control_points()
        elif mode == CanvasMode.DRAW_CONTROL_BOXES:
            self._canvas.config(cursor="tcross")
            self._redraw_control_boxes()
        elif mode == CanvasMode.BROWSE:
            self._canvas.config(cursor="")
        elif mode == CanvasMode.VIEW_RESULT:
            self._canvas.config(cursor="")

        if old != mode and self.on_mode_changed:
            self.on_mode_changed(mode)

    def get_mode(self) -> CanvasMode:
        return self._mode

    @property
    def image(self) -> Optional[np.ndarray]:
        return self._image

    @property
    def roi_center(self) -> Optional[Tuple[float, float]]:
        return self._roi_center

    @property
    def roi_size(self) -> Tuple[float, float]:
        return self._roi_size

    @property
    def roi_angle(self) -> float:
        return self._roi_angle

    @property
    def roi_confirmed(self) -> bool:
        return self._roi_confirmed

    def set_roi(self, center: Tuple[float, float], size: Tuple[float, float], angle_deg: float):
        """Programmatically set the ROI."""
        self._roi_center = center
        self._roi_size = size
        self._roi_angle = angle_deg
        self._roi_confirmed = False
        self._drawing_phase = 0  # reset to allow re-draw
        self._redraw_roi()
        self._notify_roi_changed()

    def confirm_roi(self):
        """Confirm the current ROI (locks it).

        The mode afterwards belongs to the listener: multi-point teaching switches
        straight to control-region drawing, and the old unconditional jump to
        ``BROWSE`` here silently undid that switch (the user then panned instead
        of drawing regions).  ``BROWSE`` remains the default when the listener
        does not choose a mode.
        """
        if self._roi_center is not None:
            self._roi_confirmed = True
            self._redraw_roi()
            mode_before = self._mode
            if self.on_roi_confirmed:
                self.on_roi_confirmed(
                    self._roi_center[0], self._roi_center[1],
                    self._roi_size[0], self._roi_size[1],
                    self._roi_angle,
                )
            if self._mode == mode_before:
                self.set_mode(CanvasMode.BROWSE)

    def reset_roi(self):
        """Clear the ROI."""
        self._roi_center = None
        self._roi_size = (100.0, 100.0)
        self._roi_angle = 0.0
        self._roi_confirmed = False
        self._drawing_phase = 0
        self._clear_roi_items()
        self._notify_roi_changed()

    # -- control points -------------------------------------------------------

    def get_control_points(self) -> List[Tuple[float, float]]:
        """Return the current list of control points (row, col) image coords."""
        return list(self._control_points)

    def set_control_points(self, points: List[Tuple[float, float]]):
        """Programmatically set the control points."""
        self._control_points = [(float(r), float(c)) for r, c in points]
        self._clear_control_point_items()
        self._redraw_control_points()
        self._notify_control_points()

    def clear_control_points(self):
        """Remove all control points."""
        self._control_points.clear()
        self._clear_control_point_items()
        self._notify_control_points()

    def confirm_control_points(self):
        """Confirm the control points and notify the listener."""
        if self.on_control_points_confirmed and self._control_points:
            self.on_control_points_confirmed(list(self._control_points))

    def _notify_control_points(self):
        if self.on_control_points_changed:
            self.on_control_points_changed(list(self._control_points))

    # -- control regions (rectangles) -----------------------------------------

    def get_control_boxes(self) -> List[dict]:
        """Return the control regions in reference-image coordinates."""
        return [dict(box) for box in self._control_boxes]

    def set_control_boxes(self, boxes: List[dict]):
        """Replace the control regions, e.g. when loading a project.

        Each box is a mapping with ``center_row``, ``center_col``, ``height``,
        ``width`` and optionally ``angle_deg``.
        """
        self._control_boxes = [self._normalise_box(box) for box in boxes]
        self._clear_control_box_items()
        self._redraw_control_boxes()
        self._notify_control_boxes()

    def add_control_box(self, box: dict):
        """Append one control region and repaint."""
        self._control_boxes.append(self._normalise_box(box))
        self._clear_control_box_items()
        self._redraw_control_boxes()
        self._notify_control_boxes()

    def remove_control_box(self, index: int) -> bool:
        """Remove the control region at ``index``. Returns True when removed."""
        if not (0 <= index < len(self._control_boxes)):
            return False
        self._control_boxes.pop(index)
        self._clear_control_box_items()
        self._redraw_control_boxes()
        self._notify_control_boxes()
        return True

    def clear_control_boxes(self):
        """Remove every control region."""
        self._control_boxes.clear()
        self._cb_draft = None
        self._clear_control_box_items()
        self._notify_control_boxes()

    def confirm_control_boxes(self):
        """Finish placing regions and notify the listener."""
        if self.on_control_boxes_confirmed and self._control_boxes:
            self.on_control_boxes_confirmed(self.get_control_boxes())

    @staticmethod
    def _normalise_box(box: dict) -> Dict[str, Any]:
        """Coerce the geometry of one box mapping, keeping everything else.

        The mask payload and per-region matching parameters travel in the same
        mapping; rebuilding it from the five drawn fields would silently drop them
        every time the canvas round-tripped the list.
        """
        data = dict(box)
        data.update(
            center_row=float(box.get("center_row", box.get("ref_row", 0.0))),
            center_col=float(box.get("center_col", box.get("ref_col", 0.0))),
            height=float(box.get("height", box.get("template_size", 40.0))),
            width=float(box.get("width", box.get("template_size", 40.0))),
            angle_deg=float(box.get("angle_deg", 0.0)),
        )
        return data

    def _notify_control_boxes(self):
        if self.on_control_boxes_changed:
            self.on_control_boxes_changed(self.get_control_boxes())

    def _clear_control_box_items(self):
        for item_id in self._cb_items:
            self._canvas.delete(item_id)
        self._cb_items.clear()

    def _redraw_control_boxes(self):
        """Draw committed regions plus the in-progress draft."""
        self._clear_control_box_items()
        boxes = list(self._control_boxes)
        if self._cb_draft is not None:
            boxes = boxes + [self._cb_draft]
        for index, box in enumerate(boxes):
            is_draft = self._cb_draft is not None and index == len(boxes) - 1
            self._draw_control_box(box, index, is_draft)

    def _draw_control_box(self, box: dict, index: int, draft: bool = False):
        """Draw one region: outline, index label and centre cross."""
        color = "#FFD400" if draft else _CP_COLORS[index % len(_CP_COLORS)]
        row, col = box["center_row"], box["center_col"]
        h, w = box["height"], box["width"]
        # Same convention as _redraw_roi: box angle is CCW+, the corner helper
        # takes the opposite sign.
        corners = compute_rotated_box_corners((row, col), (h, w),
                                              -float(box.get("angle_deg", 0.0)))
        flat = []
        for r, c in corners:
            cx, cy = self._img_to_canvas(r, c)
            flat.extend([cx, cy])
        self._cb_items.append(self._canvas.create_polygon(
            flat, outline=color, fill="", width=2,
            dash=(4, 3) if draft else None,
        ))
        cx, cy = self._img_to_canvas(row, col)
        self._cb_items.append(self._canvas.create_line(
            cx - 4, cy, cx + 4, cy, cx, cy - 4, cx, cy + 4, fill=color, width=1,
        ))
        self._cb_items.append(self._canvas.create_text(
            cx + 6, cy - 6, text=f"cp{index}", fill=color, anchor=tk.NW,
            font=("TkDefaultFont", 9, "bold"),
        ))

    def _hit_test_control_box(self, canvas_x: float, canvas_y: float) -> int:
        """Return the index of the region under the cursor, or -1."""
        row, col = self._canvas_to_img(canvas_x, canvas_y)
        for index, box in enumerate(self._control_boxes):
            cy, cx = box["center_row"], box["center_col"]
            # Axis-aligned test in the object's own rotated frame: a rotated
            # region is not its bounding box, and accepting the bbox would let a
            # click in the gap delete the wrong region.
            theta = np.deg2rad(float(box.get("angle_deg", 0.0)))
            dx = col - cx
            dy = row - cy
            local_x = dx * np.cos(theta) - dy * np.sin(theta)
            local_y = dx * np.sin(theta) + dy * np.cos(theta)
            if (abs(local_x) <= box["width"] / 2.0
                    and abs(local_y) <= box["height"] / 2.0):
                return index
        return -1

    def get_view_state(self) -> dict:
        """Serialize zoom/pan state for project saving.

        Returns:
            dict with keys: zoom (float), offset_x (float), offset_y (float).
        """
        return {
            "zoom": self._zoom,
            "offset_x": self._offset_x,
            "offset_y": self._offset_y,
        }

    def set_view_state(self, state: dict):
        """Restore zoom/pan state from a saved project.

        Args:
            state: dict with zoom, offset_x, offset_y keys.
        """
        self._zoom = state.get("zoom", 1.0)
        self._offset_x = state.get("offset_x", 0.0)
        self._offset_y = state.get("offset_y", 0.0)
        self._redraw()

    def clear_overlays(self):
        """Remove all result overlay items."""
        for item_id in self._overlay_items:
            self._canvas.delete(item_id)
        self._overlay_items = []

    def draw_overlay_polygon(self, corners: np.ndarray, color: str = "lime",
                             width: int = 2, tag: str = ""):
        """Draw a polygon overlay (corners in image coords as (row, col))."""
        pts_flat = []
        for r, c in corners:
            cx, cy = self._img_to_canvas(r, c)
            pts_flat.extend([cx, cy])
        item = self._canvas.create_polygon(
            pts_flat, outline=color, fill="", width=width, tags=tag,
        )
        self._overlay_items.append(item)
        return item

    def draw_overlay_cross(self, row: float, col: float, color: str = "lime",
                           size: int = 8, width: int = 1, tag: str = ""):
        """Draw a cross marker at image position (row, col)."""
        cx, cy = self._img_to_canvas(row, col)
        item1 = self._canvas.create_line(
            cx - size, cy, cx + size, cy, fill=color, width=width, tags=tag,
        )
        item2 = self._canvas.create_line(
            cx, cy - size, cx, cy + size, fill=color, width=width, tags=tag,
        )
        self._overlay_items.extend([item1, item2])
        return [item1, item2]

    def draw_overlay_text(self, row: float, col: float, text: str,
                          color: str = "lime", tag: str = ""):
        """Draw text at image position (row, col)."""
        cx, cy = self._img_to_canvas(row, col)
        item = self._canvas.create_text(
            cx + 8, cy - 8, text=text, fill=color,
            anchor=tk.NW, font=("TkDefaultFont", 9), tags=tag,
        )
        self._overlay_items.append(item)
        return item

    def zoom_to_fit(self):
        """Zoom so the entire image fits in the canvas."""
        self._zoom = self._compute_fit_zoom()
        self._offset_x = 0.0
        self._offset_y = 0.0
        self._redraw()

    def zoom_to_100(self):
        """Zoom to 100% (1:1 pixel mapping)."""
        self._zoom = 1.0
        # Center the image
        if self._image is not None:
            h, w = self._image.shape[:2]
            canvas_w = self._canvas.winfo_width()
            canvas_h = self._canvas.winfo_height()
            self._offset_x = (canvas_w - w) / 2
            self._offset_y = (canvas_h - h) / 2
        self._redraw()

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------

    def _img_to_canvas(self, row: float, col: float) -> Tuple[float, float]:
        """Convert image (row, col) to canvas (x, y)."""
        return (col * self._zoom + self._offset_x,
                row * self._zoom + self._offset_y)

    def _canvas_to_img(self, cx: float, cy: float) -> Tuple[float, float]:
        """Convert canvas (x, y) to image (row, col)."""
        return ((cy - self._offset_y) / self._zoom,
                (cx - self._offset_x) / self._zoom)

    def _compute_fit_zoom(self) -> float:
        """Compute zoom to fit the entire image."""
        if self._image is None:
            return 1.0
        h, w = self._image.shape[:2]
        canvas_w = max(self._canvas.winfo_width(), 100)
        canvas_h = max(self._canvas.winfo_height(), 100)
        return min(canvas_w / w, canvas_h / h) * 0.92

    # ------------------------------------------------------------------
    # Redraw
    # ------------------------------------------------------------------

    def _redraw(self):
        """Full redraw: image + ROI."""
        if self._image is None:
            return

        # Scale image for display
        h, w = self._image.shape[:2]
        new_w = max(1, int(w * self._zoom))
        new_h = max(1, int(h * self._zoom))

        if new_w > 0 and new_h > 0:
            self._display_image = cv2.resize(self._image, (new_w, new_h),
                                            interpolation=cv2.INTER_NEAREST)

        # Convert to PhotoImage
        self._photo = cv2_to_tk(self._display_image, master=self._canvas)

        # Update or create image item
        if self._img_item is None:
            self._img_item = self._canvas.create_image(
                self._offset_x, self._offset_y,
                anchor=tk.NW, image=self._photo,
            )
        else:
            self._canvas.coords(self._img_item, self._offset_x, self._offset_y)
            self._canvas.itemconfig(self._img_item, image=self._photo)

        # Redraw ROI
        if self._roi_center is not None:
            self._redraw_roi()

        # Redraw control regions (multi-point alignment)
        if self._control_boxes or self._cb_draft is not None:
            self._redraw_control_boxes()

        # Redraw control points
        if self._cp_items:
            self._clear_control_point_items()
        if self._control_points and (
            self._mode == CanvasMode.DRAW_CONTROL_POINTS or
            self._mode == CanvasMode.DRAW_ROI
        ):
            self._redraw_control_points()

        # Ensure image is below ROI and overlays
        self._canvas.tag_lower(self._img_item)

    def _redraw_roi(self):
        """Redraw the ROI overlay."""
        if self._roi_center is None:
            return

        self._clear_roi_items()

        row, col = self._roi_center
        h, w = self._roi_size
        angle = self._roi_angle

        # Set color based on state
        if self._roi_confirmed:
            color = "cyan"
            handle_fill = "cyan"
        elif self._mode == CanvasMode.DRAW_ROI:
            color = "lime"
            handle_fill = "lime"
        else:
            color = "#888888"
            handle_fill = "#888888"

        # Compute corners in image coords
        # compute_rotated_box_corners uses CCW+, but _roi_angle is CW+
        # (from arctan2 in image coords). Negate to make box visual match mouse.
        corners_img = compute_rotated_box_corners((row, col), (h, w), -angle)

        # Convert to canvas coords
        corners_canvas = []
        for r, c in corners_img:
            cx, cy = self._img_to_canvas(r, c)
            corners_canvas.extend([cx, cy])

        # Draw rotated rectangle
        poly_id = self._canvas.create_polygon(
            corners_canvas, outline=color, fill="", width=2, tags="roi",
        )
        self._roi_items["polygon"] = poly_id

        # Center cross
        cx_c, cy_c = self._img_to_canvas(row, col)
        cs = 8
        cross_id = self._canvas.create_line(
            cx_c - cs, cy_c, cx_c + cs, cy_c,
            cx_c, cy_c - cs, cx_c, cy_c + cs,
            fill=color, width=1, tags="roi",
        )
        self._roi_items["center_cross"] = cross_id

        # Corner handles
        handle_ids = []
        for i, (r, c) in enumerate(corners_img):
            hx, hy = self._img_to_canvas(r, c)
            r_val = self.HANDLE_RADIUS
            hid = self._canvas.create_oval(
                hx - r_val, hy - r_val, hx + r_val, hy + r_val,
                outline=color, fill=handle_fill, tags=("roi", f"handle_{i}"),
            )
            handle_ids.append(hid)
        self._roi_items["corner_handles"] = handle_ids

        # Rotation handle (top edge midpoint, extended outward)
        if not self._roi_confirmed:
            # Top edge in image coords: between corners_img[0] and corners_img[1]
            r_mid = (corners_img[0][0] + corners_img[1][0]) / 2
            c_mid = (corners_img[0][1] + corners_img[1][1]) / 2
            # Direction outward (perpendicular to top edge, away from center)
            dr = r_mid - row
            dc = c_mid - col
            dist = np.sqrt(dr**2 + dc**2)
            if dist > 0:
                dr /= dist
                dc /= dist
            r_handle_img = r_mid + dr * (self.ROTATE_HANDLE_OFFSET / max(self._zoom, 0.1))
            c_handle_img = c_mid + dc * (self.ROTATE_HANDLE_OFFSET / max(self._zoom, 0.1))

            hx, hy = self._img_to_canvas(r_handle_img, c_handle_img)
            mx, my = self._img_to_canvas(r_mid, c_mid)

            # Line from midpoint to handle
            line_id = self._canvas.create_line(
                mx, my, hx, hy, fill=color, width=1, tags="roi",
            )
            self._roi_items["rotate_line"] = line_id

            # Handle circle
            hr_val = self.HANDLE_RADIUS + 2
            rh_id = self._canvas.create_oval(
                hx - hr_val, hy - hr_val, hx + hr_val, hy + hr_val,
                outline="white", fill=color, tags=("roi", "handle_rotate"),
            )
            self._roi_items["rotate_handle"] = rh_id

    def _clear_roi_items(self):
        """Remove all ROI canvas items."""
        for item_id in self._roi_items.values():
            if isinstance(item_id, list):
                for i in item_id:
                    self._canvas.delete(i)
            else:
                self._canvas.delete(item_id)
        self._roi_items = {}

    def _redraw_control_points(self):
        """Draw control point markers with labels on the canvas."""
        canvas = self._canvas
        for i, (row, col) in enumerate(self._control_points):
            cx, cy = self._img_to_canvas(row, col)
            color = _CP_COLORS[i % len(_CP_COLORS)]
            r = _CP_MARKER_SIZE // 2
            items = []
            # Outer circle
            items.append(canvas.create_oval(
                cx - r, cy - r, cx + r, cy + r,
                outline=color, width=2,
            ))
            # Inner circle
            items.append(canvas.create_oval(
                cx - 2, cy - 2, cx + 2, cy + 2,
                fill=color, outline="",
            ))
            # Label
            items.append(canvas.create_text(
                cx + r + 4, cy - r - 4,
                text=str(i), fill=color, anchor=tk.NW,
                font=("TkDefaultFont", 10, "bold"),
            ))
            self._cp_items.extend(items)
        # Connect with dashed line to show outline
        if len(self._control_points) >= 2:
            pts_flat = canvas.create_line
            pts = []
            for row, col in self._control_points:
                cx, cy = self._img_to_canvas(row, col)
                pts.extend([cx, cy])
            item = canvas.create_line(
                *pts, fill="#888888", width=1, dash=(6, 4),
                tags="cp_order",
            )
            self._cp_items.append(item)

    def _clear_control_point_items(self):
        """Remove all control-point canvas items."""
        for item_id in self._cp_items:
            self._canvas.delete(item_id)
        self._cp_items.clear()

    def _hit_test_control_point(self, canvas_x: int, canvas_y: int) -> int:
        """Return the index of a CP within handle radius, or -1."""
        for i, (row, col) in enumerate(self._control_points):
            cx, cy = self._img_to_canvas(row, col)
            if ((canvas_x - cx) ** 2 + (canvas_y - cy) ** 2) <= (
                _CP_MARKER_SIZE
            ) ** 2:
                return i
        return -1

    def _on_right_click(self, event):
        """Right click: delete a control point / control region under the cursor."""
        if self._mode == CanvasMode.DRAW_CONTROL_POINTS:
            idx = self._hit_test_control_point(event.x, event.y)
            if idx >= 0:
                self._control_points.pop(idx)
                self._clear_control_point_items()
                self._redraw_control_points()
                self._notify_control_points()
        elif self._mode == CanvasMode.DRAW_CONTROL_BOXES:
            idx = self._hit_test_control_box(event.x, event.y)
            if idx >= 0:
                self.remove_control_box(idx)

    def _update_title(self):
        """Update the window title for standalone use."""
        # No-op when embedded; used when ImageCanvas is the root window
        pass

    # ------------------------------------------------------------------
    # Mouse event handlers
    # ------------------------------------------------------------------

    def _on_mouse_down(self, event):
        """Handle mouse button press."""
        if self._mode == CanvasMode.BROWSE:
            self._drag_start = (event.x, event.y)
            self._drag_what = "pan"

        elif self._mode == CanvasMode.DRAW_CONTROL_POINTS:
            row, col = self._canvas_to_img(event.x, event.y)
            if self._image is not None:
                h, w = self._image.shape[:2]
                if 0 <= row < h and 0 <= col < w:
                    # Check if clicking near an existing point (for drag)
                    hit_idx = self._hit_test_control_point(event.x, event.y)
                    if hit_idx >= 0:
                        self._cp_drag_idx = hit_idx
                        self._drag_start = (event.x, event.y)
                        self._drag_what = "cp_move"
                        return
                    # Add new point
                    self._control_points.append((float(row), float(col)))
                    self._clear_control_point_items()
                    self._redraw_control_points()
                    self._notify_control_points()

        elif self._mode == CanvasMode.DRAW_CONTROL_BOXES:
            row, col = self._canvas_to_img(event.x, event.y)
            if self._image is None:
                return
            h, w = self._image.shape[:2]
            row = max(0.0, min(float(row), h - 1.0))
            col = max(0.0, min(float(col), w - 1.0))

            hit_idx = self._hit_test_control_box(event.x, event.y)
            if hit_idx >= 0:
                # Drag an existing region instead of starting a new one, so a
                # misplaced box can be nudged without deleting and redrawing it.
                self._cb_drag_idx = hit_idx
                self._cb_drag_origin = (row, col)
                self._drag_start = (event.x, event.y)
                self._drag_what = "cb_move"
                if self.on_control_box_selected:
                    self.on_control_box_selected(hit_idx)
                return

            # Start a new axis-aligned region; the drag defines the diagonal.
            self._cb_draft = {
                "center_row": row, "center_col": col,
                "height": 0.0, "width": 0.0, "angle_deg": 0.0,
                "_anchor_row": row, "_anchor_col": col,
            }
            self._drag_start = (event.x, event.y)
            self._drag_what = "cb_draw"
            self._redraw_control_boxes()

        elif self._mode == CanvasMode.DRAW_ROI:
            # Check if clicking on a handle
            handle = self._hit_test_handle(event.x, event.y)
            if handle is not None and self._roi_center is not None:
                self._drag_start = (event.x, event.y)
                self._drag_what = handle
                return

            # Check if clicking inside the ROI box
            if self._is_inside_roi(event.x, event.y):
                self._drag_start = (event.x, event.y)
                self._drag_what = "move"
                return

            # Start or restart ROI drawing
            if self._drawing_phase == 0 or self._roi_center is None:
                # Set center
                row, col = self._canvas_to_img(event.x, event.y)
                if self._image is not None:
                    h, w = self._image.shape[:2]
                    row = max(0, min(row, h - 1))
                    col = max(0, min(col, w - 1))
                self._roi_center = (row, col)
                self._roi_size = (10.0, 10.0)
                self._roi_angle = 0.0
                self._roi_confirmed = False
                self._drawing_phase = 1
                self._drag_start = (event.x, event.y)
                self._drag_what = "resize_diag"
                self._notify_roi_changed()

            elif self._drawing_phase == 1:
                # Already have center+size, click to start new ROI
                row, col = self._canvas_to_img(event.x, event.y)
                if self._image is not None:
                    h, w = self._image.shape[:2]
                    row = max(0, min(row, h - 1))
                    col = max(0, min(col, w - 1))
                self._roi_center = (row, col)
                self._roi_size = (10.0, 10.0)
                self._roi_angle = 0.0
                self._roi_confirmed = False
                self._drag_start = (event.x, event.y)
                self._drag_what = "resize_diag"
                self._notify_roi_changed()

    def _on_mouse_drag(self, event):
        """Handle mouse drag."""
        if self._drag_start is None:
            return

        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]

        if self._drag_what == "pan":
            self._offset_x += dx
            self._offset_y += dy
            self._drag_start = (event.x, event.y)
            self._redraw()

        elif self._drag_what == "cp_move" and self._cp_drag_idx >= 0:
            row, col = self._canvas_to_img(event.x, event.y)
            if self._image is not None:
                h, w = self._image.shape[:2]
                row = max(0, min(row, h - 1))
                col = max(0, min(col, w - 1))
            self._control_points[self._cp_drag_idx] = (float(row), float(col))
            self._drag_start = (event.x, event.y)
            self._clear_control_point_items()
            self._redraw_control_points()
            self._notify_control_points()

        elif self._drag_what == "cb_draw" and self._cb_draft is not None:
            row, col = self._canvas_to_img(event.x, event.y)
            if self._image is not None:
                h, w = self._image.shape[:2]
                row = max(0.0, min(row, h - 1.0))
                col = max(0.0, min(col, w - 1.0))
            anchor_row = self._cb_draft["_anchor_row"]
            anchor_col = self._cb_draft["_anchor_col"]
            self._cb_draft["center_row"] = (anchor_row + row) / 2.0
            self._cb_draft["center_col"] = (anchor_col + col) / 2.0
            self._cb_draft["height"] = abs(row - anchor_row)
            self._cb_draft["width"] = abs(col - anchor_col)
            self._redraw_control_boxes()

        elif self._drag_what == "cb_move" and self._cb_drag_idx >= 0:
            row, col = self._canvas_to_img(event.x, event.y)
            if self._image is not None:
                h, w = self._image.shape[:2]
                row = max(0.0, min(row, h - 1.0))
                col = max(0.0, min(col, w - 1.0))
            origin_row, origin_col = self._cb_drag_origin or (row, col)
            box = self._control_boxes[self._cb_drag_idx]
            box["center_row"] += row - origin_row
            box["center_col"] += col - origin_col
            self._cb_drag_origin = (row, col)
            self._drag_start = (event.x, event.y)
            self._redraw_control_boxes()

        elif self._drag_what == "move" and self._roi_center is not None:
            row, col = self._canvas_to_img(event.x, event.y)
            self._roi_center = (row, col)
            self._drag_start = (event.x, event.y)
            self._redraw_roi()
            self._notify_roi_changed()

        elif self._drag_what == "resize_diag" and self._roi_center is not None:
            # Symmetric resize from center
            row, col = self._canvas_to_img(event.x, event.y)
            cy, cx = self._roi_center
            new_h = abs(row - cy) * 2
            new_w = abs(col - cx) * 2
            self._roi_size = (max(5.0, new_h), max(5.0, new_w))
            self._redraw_roi()
            self._notify_roi_changed()

        elif self._drag_what and self._drag_what.startswith("handle_") and self._roi_center is not None:
            if self._drag_what == "handle_rotate":
                # Rotate: angle from center to current mouse position
                cy, cx = self._roi_center
                row, col = self._canvas_to_img(event.x, event.y)
                # arctan2 gives +angle for CW in image coords (row↓).
                # compute_rotated_box_corners expects CCW+, so we negate there.
                # crop_and_straighten expects CCW+ and matches this arctan2
                # direction convention.
                angle = np.rad2deg(np.arctan2(col - cx, -(row - cy)))
                self._roi_angle = angle
                self._redraw_roi()
                self._notify_roi_changed()
            elif self._drag_what.startswith("handle_"):
                # Corner resize - resize the appropriate corner
                row, col = self._canvas_to_img(event.x, event.y)
                cy, cx = self._roi_center
                self._roi_size = (
                    max(5.0, abs(row - cy) * 2),
                    max(5.0, abs(col - cx) * 2),
                )
                self._redraw_roi()
                self._notify_roi_changed()

        elif self._drag_what == "rotate" and self._roi_center is not None:
            # Rotate via mouse direction from center
            cy, cx = self._roi_center
            row, col = self._canvas_to_img(event.x, event.y)
            angle = np.rad2deg(np.arctan2(col - cx, -(row - cy)))
            self._roi_angle = angle
            self._redraw_roi()
            self._notify_roi_changed()

    def _on_mouse_up(self, event):
        """Handle mouse button release."""
        if self._drag_what == "cb_draw" and self._cb_draft is not None:
            draft = self._cb_draft
            self._cb_draft = None
            tall_enough = draft["height"] >= self.MIN_CONTROL_BOX_PX
            wide_enough = draft["width"] >= self.MIN_CONTROL_BOX_PX
            if tall_enough and wide_enough:
                self._control_boxes.append({
                    "center_row": float(draft["center_row"]),
                    "center_col": float(draft["center_col"]),
                    "height": float(draft["height"]),
                    "width": float(draft["width"]),
                    "angle_deg": float(draft.get("angle_deg", 0.0)),
                })
            self._redraw_control_boxes()
            if tall_enough and wide_enough:
                self._notify_control_boxes()

        elif self._drag_what == "cb_move" and self._cb_drag_idx >= 0:
            self._notify_control_boxes()

        if self._drag_what and self._drag_what != "pan":
            pass  # Finished drawing/editing
        self._drag_start = None
        self._drag_what = None
        self._cp_drag_idx = -1
        self._cb_drag_idx = -1
        self._cb_drag_origin = None

    def _on_double_click(self, event):
        """Double click: confirm ROI/control regions, or zoom to fit."""
        if self._mode == CanvasMode.DRAW_ROI and self._roi_center is not None:
            self.confirm_roi()
        elif self._mode == CanvasMode.DRAW_CONTROL_POINTS:
            self.confirm_control_points()
        elif self._mode == CanvasMode.DRAW_CONTROL_BOXES:
            self.confirm_control_boxes()
        elif self._mode == CanvasMode.BROWSE:
            self.zoom_to_fit()

    def _on_scroll_up(self, event):
        self._zoom_at(event.x, event.y, self.ZOOM_STEP)

    def _on_scroll_down(self, event):
        self._zoom_at(event.x, event.y, 1.0 / self.ZOOM_STEP)

    def _on_mousewheel(self, event):
        # Windows/Mac mousewheel
        if event.delta > 0:
            self._zoom_at(event.x, event.y, self.ZOOM_STEP)
        else:
            self._zoom_at(event.x, event.y, 1.0 / self.ZOOM_STEP)

    def _on_mouse_move(self, event):
        """Track mouse position for status bar."""
        if self._image is not None:
            row, col = self._canvas_to_img(event.x, event.y)
            h, w = self._image.shape[:2]
            if 0 <= row < h and 0 <= col < w:
                # Could emit signal here for status bar
                pass

    def _on_resize(self, event):
        """Canvas resized."""
        pass

    # ------------------------------------------------------------------
    # Zoom
    # ------------------------------------------------------------------

    def _zoom_at(self, canvas_x: float, canvas_y: float, factor: float):
        """Zoom centered at a canvas position (debounced).

        The zoom transform (offset + zoom) is accumulated on each scroll event,
        but the expensive _redraw() (cv2.resize + cv2_to_tk) is deferred via
        tkinter ``after`` so that rapid mouse-wheel bursts produce only one
        redraw every ZOOM_DEBOUNCE_MS milliseconds.
        """
        new_zoom = self._zoom * self._accumulated_factor * factor
        if new_zoom < self.MIN_ZOOM or new_zoom > self.MAX_ZOOM:
            return

        # Accumulate zoom factor
        self._accumulated_factor *= factor

        # Save mouse position
        self._zoom_cursor_x = canvas_x
        self._zoom_cursor_y = canvas_y

        # Cancel previous pending redraw
        if self._zoom_after_id is not None:
            self.after_cancel(self._zoom_after_id)

        # Schedule debounced redraw
        self._zoom_after_id = self.after(self.ZOOM_DEBOUNCE_MS, self._apply_accumulated_zoom)

    def _apply_accumulated_zoom(self):
        """Apply accumulated zoom transforms and redraw once."""
        self._zoom_after_id = None

        factor = self._accumulated_factor
        if factor == 1.0:
            return
        self._accumulated_factor = 1.0

        # Check final zoom is in bounds
        new_zoom = self._zoom * factor
        if new_zoom < self.MIN_ZOOM:
            factor = self.MIN_ZOOM / self._zoom
        elif new_zoom > self.MAX_ZOOM:
            factor = self.MAX_ZOOM / self._zoom

        canvas_x = self._zoom_cursor_x
        canvas_y = self._zoom_cursor_y

        # Adjust offset to keep the point under cursor fixed
        self._offset_x = canvas_x - (canvas_x - self._offset_x) * factor
        self._offset_y = canvas_y - (canvas_y - self._offset_y) * factor
        self._zoom *= factor

        # Do the expensive redraw once
        self._redraw()

    # ------------------------------------------------------------------
    # Hit testing
    # ------------------------------------------------------------------

    def _hit_test_handle(self, cx: float, cy: float) -> Optional[str]:
        """Check if canvas point (cx, cy) is on any ROI handle."""
        if self._roi_center is None:
            return None

        # Check rotation handle
        if "rotate_handle" in self._roi_items:
            coords = self._canvas.coords(self._roi_items["rotate_handle"])
            if coords and len(coords) == 4:
                hx = (coords[0] + coords[2]) / 2
                hy = (coords[1] + coords[3]) / 2
                if abs(cx - hx) < self.HANDLE_RADIUS + 4 and abs(cy - hy) < self.HANDLE_RADIUS + 4:
                    return "handle_rotate"

        # Check corner handles
        corners_img = compute_rotated_box_corners(
            self._roi_center, self._roi_size, -self._roi_angle
        )
        for i, (r, c) in enumerate(corners_img):
            hx, hy = self._img_to_canvas(r, c)
            if abs(cx - hx) < self.HANDLE_RADIUS + 2 and abs(cy - hy) < self.HANDLE_RADIUS + 2:
                return f"handle_{i}"

        return None

    def _is_inside_roi(self, cx: float, cy: float) -> bool:
        """Check if canvas point is inside the ROI polygon."""
        if self._roi_center is None or "polygon" not in self._roi_items:
            return False

        # Create a small 1x1 rectangle and check overlap with polygon
        try:
            overlap = self._canvas.find_overlapping(cx - 1, cy - 1, cx + 1, cy + 1)
            poly_id = self._roi_items["polygon"]
            return poly_id in overlap
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _notify_roi_changed(self):
        """Fire the ROI changed callback."""
        if self.on_roi_changed and self._roi_center is not None:
            self.on_roi_changed(
                self._roi_center[0], self._roi_center[1],
                self._roi_size[0], self._roi_size[1],
                self._roi_angle,
            )
