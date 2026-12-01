"""
Main application — integrates all GUI components with the MultiTargetWorkflow backend.

Layout:
  ┌──────────────────────────────────────────────────────────┐
  │ [Menu] File  View  Help                                  │
  │ [Toolbar] LoadRef LoadInsp SaveProject ... │ Execute     │
  ├──────────┬───────────────────────────┬───────────────────┤
  │          │ [Reference] [Inspection]  │                   │
  │ ToolPanel│ ┌───────────────────────┐ │  TemplateView     │
  │          │ │   ImageCanvas         │ │  (straightened    │
  │          │ │   + ROI               │ │   template        │
  │          │ │   + Result overlay    │ │   + tool overlay) │
  │          │ └───────────────────────┘ │                   │
  ├──────────┴───────────────────────────┴───────────────────┤
  │ ResultPanel: Targets │ Measurements │ Summary Text       │
  └──────────────────────────────────────────────────────────┘

Usage:
    python -m measure_gui.app
"""

from __future__ import annotations

import os
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from measure.alignment import (
    MultiPointAlignment,
    ObbAlignment,
    SingleBoxAlignment,
    _crop_angle,
)
from .calibration_dialog import CalibrationDialog
from .image_canvas import CanvasMode, ImageCanvas
from measure.multi_target_workflow import MultiTargetWorkflow, TargetResult
from .project_manager import ProjectManager
from .preprocessor_preview import PreprocessorPreviewDialog
from .result_panel import ResultPanel
from .template_view import TemplateTool, TemplateView
from .tool_panel import (
    COMPOSED_TITLES,
    ToolPanel,
    composable_candidates,
)
from measure.measure_template import check_support_fits_search_area
from measure.rectify import crop_and_straighten

_SIDE_LABELS = {"left": "左侧", "right": "右侧", "top": "上侧", "bottom": "下侧"}


def template_roi_issues(roi_state: Dict[str, Any], click_col: float,
                        click_row: float, template_size: float,
                        margin: float = 0.0) -> List[Dict[str, Any]]:
    """Return box-containment issues for a taught template (empty when it fits).

    The GUI box is the **patch** the engine crops and straightens, not a search
    region: ``MultiTargetWorkflow`` matches on the whole frame
    (``template_point.measure(inspection_image)``), so there is nothing for the
    box to clip. What the box must do is contain the template support — a box
    smaller than the template yields a straightened patch smaller than the
    template, and the stage-2 measurement fails or shifts.

    The test therefore runs in the box's own frame (the click is rotated into
    box-local coordinates). Using the axis-aligned bounding box instead would
    over-state the available room by up to ``|cos| + |sin|`` (≈1.41x at 45°)
    and hide real clipping.

    Args:
        roi_state: ``_get_roi_state()`` payload (centre, size, angle in degrees).
        click_col: Taught template centre column.
        click_row: Taught template centre row.
        template_size: Square template side length in pixels.
        margin: Extra clearance required on each side (0 keeps "box == template"
            legal; use a positive value only to flag tight-but-fitting boxes).

    Returns:
        Issue dicts with ``side``, ``available`` (room left on that side of the
        click), ``required`` (template half size + margin) and ``message``.
    """
    if not roi_state:
        return []
    width = float(roi_state.get("width", 0) or 0)
    height = float(roi_state.get("height", 0) or 0)
    if width <= 0 or height <= 0:
        return []
    center_col = float(roi_state.get("center_col", 0.0))
    center_row = float(roi_state.get("center_row", 0.0))
    angle = np.deg2rad(float(roi_state.get("angle_deg", 0.0)))
    dx = click_col - center_col
    dy = click_row - center_row
    local_x = dx * np.cos(angle) + dy * np.sin(angle)
    local_y = -dx * np.sin(angle) + dy * np.cos(angle)
    half = float(template_size) / 2.0 + float(margin)

    issues: List[Dict[str, Any]] = []
    for side, occupied, limit in (
        ("left", -local_x, width / 2.0),
        ("right", local_x, width / 2.0),
        ("top", -local_y, height / 2.0),
        ("bottom", local_y, height / 2.0),
    ):
        available = limit - occupied
        if available + 1e-9 < half:
            issues.append({
                "side": side,
                "available": available,
                "required": half,
                "message": (
                    f"框的{_SIDE_LABELS[side]}只剩 {available:.1f} px，"
                    f"模板需要 {half:.1f} px"
                ),
            })
    return issues



class _AnchorStub:
    """Minimal stand-in for a detection, for restoring views from stored geometry.

    A reopened project has the anchor's centre/size/angle in its manifest but no
    ``ObbObservation`` — that type belongs to a live detector result.  The template
    view only needs the geometry, so this carries exactly that and nothing else.
    """

    __slots__ = ("row", "col", "height", "width", "angle_deg", "class_id",
                 "class_name", "score", "corners")

    def __init__(self, center, size, angle_deg):
        self.row, self.col = float(center[0]), float(center[1])
        self.height, self.width = float(size[0]), float(size[1])
        self.angle_deg = float(angle_deg)
        self.class_id = None
        self.class_name = None
        self.score = None
        self.corners = None

    @property
    def center(self):
        return (self.row, self.col)

    @property
    def size(self):
        return (self.height, self.width)


class MeasureApp:
    """Main application class."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("工业视觉测量系统 — Measure GUI")
        self.root.geometry("1600x900")

        # Backend
        self._workflow: Optional[MultiTargetWorkflow] = None
        self._reference_image: Optional[np.ndarray] = None
        self._inspection_image: Optional[np.ndarray] = None
        self._current_project_path: Optional[str] = None
        self._current_project_dir: Optional[str] = None
        # True while a project is being restored.  Restoring repaints the ROI and
        # locks it, which fires the *interactive* "user just confirmed the ROI"
        # callback; that callback rebuilds the template from the combobox state and
        # would replace the strategy we just loaded (a fixed_roi/none model came
        # back as single_box).  The flag suppresses only that re-teach.
        self._restoring_project = False

        # Preprocessing preview.  ``_preview_dialog`` is the non-modal
        # before/after window; ``_show_enhanced`` mirrors preprocessing onto the
        # main canvases.  Both are view-only and never write project state.
        self._preview_dialog: Optional[PreprocessorPreviewDialog] = None
        self._show_enhanced: bool = False

        # Preprocessor configuration the next teach and the enhanced display
        # use.  The tool panel keeps an editable *draft*; only an explicit
        # "apply" moves it here, because the parameters decide the template
        # pixels and a silent edit would invalidate a taught template.
        self._preprocessor_config: Dict[str, Any] = {"type": "raw"}

        # File path tracking
        self._reference_image_path: Optional[str] = None
        self._inspection_image_path: Optional[str] = None
        self._created_at: Optional[str] = None

        # Checkerboard pixel calibration (optional)
        #   _calibration: JSON-safe dict {scale_mm_per_px, square_size_mm,
        #                 num_corners, method} or None when uncalibrated.
        #   _calibration_board_image: the board image used (for project copy).
        self._calibration: Optional[Dict[str, Any]] = None
        self._calibration_board_image: Optional[np.ndarray] = None

        # State
        self._teaching: bool = True  # True = teaching mode, False = inspection mode

        # Build UI
        self._build_menu()
        self._build_main_area()
        self._build_statusbar()

        # Configure styles
        self._setup_styles()

        # Bind keyboard shortcuts
        self.root.bind("<Control-o>", lambda e: self._load_project())
        self.root.bind("<Control-Shift-O>", lambda e: self._load_reference())
        self.root.bind("<Control-i>", lambda e: self._load_inspection())
        self.root.bind("<Control-s>", lambda e: self._save_project())
        self.root.bind("<Control-Shift-S>", lambda e: self._save_project_as())
        self.root.bind("<Control-e>", lambda e: self._execute())
        self.root.bind("<Escape>", lambda e: self._cancel_drawing())

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Execute.TButton", font=("TkDefaultFont", 11, "bold"))

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)

        # Project operations
        file_menu.add_command(label="新建项目...", command=self._new_project)
        file_menu.add_command(label="打开项目... (Ctrl+O)", command=self._load_project)
        file_menu.add_separator()
        file_menu.add_command(label="保存项目 (Ctrl+S)", command=self._save_project)
        file_menu.add_command(label="另存项目... (Ctrl+Shift+S)", command=self._save_project_as)
        file_menu.add_separator()

        # Image loading
        file_menu.add_command(label="加载参考图... (Ctrl+Shift+O)",
                              command=self._load_reference)
        file_menu.add_command(label="加载检测图... (Ctrl+I)",
                              command=self._load_inspection)
        file_menu.add_separator()

        # Recent projects submenu
        self._recent_menu = tk.Menu(file_menu, tearoff=0)
        file_menu.add_cascade(label="最近项目", menu=self._recent_menu)
        self._rebuild_recent_menu()

        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)

        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="视图", menu=view_menu)
        view_menu.add_command(label="适应窗口", command=self._zoom_to_fit)
        view_menu.add_command(label="100%", command=self._zoom_100)
        view_menu.add_separator()
        view_menu.add_command(label="重置 ROI", command=self._reset_roi)
        view_menu.add_separator()
        view_menu.add_command(label="预处理预览...",
                              command=self._open_preprocessor_preview)
        self._show_enhanced_var = tk.BooleanVar(value=False)
        view_menu.add_checkbutton(label="画布显示增强后图像",
                                  variable=self._show_enhanced_var,
                                  command=self._on_show_enhanced_toggled)

        # Tools menu — checkerboard calibration (optional pixel scale)
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="工具", menu=tools_menu)
        tools_menu.add_command(label="棋盘格标定...", command=self._open_calibration)
        tools_menu.add_command(label="清除标定", command=self._clear_calibration)

        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用说明", command=self._show_help)
        help_menu.add_command(label="关于", command=self._show_about)

    def _build_main_area(self):
        # Horizontal PanedWindow
        self._main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self._main_pane.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Left: ToolPanel
        self.tool_panel = ToolPanel(self._main_pane)
        self._main_pane.add(self.tool_panel, weight=0)

        # Connect tool panel callbacks
        self.tool_panel.on_load_reference = self._load_reference
        self.tool_panel.on_load_inspection = self._load_inspection
        self.tool_panel.on_save_project = self._save_project
        self.tool_panel.on_load_project = self._load_project
        self.tool_panel.on_create_template = self._create_template
        self.tool_panel.on_execute = self._execute
        self.tool_panel.on_preprocessor_changed = self._on_preprocessor_changed
        self.tool_panel.on_open_preprocessor_preview = self._open_preprocessor_preview
        self.tool_panel.on_preprocessor_apply = self._on_preprocessor_apply
        self.tool_panel.on_score_threshold_changed = self._on_score_threshold_changed
        self.tool_panel.on_angle_range_changed = self._on_angle_range_changed
        self.tool_panel.on_max_matches_changed = self._on_max_matches_changed
        self.tool_panel.on_overlap_changed = self._on_overlap_changed
        self.tool_panel.on_pyramid_changed = self._on_pyramid_changed
        self.tool_panel.on_metric_changed = self._on_metric_changed
        self.tool_panel.on_verify_level_changed = self._on_verify_level_changed
        self.tool_panel.on_algorithm_changed = self._on_algorithm_changed
        self.tool_panel.on_add_composed = self._on_add_composed
        self.tool_panel.on_tool_edit = self._on_tool_edit
        self.tool_panel.on_tool_delete = self._on_tool_delete
        self.tool_panel.on_export_csv = self._on_export_csv
        self.tool_panel.on_alignment_mode_changed = self._on_alignment_mode_changed
        self.tool_panel.on_browse_obb_model = self._browse_obb_model
        self.tool_panel.on_obb_settings_changed = self._on_obb_settings_changed
        self.tool_panel.on_tool_visibility_changed = self._on_tool_visibility_changed
        self.tool_panel.on_debug_save_changed = self._on_debug_save_changed

        # Right side: vertical paned window
        self._right_pane = ttk.PanedWindow(self._main_pane, orient=tk.VERTICAL)
        self._main_pane.add(self._right_pane, weight=1)

        # Center: Notebook for reference/inspection + template preview
        center_frame = ttk.Frame(self._right_pane)
        self._right_pane.add(center_frame, weight=3)

        # Center sub-pane: image notebook + template preview
        self._center_pane = ttk.PanedWindow(center_frame, orient=tk.HORIZONTAL)
        self._center_pane.pack(fill=tk.BOTH, expand=True)

        # Image notebook (reference / inspection tabs)
        self._notebook = ttk.Notebook(self._center_pane)
        self._center_pane.add(self._notebook, weight=3)

        # Reference image tab
        self._ref_frame = ttk.Frame(self._notebook)
        self._notebook.add(self._ref_frame, text="参考图")
        self._ref_canvas = ImageCanvas(self._ref_frame, width=800, height=600)
        self._ref_canvas.pack(fill=tk.BOTH, expand=True)
        self._ref_canvas.on_roi_changed = self._on_roi_changed
        self._ref_canvas.on_roi_confirmed = self._on_roi_confirmed
        self._ref_canvas.on_control_points_confirmed = self._on_control_points_confirmed

        # Inspection image tab
        self._insp_frame = ttk.Frame(self._notebook)
        self._notebook.add(self._insp_frame, text="检测图")
        self._insp_canvas = ImageCanvas(self._insp_frame, width=800, height=600)
        self._insp_canvas.pack(fill=tk.BOTH, expand=True)
        self._insp_canvas.set_mode(CanvasMode.VIEW_RESULT)

        self._notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # Template preview (right side)
        self.template_view = TemplateView(self._center_pane, width=350, height=350)
        self._center_pane.add(self.template_view, weight=1)

        # Connect template view callbacks
        self.template_view.on_tool_added = self._on_template_tool_added
        self.template_view.on_tool_removed = self._on_template_tool_removed
        self.template_view.on_tool_edited = self._on_template_tool_edited

        # Bottom: ResultPanel
        self.result_panel = ResultPanel(self._right_pane)
        self._right_pane.add(self.result_panel, weight=1)

        # Connect result panel callback
        self.result_panel.on_target_selected = self._on_target_selected

    def _build_statusbar(self):
        statusbar = ttk.Frame(self.root)
        statusbar.pack(fill=tk.X, side=tk.BOTTOM)

        self._status_text = tk.StringVar(value="就绪")
        ttk.Label(statusbar, textvariable=self._status_text, foreground="gray").pack(
            side=tk.LEFT, padx=5,
        )

        # Persistent calibration indicator (independent of transient status).
        self._calib_status_text = tk.StringVar(value="未标定")
        ttk.Label(statusbar, textvariable=self._calib_status_text,
                  foreground="#00a05e").pack(side=tk.RIGHT, padx=5)

        self._coord_text = tk.StringVar(value="")
        ttk.Label(statusbar, textvariable=self._coord_text, foreground="gray").pack(
            side=tk.RIGHT, padx=5,
        )

    # ------------------------------------------------------------------
    # Menu / Toolbar actions
    # ------------------------------------------------------------------

    def _load_reference(self):
        """Load a reference (teaching) image."""
        filepath = filedialog.askopenfilename(
            parent=self.root,
            title="加载参考图",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("All files", "*.*"),
            ],
        )
        if not filepath:
            return

        try:
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError("无法读取图像")

            self._reference_image = img
            self._reference_image_path = filepath
            self._ref_canvas.load_image(img)
            self._ref_canvas.set_mode(CanvasMode.DRAW_ROI)
            self._ref_canvas.reset_roi()
            self._status_text.set(f"参考图: {os.path.basename(filepath)} ({img.shape[1]}×{img.shape[0]})")

            # Switch to reference tab
            self._notebook.select(0)

            # Reset workflow
            self._workflow = MultiTargetWorkflow()
            self.template_view.clear_tools()
            self.tool_panel.clear_tool_list()
            self.result_panel.clear_results()
            self._refresh_display_if_enhanced()

        except Exception as e:
            messagebox.showerror("加载失败", str(e))

    def _load_inspection(self):
        """Load an inspection image."""
        filepath = filedialog.askopenfilename(
            parent=self.root,
            title="加载检测图",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("All files", "*.*"),
            ],
        )
        if not filepath:
            return

        try:
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError("无法读取图像")

            self._inspection_image = img
            self._inspection_image_path = filepath
            self._insp_canvas.load_image(img)
            self._status_text.set(f"检测图: {os.path.basename(filepath)} ({img.shape[1]}×{img.shape[0]})")
            self._refresh_display_if_enhanced()

            # Switch to inspection tab
            self._notebook.select(1)

        except Exception as e:
            messagebox.showerror("加载失败", str(e))

    def _save_project(self):
        """Save the current project. Uses current project dir or prompts for one."""
        if self._workflow is None or not self._workflow.is_taught:
            messagebox.showwarning("提示", "请先创建/加载模型")
            return
        self._warn_template_roi("保存")
        self._warn_template_fit("保存")

        # Determine project directory
        if self._current_project_dir and os.path.isdir(self._current_project_dir):
            project_dir = self._current_project_dir
        else:
            project_dir = filedialog.askdirectory(
                parent=self.root,
                title="选择项目保存目录",
                mustexist=False,
            )
            if not project_dir:
                return
            os.makedirs(project_dir, exist_ok=True)

        try:
            ProjectManager.save_project(project_dir, self)
            self._current_project_dir = project_dir
            self._current_project_path = None
            project_name = os.path.basename(project_dir)
            self.root.title(f"工业视觉测量系统 — {project_name}")
            self._status_text.set(f"项目已保存: {project_dir}")
            self._rebuild_recent_menu()
        except Exception as e:
            messagebox.showerror("保存失败", str(e))

    def _save_project_as(self):
        """Save project to a new directory (always prompts)."""
        if self._workflow is None or not self._workflow.is_taught:
            messagebox.showwarning("提示", "请先创建/加载模型")
            return
        self._warn_template_roi("保存")
        self._warn_template_fit("保存")

        project_dir = filedialog.askdirectory(
            parent=self.root,
            title="选择项目保存目录",
            mustexist=False,
        )
        if not project_dir:
            return

        os.makedirs(project_dir, exist_ok=True)

        try:
            ProjectManager.save_project(project_dir, self)
            self._current_project_dir = project_dir
            self._current_project_path = None
            project_name = os.path.basename(project_dir)
            self.root.title(f"工业视觉测量系统 — {project_name}")
            self._status_text.set(f"项目已另存为: {project_dir}")
            self._rebuild_recent_menu()
        except Exception as e:
            messagebox.showerror("保存失败", str(e))

    def _load_project(self, project_path: str = None):
        """Load a project. Supports both new project directories and legacy .npz files.

        Args:
            project_path: If given, load this specific path directly
                          (used by recent projects menu).
        """
        if project_path:
            filepath = project_path
        else:
            filepath = filedialog.askopenfilename(
                parent=self.root,
                title="加载项目",
                filetypes=[
                    ("Project files", "*.npz"),
                    ("All files", "*.*"),
                ],
            )
            if not filepath:
                return

        try:
            # Detect whether this is a project directory or legacy .npz
            parent_dir = os.path.dirname(filepath)
            manifest_path = os.path.join(parent_dir, "project.json")

            if os.path.exists(manifest_path):
                # Full project load
                ProjectManager.load_project(parent_dir, self)
                # The manifest carries the taught preprocessor parameters; adopt
                # them so a re-teach does not silently revert to the defaults.
                self._preprocessor_config = self.tool_panel.get_preprocessor_config()
                self._rebuild_recent_menu()
            else:
                # Legacy .npz — prompt for migration
                result = messagebox.askyesnocancel(
                    "旧格式项目",
                    "这是一个旧格式的 .npz 项目文件。\n\n"
                    "选择「是」→ 迁移到新项目目录格式（推荐，可保存完整编辑状态）\n"
                    "选择「否」→ 以旧格式打开（部分状态无法恢复）\n"
                    "选择「取消」→ 不打开",
                )
                if result is True:
                    # Migrate
                    project_dir = filedialog.askdirectory(
                        parent=self.root,
                        title="选择迁移目标目录",
                        mustexist=False,
                    )
                    if not project_dir:
                        return
                    os.makedirs(project_dir, exist_ok=True)

                    # Copy the .npz to the project dir as workflow.npz
                    import shutil
                    dst_npz = os.path.join(project_dir, "workflow.npz")
                    shutil.copy2(filepath, dst_npz)

                    # Load workflow from the copy.  _load_workflow converts a
                    # legacy single-file model into a manifest asset in place;
                    # MultiTargetWorkflow.load() alone would reject it.
                    self._workflow = ProjectManager._load_workflow(
                        project_dir, dst_npz)
                    self._current_project_dir = project_dir
                    self._current_project_path = None
                    self._created_at = datetime.now().isoformat()

                    # Restore reference image
                    ref_img = self._workflow.reference_image
                    if ref_img is not None:
                        self._reference_image = ref_img
                        self._ref_canvas.load_image(ref_img)
                        # Negated: box angles follow the model convention (CCW+),
                        # the canvas stores ROI angles CW+.  See _crop_angle().
                        self._ref_canvas.set_roi(
                            self._workflow.box_center,
                            self._workflow.box_size,
                            -self._workflow.box_angle_deg,
                        )
                        self._ref_canvas.confirm_roi()

                    # Restore template
                    tmpl = self._workflow.template_image
                    if tmpl is not None:
                        self.template_view.load_template(tmpl)

                    # Restore measurement tools (tool panel only, no overlays)
                    self.tool_panel.clear_tool_list()
                    self.template_view.clear_tools()
                    for d in self._workflow.measurement_defs:
                        self.tool_panel.add_tool_to_list(d["label"], d["object_type"])

                    self.tool_panel.set_template_created(True)
                    pass  # toolbar removed, state managed by tool_panel

                    # Save as full project now
                    ProjectManager.save_project(project_dir, self)
                    self._rebuild_recent_menu()

                    project_name = os.path.basename(project_dir)
                    self.root.title(f"工业视觉测量系统 — {project_name}")
                    self._status_text.set(f"项目已迁移并保存: {project_dir}")
                    self._notebook.select(0)

                elif result is False:
                    # Open as legacy
                    ProjectManager.load_legacy_npz(filepath, self)
                # else: cancelled — do nothing

        except Exception as e:
            messagebox.showerror("加载失败", str(e))

    def _new_project(self):
        """Create a new empty project directory."""
        project_dir = filedialog.askdirectory(
            parent=self.root,
            title="选择/创建项目目录",
            mustexist=False,
        )
        if not project_dir:
            return

        os.makedirs(project_dir, exist_ok=True)
        self._current_project_dir = project_dir
        self._current_project_path = None
        self._created_at = datetime.now().isoformat()

        # Reset all state
        self._workflow = None
        self._reference_image = None
        self._inspection_image = None
        self._reference_image_path = None
        self._inspection_image_path = None
        self._preprocessor_config = {"type": "raw"}
        self.tool_panel.apply_preprocessor_config({"type": "raw"})
        self._ref_canvas.reset_roi()
        self.template_view.clear_tools()
        self.tool_panel.clear_tool_list()
        self.result_panel.clear_results()
        pass  # toolbar removed, state managed by tool_panel

        project_name = os.path.basename(project_dir)
        self.root.title(f"工业视觉测量系统 — {project_name}")
        self._status_text.set(f"新项目已创建: {project_dir}")

    def _recent_project_opened(self, path: str):
        """Open a project from the recent projects list."""
        if not os.path.exists(path):
            messagebox.showwarning("提示", f"项目目录不存在:\n{path}")
            ProjectManager.remove_recent_project(path)
            self._rebuild_recent_menu()
            return
        self._load_project(path)

    def _rebuild_recent_menu(self):
        """Rebuild the recent projects submenu."""
        self._recent_menu.delete(0, tk.END)
        projects = ProjectManager.get_recent_projects()
        if not projects:
            self._recent_menu.add_command(label="(无最近项目)", state=tk.DISABLED)
        else:
            for p in projects:
                label = f"{p['name']} — {p['path']}"
                self._recent_menu.add_command(
                    label=label,
                    command=lambda path=p["path"]: self._recent_project_opened(path),
                )

    def _execute(self):
        """Execute multi-target measurement on the inspection image."""
        # is_taught, not "has a template": search-free models (none/fixed_roi)
        # are executable by design and were previously refused here.
        if self._workflow is None or not self._workflow.is_taught:
            messagebox.showwarning("提示", "请先创建/加载模型")
            return

        if self._inspection_image is None:
            messagebox.showwarning("提示", "请先加载检测图")
            return

        self._warn_template_roi("运行")
        self._warn_template_fit("运行")

        try:
            self.tool_panel.set_progress(True)
            self._status_text.set("正在执行多目标测量...")
            self.root.update_idletasks()

            # Sync workflow params from tool panel
            self._sync_workflow_params()

            # Sync debug save toggle state (refresh dir timestamp)
            self._on_debug_save_changed(self.tool_panel.debug_save_enabled)

            import time
            _t_start = time.perf_counter()
            results = self._workflow.measure(self._inspection_image)
            _elapsed = time.perf_counter() - _t_start

            # 生成带耗时的摘要文本
            summary = self._workflow.summary_text()
            summary += f"\n\n{'='*40}\n"
            summary += f"执行耗时: {_elapsed*1000:.0f}ms ({_elapsed:.2f}s)"

            # Display results
            self.result_panel.set_results(
                results,
                summary,
                scale_mm=self._workflow.physical_scale_mm,
            )

            # Visualize on inspection canvas
            self._insp_canvas.clear_overlays()
            vis_img = self._workflow.visualize(self._inspection_image)
            self._insp_canvas.load_image(vis_img)

            self._status_text.set(
                f"测量完成: {len(results)} 个目标, "
                f"{sum(1 for t in results if t.valid)} 个有效"
            )

            # Switch to inspection tab
            self._notebook.select(1)

            # Popup notification
            n_valid = sum(1 for t in results if t.valid)
            n_total = len(results)
            messagebox.showinfo(
                "测量完成",
                f"多目标测量执行完毕！\n\n"
                f"检测到 {n_total} 个目标\n"
                f"其中 {n_valid} 个测量有效\n\n"
                f"详情请查看底部结果面板。",
            )

        except Exception as e:
            messagebox.showerror("测量失败", str(e))
        finally:
            self.tool_panel.set_progress(False)

    # ------------------------------------------------------------------
    # Checkerboard calibration
    # ------------------------------------------------------------------

    def _open_calibration(self):
        """Open the interactive checkerboard calibration dialog."""
        CalibrationDialog(
            self.root,
            on_apply=self._apply_calibration,
            on_clear=self._clear_calibration,
        )

    def _apply_calibration(self, data: dict):
        """Store an applied calibration and push the scale into the workflow."""
        scale = float(data["scale_mm_per_px"])
        self._calibration = {
            "scale_mm_per_px": scale,
            "square_size_mm": float(data.get("square_size_mm", 0.0)),
            "num_corners": int(data.get("num_corners", 0)),
            "method": str(data.get("method", "lattice")),
        }
        self._calibration_board_image = data.get("board_image")
        if self._workflow is not None:
            self._workflow.physical_scale_mm = scale
        self._update_calibration_status()
        self._status_text.set("标定已应用")

    def _clear_calibration(self):
        """Remove calibration; measurements fall back to pixel units."""
        self._calibration = None
        self._calibration_board_image = None
        if self._workflow is not None:
            self._workflow.physical_scale_mm = None
        self._update_calibration_status()
        self._status_text.set("标定已清除，结果使用像素单位")

    def _update_calibration_status(self):
        """Refresh the persistent calibration indicator in the status bar."""
        if self._calibration:
            self._calib_status_text.set(
                f"标定 {self._calibration['scale_mm_per_px']:.4f} mm/px "
                f"(棋盘格 {self._calibration['square_size_mm']:.1f}mm)"
            )
        else:
            self._calib_status_text.set("未标定")

    def get_calibration_state(self) -> Optional[Dict[str, Any]]:
        """JSON-safe calibration state for the project manifest."""
        if not self._calibration:
            return None
        return dict(self._calibration)

    def _export_csv(self):
        """Export results (delegated to ResultPanel)."""
        pass  # Handled by ResultPanel._export_csv internally

    # ------------------------------------------------------------------
    # State getters (for project serialization)
    # ------------------------------------------------------------------

    def get_gui_state(self) -> dict:
        """Collect GUI layout state for project manifest."""
        try:
            geometry = self.root.geometry()  # "1600x900+100+50"
        except Exception:
            geometry = "1600x900"
        try:
            window_state = self.root.state()  # "normal" or "zoomed"
        except Exception:
            window_state = "normal"

        # Collect sash positions from PanedWindows
        main_sash = []
        try:
            for i in range(10):  # arbitrary safe max
                coord = self._main_pane.sash_coord(i)
                if coord:
                    main_sash.append(coord[0] if isinstance(coord, tuple) else coord)
                else:
                    break
        except Exception:
            pass

        right_sash = []
        try:
            for i in range(10):
                coord = self._right_pane.sash_coord(i)
                if coord:
                    right_sash.append(coord[0] if isinstance(coord, tuple) else coord)
                else:
                    break
        except Exception:
            pass

        center_sash = []
        try:
            for i in range(10):
                coord = self._center_pane.sash_coord(i)
                if coord:
                    center_sash.append(coord[0] if isinstance(coord, tuple) else coord)
                else:
                    break
        except Exception:
            pass

        return {
            "active_notebook_tab": self._notebook.index(self._notebook.select()),
            "window_geometry": geometry,
            "window_state": window_state,
            "main_pane_sash_positions": main_sash,
            "right_pane_sash_positions": right_sash,
            "center_pane_sash_positions": center_sash,
        }

    def get_matching_state(self) -> dict:
        """Collect template matching settings for project manifest."""
        return {
            "preprocessor_type": self.tool_panel._preproc_var.get(),
            "match_score_threshold": self.tool_panel._score_var.get(),
            "angle_range_deg": float(self.tool_panel.angle_range_half()),
            "angle_step_deg": self.tool_panel._angle_step_var.get(),
            "max_matches": self.tool_panel._max_matches_var.get(),
            "overlap": self.tool_panel._overlap_var.get(),
        }

    def get_tool_list_order(self) -> list:
        """Get ordered list of tool labels from the tool panel treeview."""
        return self.tool_panel.get_tool_list_order()

    def _get_roi_state(self) -> dict:
        """Collect current ROI state from reference canvas."""
        if self._ref_canvas.roi_center is None:
            return {}
        state = {
            "center_row": self._ref_canvas.roi_center[0],
            "center_col": self._ref_canvas.roi_center[1],
            "height": self._ref_canvas.roi_size[0],
            "width": self._ref_canvas.roi_size[1],
            "angle_deg": self._ref_canvas.roi_angle,
            "confirmed": self._ref_canvas.roi_confirmed,
            "alignment_mode": self.tool_panel.get_alignment_mode(),
        }
        if state["alignment_mode"] == "multi_point":
            state["control_points"] = [
                {"row": r, "col": c}
                for r, c in self._ref_canvas.get_control_points()
            ]
        return state

    # ------------------------------------------------------------------
    # State setters (for project deserialization)
    # ------------------------------------------------------------------

    def restore_gui_state(self, gui_state: dict):
        """Restore window geometry, notebook tab, and sash positions."""
        # Restore window geometry
        geometry = gui_state.get("window_geometry", "")
        if geometry:
            try:
                self.root.geometry(geometry)
            except Exception:
                pass

        # Restore window state (normal/zoomed)
        window_state = gui_state.get("window_state", "normal")
        if window_state == "zoomed":
            try:
                self.root.state("zoomed")
            except Exception:
                pass

        # Restore notebook tab
        tab = gui_state.get("active_notebook_tab", 0)
        try:
            self._notebook.select(tab)
        except Exception:
            pass

        # Restore sash positions (deferred via after_idle to let layout settle)
        def _restore_sashes():
            for i, pos in enumerate(gui_state.get("main_pane_sash_positions", [])):
                try:
                    self._main_pane.sashpos(i, int(pos))
                except Exception:
                    pass
            for i, pos in enumerate(gui_state.get("right_pane_sash_positions", [])):
                try:
                    self._right_pane.sashpos(i, int(pos))
                except Exception:
                    pass
            for i, pos in enumerate(gui_state.get("center_pane_sash_positions", [])):
                try:
                    self._center_pane.sashpos(i, int(pos))
                except Exception:
                    pass

        self.root.after(200, _restore_sashes)

    # ------------------------------------------------------------------
    # ROI callbacks
    # ------------------------------------------------------------------

    def _on_roi_changed(self, center_row, center_col, height, width, angle_deg):
        """Called when the ROI is being edited."""
        self.tool_panel.update_roi_info(
            (center_row, center_col), (height, width), angle_deg,
        )

        # Live preview: update template view.
        #
        # Must use the same angle convention as the engine, hence _crop_angle():
        # crop_and_straighten rotates opposite to the box-angle convention, and
        # previewing with the raw angle showed a tilted patch while the engine
        # measured a straightened one — the discrepancy a user would report as
        # "the crop is wrong".
        if self._reference_image is not None:
            patch, _ = crop_and_straighten(
                self._reference_image,
                (center_row, center_col),
                (height, width),
                _crop_angle(angle_deg),
            )
            self.template_view.load_template(patch)

    def _on_roi_confirmed(self, center_row, center_col, height, width, angle_deg):
        """Called when the user confirms the ROI (double-click).

        Also fires while a project is being restored, because restoring locks the
        repaint-ROI.  In that case the workflow already holds the loaded model —
        rebuilding it here would discard the stored alignment strategy and any
        search-free mode, so the event is consumed as a no-op.
        """
        if self._restoring_project:
            return
        if self.tool_panel.get_alignment_mode() == "multi_point":
            # Switch to control-point mode; user places points, then
            # double-clicking again calls _on_control_points_confirmed
            self._ref_canvas.set_mode(CanvasMode.DRAW_CONTROL_POINTS)
            self._ref_canvas.set_roi(
                (center_row, center_col), (height, width), angle_deg
            )
        else:
            self._create_template_from_roi(center_row, center_col,
                                           height, width, angle_deg)

    def _on_control_points_confirmed(self, points):
        """Called when user confirms control points (double-click in
        DRAW_CONTROL_POINTS mode)."""
        if len(points) < 3:
            messagebox.showwarning("提示", "至少需要 3 个控制点")
            return
        roi = self._ref_canvas.roi_center
        if roi is None:
            messagebox.showwarning("提示", "请先绘制 ROI 框")
            return
        self._create_template_from_roi(
            roi[0], roi[1],
            self._ref_canvas.roi_size[0],
            self._ref_canvas.roi_size[1],
            self._ref_canvas.roi_angle,
            control_points=[
                (r, c) for r, c in points
            ],
        )

    def _on_alignment_mode_changed(self, mode_str: str):
        """React to a new alignment mode: canvas mode, hints, and gating.

        ``mode_str`` is the combobox *label* (display text).  Compare against the
        mode key instead, or relabelling an option silently stops the match — the
        original version of this method looked for the literal "多点仿射".

        Note there must be exactly one definition of this method: an earlier
        duplicate further down the class silently overrode this one, so the form
        swap and the execution gate never ran.
        """
        mode = self.tool_panel.get_alignment_mode()

        if mode == "obb":
            # A detector finds its own boxes, so ROI drawing is not just
            # unnecessary but misleading: the user would draw a box that nothing
            # ever reads.
            if self._ref_canvas.get_mode() in (CanvasMode.DRAW_ROI,
                                               CanvasMode.DRAW_CONTROL_POINTS):
                self._ref_canvas.clear_control_points()
            # Always end in BROWSE, regardless of the previous mode: a detector
            # reads no ROI, so leaving the canvas armed for drawing invites the
            # user to draw a box that nothing will ever consult.
            self._ref_canvas.set_mode(CanvasMode.BROWSE)
            self._sync_detector_state()
            return

        # Template modes need the ROI drawing mode back.
        if mode == "multi_point":
            self._ref_canvas.set_mode(CanvasMode.DRAW_CONTROL_POINTS)
            self._status_text.set("对齐模式: 多点仿射 — 点击放置 ≥3 个控制点")
        else:
            if self._ref_canvas.get_mode() == CanvasMode.DRAW_CONTROL_POINTS:
                self._ref_canvas.clear_control_points()
            self._ref_canvas.set_mode(CanvasMode.DRAW_ROI)
            self._status_text.set("对齐模式: 旋转框 — 画旋转矩形")

    # ------------------------------------------------------------------
    # Detector-backed (OBB) localisation
    # ------------------------------------------------------------------

    def _browse_obb_model(self):
        """Pick a detector weight file."""
        filepath = filedialog.askopenfilename(
            title="选择 OBB 模型文件",
            filetypes=[("模型权重", "*.pt *.torchscript"), ("所有文件", "*.*")],
        )
        if not filepath:
            return
        self.tool_panel.set_obb_model(filepath)
        self.tool_panel.set_obb_status("已选择模型，点击「载入模型并自检」", None)

    def _load_obb_source(self):
        """Instantiate the detector adapter, or explain why it is unavailable.

        Imported lazily: ultralytics and torch are heavy and may be absent.  A
        missing dependency must produce an actionable message, not a traceback
        from inside a GUI event handler.
        """
        try:
            from measure_obb.ultralytics_source import UltralyticsObbSource
        except ImportError as exc:
            messagebox.showerror(
                "缺少依赖",
                "OBB 定位需要 ultralytics，当前环境未安装。\n\n"
                "请在运行本程序的环境中安装：\n    pip install ultralytics\n\n"
                f"（详细信息：{exc}）",
            )
            return None

        settings = self.tool_panel.get_obb_settings()
        path = settings["model_path"]
        if not path:
            messagebox.showwarning("提示", "请先选择 OBB 模型文件")
            return None
        try:
            return UltralyticsObbSource(
                path, conf=settings["conf"], imgsz=settings["imgsz"])
        except FileNotFoundError as exc:
            messagebox.showerror("模型不存在", str(exc))
        except Exception as exc:  # noqa: BLE001 - surface any loader failure
            messagebox.showerror("模型载入失败",
                                 f"{type(exc).__name__}: {exc}")
        return None

    def _load_obb_model(self):
        """Attach a detector, self-check it on the reference image, then teach.

        The self-check is the point: it runs the detector on the reference image
        and refuses to build a model that finds nothing, because such a model
        would report zero targets on every future inspection with no indication
        that the cause was setup rather than the part being absent.
        """
        source = self._load_obb_source()
        if source is None:
            return

        self.tool_panel.set_obb_model(source.model_path, source.model_sha256)

        try:
            observations = source.detect(self._reference_image)
        except Exception as exc:  # noqa: BLE001 - inference failures vary by backend
            self.tool_panel.set_obb_status(f"自检失败：{exc}", False)
            messagebox.showerror("自检失败", f"在参考图上推理时出错：\n{exc}")
            return

        # Every detection becomes a selectable anchor, best first, so the user can
        # point at the actual part rather than a class that may have 166 members.
        self.tool_panel.set_obb_detections(observations)

        if not observations:
            self.tool_panel.set_obb_status("自检未检出任何目标", False)
            messagebox.showwarning(
                "自检未检出目标",
                "该模型在参考图上没有检出任何目标，无法建立定位基准。\n\n"
                "请确认参考图与模型适用的场景一致，或降低置信度阈值后重试。",
            )
            return

        # The list is ordered by confidence and the first entry is preselected, so
        # the default is the highest-scoring detection.
        best = self.tool_panel.get_anchor_observation() or observations[0]
        summary = self._summarise_detections(observations)
        self.tool_panel.set_obb_status(
            f"自检通过：检出 {len(observations)} 个目标（{summary}）；"
            f"锚点已选 {best.class_name or best.class_id}_{self.tool_panel.get_anchor_index()}",
            True,
        )

        strategy = ObbAlignment()
        self._workflow = MultiTargetWorkflow()
        self._workflow._alignment = strategy
        try:
            strategy.teach(
                self._reference_image,
                source=source,
                anchor_class_id=best.class_id,
                anchor_observation=best,
                min_score=self.tool_panel.get_obb_settings()["conf"],
                # Persist the detector's identity so a reopened project knows which
                # model produced it and can reload it automatically.  Without this
                # the manifest recorded an empty model_ref and every load started
                # from scratch, asking the user to browse for the file again.
                model_ref=source.serialize(),
            )
        except ValueError as exc:
            self.tool_panel.set_obb_status(f"建模失败：{exc}", False)
            messagebox.showerror("建模失败", str(exc))
            return

        # Show the chosen anchor box and let the user change the pick.
        self._obb_observations = observations
        self._show_obb_preview(best)
        self._refresh_obb_template_view(best)
        self.tool_panel.set_template_created(True)
        self.tool_panel.set_detector_ready(True)
        index = self.tool_panel.get_anchor_index()
        self._status_text.set(
            f"OBB 模型已载入：锚点 {best.class_name or best.class_id}_{index}，"
            f"检出 {len(observations)} 个目标")

    @staticmethod
    def _summarise_detections(observations) -> str:
        """Count detections per class name, most frequent first."""
        counts: Dict[str, int] = {}
        for obs in observations:
            name = obs.class_name or str(obs.class_id)
            counts[name] = counts.get(name, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: -kv[1])
        return ", ".join(f"{name}×{count}" for name, count in ordered[:4])

    def _show_obb_preview(self, observation) -> None:
        """Draw the selected anchor box so the user can confirm or change it.

        Runs with ``_restoring_project`` set for the same reason project loading
        does: ``confirm_roi()`` fires the *interactive* "user confirmed the ROI"
        callback, which for a detector mode is refused by the template guard and
        pops a warning about template search.  Nothing is being taught here — the
        box is only being shown — so the callback must not run.
        """
        if observation is None or observation.corners is None:
            return
        self._restoring_project = True
        try:
            self._ref_canvas.clear_control_points()
            # Negate: observations carry the engine's angle convention (CCW+, as
            # compute_rotated_box_corners and every manifest box angle use), while
            # ImageCanvas stores ROI angles CW+ (its rotate handle derives them from
            # arctan2 in image coordinates and negates only when drawing).  Passing
            # the raw value drew a mirrored box — measured 41.9 px of corner error on
            # a real detection, versus 0.0 when negated.
            self._ref_canvas.set_roi(
                observation.center, observation.size, -observation.angle_deg)
            self._ref_canvas.confirm_roi()
        finally:
            self._restoring_project = False
        self._status_text.set(
            f"锚点框：中心 ({observation.row:.0f}, {observation.col:.0f})，"
            f"角度 {observation.angle_deg:.1f}°，分数 "
            f"{'n/a' if observation.score is None else f'{observation.score:.3f}'}")

    def _on_obb_settings_changed(self):
        """Re-teach against the anchor box the user selected.

        The anchor is a specific detection, not a class: with 166 ships on one
        image, "the ship class" does not say which ship defines the patch frame and
        the taught pose.  Changing the pick therefore rebuilds the model.
        """
        if self.tool_panel.get_alignment_mode() != "obb":
            return
        if self._workflow is None or not self.tool_panel._obb_detections:
            return

        chosen = self.tool_panel.get_anchor_observation()
        if chosen is None:
            self.tool_panel.set_obb_status("未选择锚点框", False)
            return

        strategy = self._workflow._alignment
        try:
            strategy.teach(
                self._reference_image,
                source=strategy.source,
                anchor_class_id=chosen.class_id,
                anchor_observation=chosen,
                min_score=self.tool_panel.get_obb_settings()["conf"],
                # Keep the recorded identity: re-teaching a different anchor must
                # not erase which model this project belongs to.
                model_ref=strategy.model_ref or None,
            )
        except ValueError as exc:
            self.tool_panel.set_obb_status(f"建模失败：{exc}", False)
            return

        self._show_obb_preview(chosen)
        # Refresh the template view too: the anchor box defines the patch frame the
        # tools live in, so showing the previous box's patch after the frame moved
        # would misrepresent where a tool actually measures.
        self._refresh_obb_template_view(chosen)
        index = self.tool_panel.get_anchor_index()
        self.tool_panel.set_obb_status(
            f"锚点已换为 {chosen.class_name or chosen.class_id}_{index}："
            f"中心 ({chosen.row:.0f}, {chosen.col:.0f})，"
            f"角度 {chosen.angle_deg:.1f}°",
            True)

    def _refresh_obb_template_view(self, observation) -> None:
        """Show the anchor box's straightened patch in the template view.

        Tools are defined in patch coordinates, so the template view must show the
        frame those coordinates refer to.  Without this the view keeps whatever the
        ROI preview last drew, which for a detector mode is a different box.

        Needs no detector: ``align()`` derives the patch from the anchor geometry
        alone, which is why this works while restoring a project — before the model
        has been reloaded.
        """
        if observation is None or self._reference_image is None:
            return
        strategy = self._workflow._alignment if self._workflow else None
        if strategy is None or strategy.nominal_size is None:
            return
        try:
            patch = strategy.align(
                self._reference_image, observation.row, observation.col, 0.0
            ).patch
        except Exception:  # noqa: BLE001 - preview must never break the load
            return
        self.template_view.load_template(patch)

    def restore_obb_state(self) -> None:
        """Rebuild detector-backed state after loading an OBB project.

        Called by the project loader once the workflow is in place.  Three things
        are restored, in order of how much the user notices their absence:

        1. **The template view** — it must show the straightened patch, since that
           is the frame the tools live in.  This needs no detector: the patch
           follows from the anchor geometry already in the manifest.
        2. **The recorded model** — the path and digest are read back into the panel
           so a reopened project does not ask the user to browse for a file it
           already knows.
        3. **The detector itself** — reloaded automatically from the recorded path
           when that file still exists.  A detector is deliberately never stored
           inside a project (that is what keeps torch out of the model asset), so
           it must be re-created; doing it silently is what makes reopening feel
           like reopening rather than reconfiguring.

        Failure at step 3 is reported, not fatal: the model geometry is intact and
        the user can still point at a different weights file.
        """
        if self._workflow is None:
            return
        strategy = self._workflow._alignment
        if getattr(strategy, "mode_name", None) != "obb":
            return

        # 1. Template view from the stored anchor geometry (no detector needed).
        anchor = strategy.anchor_observation
        if anchor is None and strategy.nominal_size is not None:
            anchor = _AnchorStub(strategy.box_center, strategy.box_size,
                                 strategy.box_angle_deg)
        if anchor is not None:
            self._refresh_obb_template_view(anchor)

        # 2. Panel fields from the recorded model identity.
        model_ref = strategy.model_ref or {}
        if model_ref:
            self.tool_panel.set_obb_model(
                model_ref.get("path", ""), model_ref.get("sha256"))
            if model_ref.get("imgsz") is not None:
                self.tool_panel._obb_imgsz_var.set(str(int(model_ref["imgsz"])))
            if model_ref.get("conf") is not None:
                self.tool_panel._obb_conf_var.set(float(model_ref["conf"]))
            # Class names are only needed to label entries; the anchor list itself
            # is rebuilt from a fresh detection below, so nothing to set here.

        # 3. Reload the detector from the recorded path.
        path = model_ref.get("path")
        if not path:
            self.tool_panel.set_obb_status(
                "工程未记录模型路径，请选择模型文件后点击「载入模型并自检」", False)
            # Gate execution too: without a detector a run returns zero targets,
            # which reads as "the part is absent" rather than "no model attached".
            self.tool_panel.set_detector_ready(False)
            return
        if not os.path.isfile(path):
            self.tool_panel.set_obb_status(
                f"记录的模型文件不存在：{path}\n请重新选择模型文件", False)
            self.tool_panel.set_detector_ready(False)
            return

        source = self._load_obb_source()
        if source is None:
            # _load_obb_source already reported why.
            self.tool_panel.set_detector_ready(False)
            return

        mismatch = None
        if hasattr(source, "verify_matches"):
            mismatch = source.verify_matches(model_ref)

        strategy._source = source
        self._obb_observations = strategy.observations_for(self._reference_image)
        self.tool_panel.set_obb_detections(self._obb_observations)
        self.tool_panel.set_detector_ready(True)
        self.tool_panel.set_obb_status(
            (f"已自动载入模型：{os.path.basename(path)}"
             + (f"\n⚠ {mismatch}" if mismatch else "，指纹一致")),
            mismatch is None,
        )
        self._status_text.set(
            f"OBB 工程已打开：模型 {os.path.basename(path)} 已自动载入")

    def _sync_detector_state(self) -> None:
        """Reflect whether a detector is attached, for the current mode.

        Called when the mode changes: an OBB project that has just been loaded has
        geometry but no detector (it is never persisted), so execution must stay
        blocked until one is chosen rather than silently returning no targets.
        """
        if self.tool_panel.get_alignment_mode() != "obb":
            self.tool_panel.set_detector_ready(True)
            return
        strategy = self._workflow._alignment if self._workflow else None
        attached = getattr(strategy, "source", None) is not None
        self.tool_panel.set_detector_ready(attached)
        # Report the unattached case even with no workflow at all: switching to OBB
        # before loading anything is exactly when the user needs to be told what
        # the next step is, and it is when an enabled Execute would be most
        # misleading (it would report zero targets as though the part were absent).
        if not attached:
            self.tool_panel.set_obb_status(
                "模型未载入：请选择模型文件并点击「载入模型并自检」", False)

    # ------------------------------------------------------------------
    # Template creation
    # ------------------------------------------------------------------

    def _create_template(self):
        """Teach the current alignment strategy.

        Dispatches on the alignment mode: a detector needs a model and no ROI,
        while template modes need the ROI the user drew.  Keeping both behind one
        button matches how the user thinks about it ("set up the locator"), and the
        button's label changes with the mode to say which it will do.
        """
        if self._reference_image is None:
            messagebox.showwarning("提示", "请先加载参考图")
            return

        if self.tool_panel.get_alignment_mode() == "obb":
            self._load_obb_model()
            return

        roi = self._ref_canvas.roi_center
        if roi is None:
            messagebox.showwarning("提示", "请在参考图上绘制旋转框")
            return

        self._create_template_from_roi(
            roi[0], roi[1],
            self._ref_canvas.roi_size[0],
            self._ref_canvas.roi_size[1],
            self._ref_canvas.roi_angle,
        )

    def _create_template_from_roi(self, center_row, center_col, height, width,
                                   angle_deg, control_points=None):
        """Create the MultiTargetWorkflow template from ROI parameters.

        Args:
            control_points: Optional list of (row, col) for multi-point
                            affine alignment.  If given, the alignment
                            strategy is switched to MultiPointAlignment.
        """
        if self._reference_image is None:
            return

        # The widget owns the integer range; read it, never re-parse text here.
        angle_val = float(self.tool_panel.angle_range_half())
        angle_range = self._symmetric_angle_range(angle_val)

        # Create/update workflow
        if self._workflow is None:
            self._workflow = MultiTargetWorkflow()

        # Apply the applied preprocessor config (parameters included, not just the
        # type -- the parameters decide the template pixels).
        preprocessor = self._build_display_and_teach_preprocessor()

        # Set alignment strategy based on mode.
        #
        # This path builds a template search, so it may only run for modes that
        # actually search.  A loaded ``fixed_roi``/``none`` model would otherwise
        # be silently upgraded into template matching by any stray click on
        # "create template", discarding the strategy the asset specified.  Those
        # modes teach through teach_without_search() instead, reached by loading
        # such a model (no interactive teaching flow exists for them yet).
        current_mode = self._workflow._alignment.mode_name
        if current_mode not in ("single_box", "multi_point"):
            # Say what the user sees in the combobox, not the internal key: the
            # label table is the single source of truth for these names.
            shown = self.tool_panel.ALIGNMENT_MODE_LABELS.get(
                current_mode, current_mode)
            messagebox.showwarning(
                "提示",
                f"当前对齐方式为「{shown}」，不做模板搜索。\n"
                f"如需改为模板匹配，请先将对齐方式改为「旋转框」后重新创建。",
            )
            return

        use_multi_point = (
            control_points is not None and len(control_points) >= 3
        )
        if use_multi_point:
            strategy = MultiPointAlignment()
        else:
            strategy = SingleBoxAlignment()
        self._workflow._alignment = strategy

        self._workflow.teach_template(
            self._reference_image,
            center=(center_row, center_col),
            size=(height, width),
            angle_deg=angle_deg,
            preprocessor=preprocessor,
            angle_range=angle_range,
            coarse_fine=True,
            coarse_angle_step=5.0,
            # Every matching setting comes from one source, so a control cannot
            # be shown to the operator and then dropped on the way to the model.
            **self.tool_panel.matching_kwargs(),
        )
        self.tool_panel.update_pyramid_factor(max(height, width))

        # For multi-point, register control points with the alignment
        if use_multi_point and isinstance(strategy, MultiPointAlignment):
            for i, (r, c) in enumerate(control_points):
                strategy.add_control_point(
                    f"cp_{i}", float(r), float(c))
            strategy.build_all_control_point_templates()
            # Control points build their own TemplatePoints, so the matcher
            # settings have to be applied to each of them explicitly.
            settings = self.tool_panel.matching_kwargs()
            for point in getattr(strategy, "_control_points", []):
                template_point = getattr(point, "template_point", None)
                if template_point is None:
                    continue
                template_point.algorithm = settings["algorithm"]
                template_point.metric = settings["metric"]
                template_point.min_verify_level = settings["min_verify_level"]

        # Update template view
        self.template_view.load_template(self._workflow.template_image)

        # Clear existing measurement tools
        self.tool_panel.clear_tool_list()
        self.template_view.clear_tools()
        self._workflow.clear_measurements()

        # Enable execute
        self.tool_panel.set_template_created(True)
        pass  # toolbar removed, state managed by tool_panel
        self._status_text.set(f"模板已创建: {width:.0f}×{height:.0f} @ {angle_deg:.1f}°")
        self._refresh_display_if_enhanced()

        # Popup notification
        from measure.preview import describe_config

        preproc_name = describe_config(self._preprocessor_config)
        messagebox.showinfo(
            "模板创建完成",
            f"模板已成功创建！\n\n"
            f"尺寸: {width:.0f} × {height:.0f} px\n"
            f"角度: {angle_deg:.1f}°\n"
            f"预处理: {preproc_name}\n\n"
            f"现在可以在右侧模板预览上添加测量工具。",
        )

    # ------------------------------------------------------------------
    # Template tool callbacks
    # ------------------------------------------------------------------

    def _on_template_tool_added(self, object_type: str, label: str, params: dict):
        """A measurement tool was added on the template view."""
        if self._workflow is None:
            return

        self._workflow.add_measurement(object_type, label, **params)
        self.tool_panel.add_tool_to_list(label, object_type)

        self._status_text.set(f"已添加测量工具: {label} ({object_type})")

    def _on_template_tool_removed(self, label: str):
        """A measurement tool was removed from the template view."""
        if self._workflow is None:
            return

        self._workflow.remove_measurement(label)
        self.tool_panel.remove_tool_from_list(label)

    def _on_template_tool_edited(self, label: str, params: dict):
        """A measurement tool was edited on the template view (double-click or re-click)."""
        if self._workflow is None:
            return

        # Sync edited params to the workflow measurement_def
        self._workflow.update_measurement(label, **params)

        self._status_text.set(f"已更新测量工具: {label}")

    def _on_tool_edit(self, label: str):
        """Edit a tool's parameters (triggered from tool panel Edit button).

        Opens the parameter dialog pre-filled with the tool's current params.
        Updates both the template_view overlay and workflow measurement_def.
        """
        # Find the tool in template_view
        tool = None
        for t in self.template_view._tools:
            if t["label"] == label:
                tool = t
                break

        if tool is None:
            # Composed measurements live only in the workflow (they draw nothing
            # on the reference image), so editing one has to go through the same
            # dependency picker used to create it.
            self._edit_composed_measurement(label)
            return

        obj_type = tool["object_type"]
        params = tool["params"]

        from .dialogs import (
            EdgePairDialog,
            EdgePointDialog,
            FitCircleDialog,
            FitLineDialog,
            TemplateMatchPointDialog,
        )

        dlg_params = None
        if obj_type == "EdgePoint":
            dlg_params = EdgePointDialog.ask(self.root, params=dict(params))
        elif obj_type == "EdgePair":
            dlg_params = EdgePairDialog.ask(self.root, params=dict(params))
        elif obj_type == "FitLine":
            dlg_params = FitLineDialog.ask(self.root, params=dict(params))
        elif obj_type == "FitCircle":
            dlg_params = FitCircleDialog.ask(self.root, params=dict(params))
        elif obj_type == "TemplateMatchPoint":
            dlg_params = TemplateMatchPointDialog.ask(self.root, params=dict(params))

        if dlg_params is None:
            return  # User cancelled

        # Update template_view tool params and redraw overlay
        params.update(dlg_params)
        self.template_view._redraw_tools()

        # Update workflow measurement_def
        if self._workflow is not None:
            self._workflow.update_measurement(label, **dlg_params)

        self._status_text.set(f"已更新测量工具: {label}")

    def _on_tool_delete(self, label: str):
        """Delete a tool from the tool panel."""
        if self._workflow is None:
            return

        self._workflow.remove_measurement(label)
        self.template_view.remove_tool(label)
        self.tool_panel.remove_tool_from_list(label)

        self._status_text.set(f"已删除测量工具: {label}")

    def _on_debug_save_changed(self, enabled: bool):
        """Toggle debug image saving."""
        if self._workflow is None:
            return
        if enabled and self._current_project_dir:
            import time
            debug_dir = os.path.join(
                self._current_project_dir,
                f"debug_{time.strftime('%Y%m%d_%H%M%S')}",
            )
            self._workflow.debug_dir = debug_dir
        else:
            self._workflow.debug_dir = None

    def _on_tool_visibility_changed(self, label: str, visible: bool):
        """Toggle tool overlay visibility."""
        if visible:
            self.template_view.show_tool(label)
        else:
            self.template_view.hide_tool(label)

    def _on_add_composed(self, obj_type: str, label: str, params: dict):
        """Add a composed measurement from the tool panel."""
        if self._workflow is None:
            return

        self._workflow.add_measurement(obj_type, label, **params)
        self.tool_panel.add_tool_to_list(label, obj_type)

        self._status_text.set(f"已添加组合测量: {label} ({obj_type})")

    def _edit_composed_measurement(self, label: str):
        """Edit a composed measurement's input labels.

        A composed tool has no geometry on the reference image, so the generic
        edit path cannot find it.  Reopening the dependency picker (pre-filled,
        with the same type filter as creation) is the only way to fix a wrong
        input without deleting and re-adding the tool.
        """
        if self._workflow is None:
            messagebox.showwarning("提示", f"未找到工具: {label}")
            return

        from measure.object_specs import OBJECT_SPECS

        definition = next(
            (d for d in self._workflow.measurement_defs if d["label"] == label),
            None,
        )
        spec = OBJECT_SPECS.get(definition["object_type"]) if definition else None
        if definition is None or spec is None or not spec.is_composed:
            messagebox.showwarning("提示", f"未找到工具: {label}")
            return

        entries = [
            (d["label"], d["object_type"])
            for d in self._workflow.measurement_defs
            if d["label"] != label
        ]
        candidates = composable_candidates(entries, list(spec.deps))
        if any(not slot for slot in candidates):
            messagebox.showwarning("提示", "当前没有满足该组合测量输入类型的工具。")
            return

        from .dialogs import ComposedMeasureDialog

        title = COMPOSED_TITLES.get(
            spec.object_type, {}).get("dialog", spec.object_type)
        result = ComposedMeasureDialog.ask(
            self.root,
            title=title,
            input_labels=candidates,
            param_keys=list(spec.dep_param_names),
            params=dict(definition["params"]),
        )
        if not result:
            return

        try:
            self._workflow.update_measurement(label, **result)
        except ValueError as error:
            messagebox.showerror("提示", str(error))
            return
        self._status_text.set(f"已更新组合测量: {label}")

    # ------------------------------------------------------------------
    # Parameter change callbacks
    # ------------------------------------------------------------------

    def _sync_workflow_params(self):
        """Sync tool panel params to the workflow before execution."""
        if self._workflow is None:
            return
        self._workflow.match_score_threshold = self.tool_panel._score_var.get()
        self._workflow.max_matches = self.tool_panel._max_matches_var.get()
        self._workflow.overlap = self.tool_panel._overlap_var.get()
        angle_val = float(self.tool_panel.angle_range_half())
        self._workflow.angle_range = self._symmetric_angle_range(angle_val)
        point = self._current_template_point()
        if point is not None:
            decimate, max_size = self.tool_panel.pyramid_config()
            point.set_pyramid(decimate, max_size)

    def _on_preprocessor_changed(self, name: str):
        if self._workflow:
            self._status_text.set(f"预处理已切换: {name} (重新创建模板生效)")
        if self._preview_dialog is not None:
            if self._preview_dialog.winfo_exists():
                self._preview_dialog.set_type(name)
            else:
                self._preview_dialog = None
        self._refresh_display_if_enhanced()

    # ------------------------------------------------------------------
    # Preprocessing preview
    # ------------------------------------------------------------------

    def _on_preprocessor_apply(self, config: Dict[str, Any]) -> None:
        """Commit the tool panel's drafted preprocessor config.

        Saving here does not rebuild the template on its own: re-teaching would
        discard the measurement tools, and the operator asked for an explicit
        save, not an implicit one.  The model picks the config up the next time
        a template is created, and a taught model saves it into the manifest.
        """
        self._preprocessor_config = dict(config)
        taught = (self._workflow is not None
                  and bool(getattr(self._workflow, "is_taught", False)))
        if taught:
            self._status_text.set(
                "预处理参数已保存；重新创建模板后生效（当前模板仍用旧参数）"
            )
        else:
            self._status_text.set("预处理参数已保存；创建模板时生效")
        if self._preview_dialog is not None and self._preview_dialog.winfo_exists():
            self._preview_dialog.set_committed(dict(config))
        self._refresh_display_if_enhanced()

    def _preview_template_patch(self) -> Optional[np.ndarray]:
        """The straightened template patch the preview should show, if any."""
        if self._workflow is None:
            return None
        alignment = getattr(self._workflow, "_alignment", None)
        patch = getattr(alignment, "template_image", None)
        return None if patch is None else np.asarray(patch)

    def _open_preprocessor_preview(self) -> None:
        """Open (or focus) the non-modal preprocessing preview window."""
        if self._preview_dialog is not None and self._preview_dialog.winfo_exists():
            self._preview_dialog.lift()
            self._preview_dialog.focus_set()
            return

        patch = self._preview_template_patch()
        if patch is None and self._inspection_image is None:
            messagebox.showinfo(
                "预处理预览",
                "请先加载参考图并创建模板，或加载检测图后再预览。",
            )
            return

        initial = "raw"
        if self._workflow is not None:
            alignment = getattr(self._workflow, "_alignment", None)
            point = getattr(alignment, "template_point", None)
            if point is not None and getattr(point, "preprocessor", None) is not None:
                initial = point.preprocessor.serialize().get("type", "raw")

        self._preview_dialog = PreprocessorPreviewDialog(
            self.root,
            template_patch=patch,
            inspection_image=self._inspection_image,
            initial_type=initial,
            initial_config=dict(self._preprocessor_config),
        )

    def _on_show_enhanced_toggled(self) -> None:
        """Mirror (or stop mirroring) preprocessing onto the main canvases."""
        self._show_enhanced = bool(self._show_enhanced_var.get())
        self._apply_display_preprocessing()

    def _refresh_display_if_enhanced(self) -> None:
        """Re-apply the enhanced display and re-point the preview after new inputs."""
        if self._show_enhanced:
            self._apply_display_preprocessing()
        if self._preview_dialog is not None and self._preview_dialog.winfo_exists():
            self._preview_dialog.set_sources(
                self._preview_template_patch(), self._inspection_image
            )

    def _build_display_and_teach_preprocessor(self):
        """Instantiate the applied preprocessor config.

        Single source for the "enhanced display" and the teach paths, so the
        preview, the canvas and the saved model all use the same parameters.
        """
        from measure.measure_template import preprocessor_from_config

        return preprocessor_from_config(dict(self._preprocessor_config))

    def _display_preprocessor(self):
        """Build the preprocessor the main window display is currently using."""
        from measure.measure_template import RawPreprocessor

        if not self._show_enhanced:
            return RawPreprocessor()
        return self._build_display_and_teach_preprocessor()

    def _apply_display_preprocessing(self) -> None:
        """Re-render the template view and canvases with (or without) enhancement.

        Read-only: nothing here touches the workflow, the ROI, or overlays.  The
        template patch keeps its shape (preprocessing is per-pixel or
        neighbourhood-local), so tool coordinates stay valid and
        ``clear_tools=False`` is safe.
        """
        from measure.preview import to_display_uint8

        preprocessor = self._display_preprocessor()

        patch = self._preview_template_patch()
        if patch is not None:
            try:
                enhanced = to_display_uint8(preprocessor(patch))
                self.template_view.load_template(enhanced, clear_tools=False)
            except Exception as exc:
                self._status_text.set(f"模板增强显示失败: {exc}")

        for canvas, image in (
            (self._ref_canvas, self._reference_image),
            (self._insp_canvas, self._inspection_image),
        ):
            if canvas is None or image is None:
                continue
            try:
                state = canvas.get_view_state()
                canvas.load_image(to_display_uint8(preprocessor(image)))
                canvas.set_view_state(state)
            except Exception as exc:
                self._status_text.set(f"画布增强显示失败: {exc}")

    def _on_score_threshold_changed(self, value: float):
        if self._workflow:
            self._workflow.match_score_threshold = value

    @staticmethod
    def _symmetric_angle_range(half: float) -> tuple:
        """Turn a non-negative half-range into the engine's ``(min, max)`` pair.

        Args:
            half: Rotation half-range in degrees, as shown by the tool panel.

        Returns:
            ``(-half, half)``, or ``(0.0, 0.0)`` for a zero range so a "no
            rotation search" model is not written as ``-0.0``.
        """
        return (-half, half) if half else (0.0, 0.0)

    def _on_angle_range_changed(self, value: int):
        if self._workflow:
            self._workflow.angle_range = self._symmetric_angle_range(float(value))

    def _on_max_matches_changed(self, value: int):
        if self._workflow:
            self._workflow.max_matches = value

    def _on_overlap_changed(self, value: float):
        if self._workflow:
            self._workflow.overlap = value

    def _current_template_point(self):
        """The taught template point of the active strategy, if any."""
        alignment = getattr(self._workflow, "_alignment", None)
        return getattr(alignment, "template_point", None)

    def _on_algorithm_changed(self, algorithm: str):
        """Switch the matcher on the taught template.

        No re-teach is needed: the search reads the attribute when it runs, so
        switching only affects the next measurement.
        """
        point = self._current_template_point()
        if point is not None:
            point.algorithm = str(algorithm)

    def _on_verify_level_changed(self, level: int):
        """Apply the refinement depth to the taught template."""
        point = self._current_template_point()
        if point is not None:
            point.min_verify_level = max(0, int(level))

    def _on_metric_changed(self, metric: str):
        """Apply the Halcon Metric policy to the taught template."""
        point = self._current_template_point()
        if point is not None:
            point.metric = str(metric)

    def _on_pyramid_changed(self, decimate: int, max_template_size: int):
        """Apply pyramid settings to the taught template and refresh the ratio."""
        point = self._current_template_point()
        if point is None:
            self.tool_panel.update_pyramid_factor()
            return
        point.set_pyramid(decimate, max_template_size)
        self.tool_panel.update_pyramid_factor(max(point.edge_template.shape[:2]))

    def _template_roi_warnings(self) -> List[Dict[str, Any]]:
        """Box-containment issues for the current template (empty when it fits)."""
        point = self._current_template_point()
        if point is None:
            return []
        return template_roi_issues(
            self._get_roi_state(),
            float(point.click_col), float(point.click_row),
            float(point.template_size),
        )

    def _template_fit_warnings(self):
        """Fit issues between the taught template and the frame it is searched on.

        The search never pads: a pose whose footprint leaves the frame is
        skipped. A template as wide as the frame therefore matches at zero
        rotation only, which is invisible until a part arrives rotated.
        """
        point = self._current_template_point()
        if point is None or self._reference_image is None:
            return []
        frame = self._inspection_image if self._inspection_image is not None else (
            self._reference_image)
        return check_support_fits_search_area(
            (float(frame.shape[0]), float(frame.shape[1])),
            (float(point.edge_template.shape[0]), float(point.edge_template.shape[1])),
            (float(np.deg2rad(point.angle_range[0])),
             float(np.deg2rad(point.angle_range[1]))),
        )

    def _warn_template_fit(self, action: str) -> None:
        """Warn when the template cannot be searched over the requested angles."""
        issues = self._template_fit_warnings()
        if not issues:
            self._fit_warning_signature = None
            return
        signature = tuple(sorted((issue["kind"], issue["limb"]) for issue in issues))
        if signature == getattr(self, "_fit_warning_signature", None):
            return
        self._fit_warning_signature = signature
        detail = "\n".join(f"· {issue['message']}" for issue in issues)
        messagebox.showwarning(
            "模板装不进图像",
            f"{action}前检查到模板与搜索范围不匹配：\n{detail}\n\n"
            "引擎不会对超出画面的位姿做补零匹配，这些角度会被直接跳过，"
            "旋转件可能因此找不到。请减小模板尺寸，或缩小角度搜索范围。",
        )

    def _warn_template_roi(self, action: str) -> None:
        """Warn when the taught box is smaller than the template support.

        The box is the patch the engine straightens, not a search region, so a
        box that merely *equals* the template is fine; only a box that cannot
        contain the template is a problem. Shown once per distinct problem set:
        repeating it on every save would train the operator to dismiss it.
        """
        issues = self._template_roi_warnings()
        if not issues:
            self._roi_warning_signature = None
            return
        signature = tuple(
            (issue["side"], round(float(issue["available"]), 3)) for issue in issues)
        if signature == getattr(self, "_roi_warning_signature", None):
            return
        self._roi_warning_signature = signature
        detail = "\n".join(f"· {issue['message']}" for issue in issues)
        messagebox.showwarning(
            "旋转框装不下模板",
            f"{action}前检查到旋转框小于模板支撑：\n{detail}\n\n"
            "框小于模板时，拉正后的 patch 会比模板小，模板匹配会失败或偏移。"
            "请把框放大到至少 模板尺寸（推荐每边再留 20–50px）。",
        )

    def _on_control_points_confirmed(self, points: list):
        """Handle multi-point control point confirmation (double-click)."""
        if self._reference_image is None:
            return
        if len(points) < 3:
            messagebox.showwarning("提示", "多点仿射需要至少 3 个控制点")
            return

        alignment = MultiPointAlignment()
        angle_val = float(self.tool_panel.angle_range_half())
        alignment.set_parent_search_angle_range(
            self._symmetric_angle_range(angle_val))

        for i, (row, col) in enumerate(points):
            alignment.add_control_point(
                label=f"cp_{i}", ref_row=float(row), ref_col=float(col),
                template_size=40,
            )

        if self._workflow is None:
            self._workflow = MultiTargetWorkflow()

        preprocessor = self._build_display_and_teach_preprocessor()

        alignment.teach(self._reference_image, preprocessor)
        self._workflow.alignment = alignment

        tmpl_img = alignment.template_image
        if tmpl_img is not None:
            self.template_view.load_template(tmpl_img)

        self.tool_panel.clear_tool_list()
        self.tool_panel.set_template_created(True)
        self._teaching = True
        self._ref_canvas.confirm_control_points()

        h, w = tmpl_img.shape if tmpl_img is not None else (0, 0)
        pp_name = self.tool_panel._preproc_var.get()
        messagebox.showinfo(
            "模板创建成功",
            f"对齐模式: 多点仿射\n控制点: {len(points)} 个\n"
            f"模板尺寸: {w}×{h} px\n预处理: {pp_name}",
        )
        self._status_text.set(
            f"模板已创建 (多点仿射, {len(points)} 控制点, {w}×{h})"
        )
        self._refresh_display_if_enhanced()

    def get_alignment_state(self) -> dict:
        """Collect alignment mode and control points for project serialization."""
        # Route through the panel's mapping instead of re-testing the Chinese
        # label here, so a second hard-coded comparison cannot disagree with
        # get_alignment_mode() about what the combobox currently means.
        state: dict = {"mode": self.tool_panel.get_alignment_mode()}
        if state["mode"] == "multi_point":
            points = self._ref_canvas.get_control_points()
            state["control_points"] = [
                {"label": f"cp_{i}", "ref_row": r, "ref_col": c}
                for i, (r, c) in enumerate(points)
            ]
        return state

    def _on_export_csv(self):
        """Export results (handled by ResultPanel)."""
        self.result_panel._export_csv()

    # ------------------------------------------------------------------
    # Result callbacks
    # ------------------------------------------------------------------

    def _on_target_selected(self, target: TargetResult):
        """A target was selected in the result panel."""
        # Scroll the inspection canvas to show this target
        if self._inspection_image is not None:
            # Draw a highlight on the inspection canvas or just navigate
            self._status_text.set(
                f"选中 Target #{target.id}: "
                f"({target.center_row:.1f}, {target.center_col:.1f}) "
                f"score={target.score:.3f}"
            )

    # ------------------------------------------------------------------
    # Zoom
    # ------------------------------------------------------------------

    def _zoom_to_fit(self):
        canvas = self._get_active_canvas()
        if canvas:
            canvas.zoom_to_fit()

    def _zoom_100(self):
        canvas = self._get_active_canvas()
        if canvas:
            canvas.zoom_to_100()

    def _reset_roi(self):
        if self._ref_canvas.get_mode() == CanvasMode.DRAW_ROI:
            self._ref_canvas.reset_roi()
            self.tool_panel.clear_roi_info()

    def _cancel_drawing(self):
        """Escape key: cancel current operation."""
        if self._ref_canvas.get_mode() == CanvasMode.DRAW_ROI:
            self._ref_canvas.set_mode(CanvasMode.BROWSE)

    def _get_active_canvas(self) -> Optional[ImageCanvas]:
        tab_idx = self._notebook.index(self._notebook.select())
        if tab_idx == 0:
            return self._ref_canvas
        else:
            return self._insp_canvas

    def _on_tab_changed(self, event):
        """Update mode based on active tab."""
        tab_idx = self._notebook.index(self._notebook.select())
        if tab_idx == 0:
            pass  # toolbar removed, mode handled by tool_panel
            if self._ref_canvas.roi_center is None or not self._ref_canvas.roi_confirmed:
                self._ref_canvas.set_mode(CanvasMode.DRAW_ROI)
        else:
            pass  # toolbar removed, mode handled by tool_panel
            self._insp_canvas.set_mode(CanvasMode.VIEW_RESULT)

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def _show_help(self):
        help_text = """工业视觉测量系统 — 使用说明

【项目工程】
  - 新建项目: 文件 → 新建项目... 创建项目目录
  - 打开项目: 文件 → 打开项目... (Ctrl+O) 加载已有项目
  - 保存项目: 文件 → 保存项目 (Ctrl+S) 保存到项目目录
  - 另存为:   文件 → 另存项目... (Ctrl+Shift+S)
  - 最近项目: 文件 → 最近项目 → 快速打开
项目目录包含 project.json (设置+状态) + workflow.npz (模板数据) + 图片副本

【教学模式】
1. 加载参考图 (Ctrl+Shift+O)
2. 在参考图上画旋转目标框:
   - 点击确定中心点
   - 拖拽定义框的宽高
   - 鼠标滚轮调整旋转角度
   - 双击确认 ROI
3. 在右侧模板预览上添加测量工具:
   - 选择工具类型（边缘点/边缘对/拟合直线/拟合圆）
   - 在模板图上点击拖拽放置
   - 在弹出的对话框中调整算法参数
4. 可在工具栏添加组合测量（距离/角度等）
5. 保存项目 (Ctrl+S)

【棋盘格标定（可选）】
  - 工具 → 棋盘格标定... 打开标定对话框
  - 加载标定板图片（棋盘格可只拍到一部分），输入格子边长 (mm)
  - 在棋盘格区域拉框（点击定中心 → 拖拽调大小 → 滚轮旋转 → 双击确认），只检测框内角点
  - 「检测框内角点」重跑检测；「重新拉框」清除旧框与角点重新画框
  - 误检多时：调高「角点质量」或「最小间距」阈值（自动滤除不属棋盘格的杂点），实时重检
  - 可交互编辑：左键空白=添加角点，左键拖拽=移动，右键=删除（实时重算比例）
  - 「应用标定」后，测量结果（距离/半径/线长）同时显示 mm 和像素值
  - 未标定时结果保持像素单位；「清除标定」可随时回到像素模式

【检测模式】
1. 加载检测图 (Ctrl+I)
2. 点击执行测量 (Ctrl+E)
3. 在底部结果面板查看每个目标的测量结果
4. 可导出 CSV

【快捷键】
Ctrl+O: 打开项目
Ctrl+S: 保存项目
Ctrl+Shift+S: 另存项目
Ctrl+Shift+O: 加载参考图
Ctrl+I: 加载检测图
Ctrl+E: 执行测量
Escape: 取消当前操作
"""
        messagebox.showinfo("使用说明", help_text)

    def _show_about(self):
        messagebox.showinfo(
            "关于",
            "工业视觉测量系统 v1.0\n\n"
            "基于 Halcon 1D/2D 测量算法的 Python 实现\n"
            "整合多目标模板匹配与可组合测量工作流\n\n"
            "© 2026 Measure Project",
        )


# ===========================================================================
# Entry point
# ===========================================================================


def main():
    """Launch the GUI application."""
    root = tk.Tk()
    app = MeasureApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
