"""
Left-side tool panel for measurement configuration.

Contains:
  - File operations (load/save)
  - Template settings (preprocessor, matching params)
  - Measurement tool list with reorder/delete
  - Composed measurement creation (distance, angle)
  - Execute button
"""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .dialogs import ComposedMeasureDialog

#: Default cap on the coarse stage's template side, in pixels. Mirrors the
#: engine default so a model saved without the field is shown as it will run.
DEFAULT_COARSE_TEMPLATE_SIDE = 128
#: Default decimation exponent shown for a model that has not chosen one.
DEFAULT_DECIMATE_EXPONENT = 1

#: Halcon's Metric default: the part must keep the contrast it was taught with.
DEFAULT_METRIC = "use_polarity"

#: The matchers the engine offers; correlation stays the default.
DEFAULT_ALGORITHM = "ncc"
ALGORITHM_VALUES = ("ncc", "shape")

#: Refine down to full resolution by default; a positive value trades
#: accuracy for time by stopping at that pyramid level.
DEFAULT_VERIFY_LEVEL = 0

#: Default half-range of the alignment rotation search, in degrees. The widget
#: shows a half-range: 30 means +/-30 deg.
DEFAULT_ANGLE_RANGE_HALF = 30
#: A rotation search never asks for more than half a turn.
MAX_ANGLE_RANGE_HALF = 180
from measure.template_search import METRIC_VALUES
from measure.preview import (
    PREPROCESSOR_TYPES,
    config_from_values,
    default_configs,
    describe_config,
)
from measure.object_specs import OBJECT_SPECS, accepts_result_type, get_spec

#: Human wording for a dependency slot's expected result type, used only when a
#: slot has no candidates at all.
_DEPENDENCY_HINTS = {
    "point": "点（边点 / 边对端点 / 模板匹配点 / 圆心）",
    "line": "线段（拟合直线 / 两点线段）",
    "circle": "圆",
    "distance": "距离",
    "angle": "角度",
}

#: Composed measurements offered in the panel, in display order.  Two-point
#: entries come first, then the line pair, then the mixed pairs; ``TwoPointsLine``
#: sits next to ``TwoLinesDistance`` on purpose (a measured segment is what gives
#: the distance its physical endpoints).
COMPOSED_ORDER = (
    "TwoPointsDistance",
    "TwoPointsLine",
    "TwoLinesAngle",
    "TwoLinesDistance",
    "PointLineDistance",
    "PointCircleDistance",
)

#: ``{"button": 面板文字, "dialog": 对话框标题}`` per composed type.
COMPOSED_TITLES = {
    "TwoPointsDistance": {"button": "两点距离", "dialog": "两点距离"},
    "TwoPointsLine": {"button": "两点线段", "dialog": "两点构造线段"},
    "TwoLinesAngle": {"button": "两线夹角", "dialog": "两线夹角"},
    "TwoLinesDistance": {"button": "线段距离", "dialog": "线段平均距离"},
    "PointLineDistance": {"button": "点线距离", "dialog": "点线距离"},
    "PointCircleDistance": {"button": "点圆距离", "dialog": "点圆距离"},
}


def composable_candidates(entries, deps) -> List[List[str]]:
    """Labels acceptable for each dependency slot of a composed measurement.

    The GUI used to offer every label for every slot, so a line could be picked
    where a point was expected and the mismatch only surfaced at run time, inside
    the engine's per-tool exception handler.  Filtering here makes the picker
    honest: only labels whose result type the slot accepts are offered.

    Args:
        entries: ``[(label, object_type), ...]`` as shown in the tool list.
        deps: ``[(param_name, expected_result_type), ...]`` in dependency order.

    Returns:
        One list of labels per dependency slot, in ``deps`` order.  A slot may be
        empty when no tool produces a compatible result.

    Notes:
        An ``EdgePair`` publishes its two detected edges as ``"<label>_A"`` /
        ``"<label>_B"``; the bare label is not a resolvable point, so it is
        replaced by those two virtual endpoints (point slots only).
    """
    available = []
    for label, object_type in entries:
        if object_type == "EdgePair":
            available.append((label + "_A", "point"))
            available.append((label + "_B", "point"))
            continue
        spec = OBJECT_SPECS.get(object_type)
        if spec is None:
            continue
        available.append((label, spec.result_type))
    return [
        [label for label, result_type in available
         if accepts_result_type(expected_type, result_type)]
        for _, expected_type in deps
    ]


class ToolPanel(ttk.Frame):
    """
    Left-side measurement configuration panel.

    Callbacks:
        on_load_reference: () -> None
        on_load_inspection: () -> None
        on_save_project: () -> None
        on_load_project: () -> None
        on_create_template: () -> None
        on_execute: () -> None
        on_preprocessor_changed: (name: str) -> None
        on_open_preprocessor_preview: () -> None
        on_preprocessor_apply: (config: dict) -> None
        on_score_threshold_changed: (value: float) -> None
        on_angle_range_changed: (value: int) -> None  # half-range, 0..180
        on_max_matches_changed: (value: int) -> None
        on_pyramid_changed: (decimate: int, max_template_size: int) -> None
        on_metric_changed: (metric: str) -> None
        on_verify_level_changed: (level: int) -> None
        on_algorithm_changed: (algorithm: str) -> None
        on_add_composed: (obj_type: str, label: str, params: dict) -> None
        on_tool_edit: (label: str) -> None
        on_tool_delete: (label: str) -> None
        on_export_csv: () -> None
    """

    # Combobox label <-> alignment mode key.  Single source of truth so the two
    # directions cannot drift apart.  Every engine mode must appear here: a mode
    # missing from this table used to be written into the combobox as its raw
    # English key, which then failed to map back (``get_alignment_mode()``
    # returned ``single_box`` while the display read ``fixed_roi``).
    #
    # ``none`` and ``fixed_roi`` are shown even though no widget change follows
    # yet: they can already arrive from a loaded model or the API, and showing a
    # wrong/blank mode is worse than showing a correct one that cannot be picked
    # interactively.
    _ALIGNMENT_LABELS = {
        "旋转框": "single_box",
        "多点仿射": "multi_point",
        "OBB 模型": "obb",
        "固定区域": "fixed_roi",
        "仅定位": "none",
    }
    # Modes the user may select from the combobox.  fixed_roi/none remain
    # display-only: they can arrive from a loaded asset, but no teaching flow
    # exists for them yet.
    _SELECTABLE_ALIGNMENT_LABELS = ("旋转框", "多点仿射", "OBB 模型")
    _KEY_TO_LABEL = {key: lab for lab, key in _ALIGNMENT_LABELS.items()}
    #: Public alias so other GUI modules can render a mode's display name without
    #: duplicating the table (an internal key shown to a user is a bug).
    ALIGNMENT_MODE_LABELS = _KEY_TO_LABEL

    def __init__(self, parent: tk.Widget, **kwargs):
        super().__init__(parent, **kwargs)

        # Callbacks
        self.on_load_reference: Optional[Callable] = None
        self.on_load_inspection: Optional[Callable] = None
        self.on_save_project: Optional[Callable] = None
        self.on_load_project: Optional[Callable] = None
        self.on_create_template: Optional[Callable] = None
        self.on_execute: Optional[Callable] = None
        self.on_preprocessor_changed: Optional[Callable] = None
        self.on_open_preprocessor_preview: Optional[Callable] = None
        self.on_preprocessor_apply: Optional[Callable] = None
        self.on_score_threshold_changed: Optional[Callable] = None
        self.on_angle_range_changed: Optional[Callable] = None
        self.on_max_matches_changed: Optional[Callable] = None
        self.on_overlap_changed: Optional[Callable] = None
        self.on_pyramid_changed: Optional[Callable] = None
        self.on_metric_changed: Optional[Callable] = None
        self.on_verify_level_changed: Optional[Callable] = None
        self.on_algorithm_changed: Optional[Callable] = None
        self.on_add_composed: Optional[Callable] = None
        self.on_tool_edit: Optional[Callable] = None
        self.on_tool_delete: Optional[Callable] = None
        self.on_alignment_mode_changed: Optional[Callable] = None
        self.on_browse_obb_model: Optional[Callable] = None
        self.on_obb_settings_changed: Optional[Callable] = None
        self.on_export_csv: Optional[Callable] = None
        self.on_debug_save_changed: Optional[Callable[[bool], None]] = None
        self.on_tool_visibility_changed: Optional[Callable] = None  # (label, visible) -> None
        # Control regions (multi-point alignment).  The app owns the list; the
        # panel only renders it and asks for edits, so the two cannot disagree
        # about which region an index refers to.
        self.on_control_box_edit: Optional[Callable] = None    # (index) -> None
        self.on_control_box_delete: Optional[Callable] = None  # (index) -> None
        self.on_control_box_clear: Optional[Callable] = None
        self.on_control_box_mask: Optional[Callable] = None     # (index) -> None

        # State
        self._template_created: bool = False
        self._tool_visibility: Dict[str, bool] = {}  # label -> bool
        self._debug_save_enabled: bool = False
        self._control_boxes: List[Dict[str, Any]] = []

        self._build_ui()

    def _build_ui(self):
        # Scrollable container
        canvas = tk.Canvas(self, width=280, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=canvas.yview)
        self._scroll_frame = ttk.Frame(canvas)

        self._scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self._scroll_frame, anchor=tk.NW)
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind("<MouseWheel>", _on_mousewheel)
        canvas.bind("<Button-4>", lambda e: canvas.yview_scroll(-1, "units"))
        canvas.bind("<Button-5>", lambda e: canvas.yview_scroll(1, "units"))

        f = self._scroll_frame
        pad = {"padx": 4, "pady": 2}

        # --- File operations ---
        file_frame = ttk.LabelFrame(f, text="文件操作", padding=5)
        file_frame.pack(fill=tk.X, padx=4, pady=2)

        ttk.Button(file_frame, text="加载参考图",
                   command=lambda: self._fire(self.on_load_reference),
                   width=14).pack(fill=tk.X, **pad)
        ttk.Button(file_frame, text="加载检测图",
                   command=lambda: self._fire(self.on_load_inspection),
                   width=14).pack(fill=tk.X, **pad)
        ttk.Separator(file_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, **pad)
        ttk.Button(file_frame, text="保存项目",
                   command=lambda: self._fire(self.on_save_project),
                   width=14).pack(fill=tk.X, **pad)
        ttk.Button(file_frame, text="加载项目",
                   command=lambda: self._fire(self.on_load_project),
                   width=14).pack(fill=tk.X, **pad)
        ttk.Button(file_frame, text="导出 CSV",
                   command=lambda: self._fire(self.on_export_csv),
                   width=14).pack(fill=tk.X, **pad)

        # --- Template settings ---
        tmpl_frame = ttk.LabelFrame(f, text="模板设置", padding=5)
        tmpl_frame.pack(fill=tk.X, padx=4, pady=2)

        # Alignment mode
        ttk.Label(tmpl_frame, text="对齐方式").pack(anchor=tk.W, **pad)
        self._alignment_var = tk.StringVar(value="旋转框")
        # Declared before the widget exists so the mode helpers are safe to call
        # at any time (including from a load path that runs before mainloop).
        self._alignment_combo: Optional[ttk.Combobox] = None
        self._using_external_alignment_mode = False
        #: Detections on the reference image, best first; the anchor is one of
        #: these boxes rather than a class, which is unambiguous when the image
        #: holds many instances of the same class.
        self._obb_detections: List[Any] = []
        #: True once a detector is attached; gates execution in obb mode.
        self._detector_ready = False
        self._alignment_combo = ttk.Combobox(
            tmpl_frame, textvariable=self._alignment_var,
            values=self._selectable_alignment_labels(),
            state="readonly", width=18,
        )
        self._alignment_combo.pack(fill=tk.X, **pad)
        self._alignment_combo.bind(
            "<<ComboboxSelected>>", lambda e: self._on_alignment_selected())

        # Template-only widgets live in their own frame so switching to a
        # detector-backed mode can hide them as a group.  Tracking a dozen
        # widgets by hand would rot the moment one is added.
        self._template_form = ttk.Frame(tmpl_frame)
        self._template_form.pack(fill=tk.X)
        # Preprocessor
        ttk.Label(self._template_form, text="预处理").pack(anchor=tk.W, **pad)
        self._preproc_var = tk.StringVar(value="raw")
        preproc_row = ttk.Frame(self._template_form)
        preproc_row.pack(fill=tk.X, **pad)
        preproc_combo = ttk.Combobox(
            preproc_row, textvariable=self._preproc_var,
            values=list(PREPROCESSOR_TYPES),
            state="readonly", width=12,
        )
        preproc_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        preproc_combo.bind("<<ComboboxSelected>>", lambda e: self._on_preproc_type_changed())
        ttk.Button(preproc_row, text="预览…", width=7,
                   command=lambda: self._fire(self.on_open_preprocessor_preview)
                   ).pack(side=tk.LEFT, padx=(4, 0))

        # Preprocessor parameters.  These widgets are a *draft*: nothing takes
        # effect until the operator presses "apply", because the values end up
        # inside the model (they change the template pixels) and a silent edit
        # here would invalidate an already-taught template without warning.
        self._preproc_params_frame = ttk.Frame(self._template_form)
        self._preproc_params_frame.pack(fill=tk.X, **pad)
        self._preproc_vars: Dict[str, Any] = {}
        self._preproc_labels: Dict[str, ttk.Label] = {}
        self._preproc_drafts: Dict[str, Dict[str, Any]] = {
            cfg["type"]: dict(cfg) for cfg in default_configs()
        }
        self._preproc_committed: Dict[str, Any] = dict(default_configs()[0])
        self._preproc_status = tk.StringVar(value="")

        apply_row = ttk.Frame(self._template_form)
        apply_row.pack(fill=tk.X, **pad)
        self._preproc_apply_btn = ttk.Button(
            apply_row, text="应用预处理参数", command=self._on_apply_preprocessor,
        )
        self._preproc_apply_btn.pack(fill=tk.X)
        ttk.Label(apply_row, textvariable=self._preproc_status,
                  wraplength=285, foreground="#8a4b00").pack(anchor=tk.W)

        self._build_preproc_params()

        # Match score threshold. The label spells out the estimator: the V2 API
        # scores masked NCC, which reads higher than this engine's mean-filled
        # borders for the same pose, so a threshold must not be copied across
        # without re-measuring (gui_conversion flags the same thing).
        ttk.Label(self._template_form, text="匹配分数阈值（掩膜 NCC）").pack(anchor=tk.W, **pad)
        self._score_var = tk.DoubleVar(value=0.5)
        score_scale = ttk.Scale(
            self._template_form, from_=0.1, to=1.0, variable=self._score_var,
            orient=tk.HORIZONTAL,
            command=lambda v: self._fire(self.on_score_threshold_changed,
                                        float(v)),
        )
        score_scale.pack(fill=tk.X, **pad)
        score_label = ttk.Label(self._template_form, textvariable=self._score_var)
        score_label.pack(anchor=tk.E, **pad)

        # Angle range: an integer text box, not a fixed list.  A dropdown forced
        # the operator to accept one of six values, and it stored the range as
        # the string "+/-30 deg", which four call sites then had to re-parse.
        ttk.Label(self._template_form,
                  text="角度搜索范围 (±°, 0-180 整数)").pack(anchor=tk.W, **pad)
        self._angle_var = tk.StringVar(value=str(DEFAULT_ANGLE_RANGE_HALF))
        self._angle_committed = DEFAULT_ANGLE_RANGE_HALF
        angle_row = ttk.Frame(self._template_form)
        angle_row.pack(fill=tk.X, **pad)
        self._angle_entry = ttk.Entry(
            angle_row, textvariable=self._angle_var, width=8,
            validate="key",
            validatecommand=(self.register(self._validate_angle_text), "%P"),
        )
        self._angle_entry.pack(side=tk.LEFT)
        self._angle_entry.bind("<Return>", lambda e: self._commit_angle_range())
        self._angle_entry.bind("<FocusOut>", lambda e: self._commit_angle_range())
        ttk.Label(self._template_form, text="0 = 不搜索旋转（定位最快）",
                  foreground="gray").pack(anchor=tk.W, **pad)

        # Angle step
        ttk.Label(self._template_form, text="角度搜索步长").pack(anchor=tk.W, **pad)
        self._angle_step_var = tk.DoubleVar(value=1.0)
        angle_step_combo = ttk.Combobox(
            self._template_form, textvariable=self._angle_step_var,
            values=[0.5, 1.0, 2.0, 5.0],
            state="readonly", width=18,
        )
        angle_step_combo.pack(fill=tk.X, **pad)


        # Max matches
        ttk.Label(self._template_form, text="最大匹配数 (0=无限)").pack(anchor=tk.W, **pad)
        self._max_matches_var = tk.IntVar(value=0)
        max_spin = ttk.Spinbox(
            self._template_form, textvariable=self._max_matches_var,
            from_=0, to=100, increment=1, width=5,
        )
        max_spin.pack(anchor=tk.W, **pad)
        max_spin.bind("<FocusOut>",
                     lambda e: self._fire(self.on_max_matches_changed,
                                         self._max_matches_var.get()))

        # Overlap (NMS)
        ttk.Label(self._template_form, text="最大重叠比例 (NMS)").pack(anchor=tk.W, **pad)
        self._overlap_var = tk.DoubleVar(value=0.3)
        overlap_scale = ttk.Scale(
            self._template_form, from_=0.0, to=1.0, variable=self._overlap_var,
            orient=tk.HORIZONTAL,
            command=lambda v: self._fire(self.on_overlap_changed,
                                        float(v)),
        )
        overlap_scale.pack(fill=tk.X, **pad)
        self._overlap_label = ttk.Label(self._template_form, text="30%")
        self._overlap_label.pack(anchor=tk.E, **pad)
        # Update label as slider moves
        def _update_overlap_label(*args):
            pct = int(self._overlap_var.get() * 100)
            self._overlap_label.config(text=f"{pct}%")
        self._overlap_var.trace_add("write", _update_overlap_label)

        # Pyramid coarse search.  The ratio is the more aggressive of two terms:
        # ``2**-decimate_exponent`` and ``coarse_template_side / longest``.
        # Models have no fixed template size, so the cap is what keeps the
        # coarse level's cost comparable across a 200 px and a 2000 px support;
        # the level alone would let the coarse template grow with the support.
        # Both paths (this panel and the shared engine) compute it identically.
        ttk.Label(self._template_form, text="金字塔粗筛").pack(anchor=tk.W, **pad)
        # A number, not a checkbox: models in service are taught with
        # decimate 2 and 3, and a checkbox could only ever show them as "on",
        # running 4x/8x while the operator saw a tick.
        pyramid_level_row = ttk.Frame(self._template_form)
        pyramid_level_row.pack(fill=tk.X, **pad)
        ttk.Label(pyramid_level_row, text="降采样指数").pack(side=tk.LEFT)
        self._pyramid_decimate_var = tk.StringVar(value="1")
        pyramid_level_entry = ttk.Entry(
            pyramid_level_row, textvariable=self._pyramid_decimate_var, width=4)
        pyramid_level_entry.pack(side=tk.LEFT, padx=4)
        ttk.Label(pyramid_level_row, text="(0=关闭, n=缩小 2ⁿ 倍)").pack(side=tk.LEFT)
        pyramid_level_entry.bind("<Return>", lambda _event: self._fire_pyramid())
        pyramid_level_entry.bind("<FocusOut>", lambda _event: self._fire_pyramid())

        pyramid_size_row = ttk.Frame(self._template_form)
        pyramid_size_row.pack(fill=tk.X, **pad)
        ttk.Label(pyramid_size_row, text="模板边长上限").pack(side=tk.LEFT)
        self._pyramid_size_var = tk.StringVar(value=str(DEFAULT_COARSE_TEMPLATE_SIDE))
        pyramid_size_entry = ttk.Entry(
            pyramid_size_row, textvariable=self._pyramid_size_var, width=6)
        pyramid_size_entry.pack(side=tk.LEFT, padx=4)
        ttk.Label(pyramid_size_row, text="px").pack(side=tk.LEFT)
        pyramid_size_entry.bind("<Return>", lambda _event: self._fire_pyramid())
        pyramid_size_entry.bind("<FocusOut>", lambda _event: self._fire_pyramid())

        self._pyramid_factor_label = ttk.Label(
            self._template_form, foreground="gray")
        self._pyramid_factor_label.pack(anchor=tk.W, **pad)
        # Seed the label from the defaults so it cannot claim "未降采样" while
        # the exponent above it asks for a decimated search.
        self.update_pyramid_factor()

        # Which matcher runs. Correlation scores preprocessed intensity; shape
        # scores edge directions, which is far cheaper when the template nearly
        # fills the frame but does not support multi-scale or sub-pixel border
        # cases the same way.
        algorithm_row = ttk.Frame(self._template_form)
        algorithm_row.pack(fill=tk.X, **pad)
        ttk.Label(algorithm_row, text="匹配算法 Algorithm").pack(side=tk.LEFT)
        self._algorithm_var = tk.StringVar(value=DEFAULT_ALGORITHM)
        algorithm_combo = ttk.Combobox(
            algorithm_row, textvariable=self._algorithm_var, state="readonly",
            width=8, values=list(ALGORITHM_VALUES))
        algorithm_combo.pack(side=tk.LEFT, padx=4)
        algorithm_combo.bind("<<ComboboxSelected>>",
                             lambda _event: self._fire(self.on_algorithm_changed,
                                                       self.algorithm()))
        ttk.Label(algorithm_row, text="(ncc=灰度相关, shape=边缘方向)",
                  foreground="gray").pack(side=tk.LEFT)

        # Halcon's Metric. The tolerant mode accepts a part whose contrast is
        # globally inverted, at the cost of also accepting the photographic
        # negative of the taught pattern.
        metric_row = ttk.Frame(self._template_form)
        metric_row.pack(fill=tk.X, **pad)
        ttk.Label(metric_row, text="极性 Metric").pack(side=tk.LEFT)
        self._metric_var = tk.StringVar(value=DEFAULT_METRIC)
        metric_combo = ttk.Combobox(
            metric_row, textvariable=self._metric_var, state="readonly", width=20,
            values=["use_polarity", "ignore_global_polarity"])
        metric_combo.pack(side=tk.LEFT, padx=4)
        metric_combo.bind("<<ComboboxSelected>>",
                          lambda _event: self._fire(self.on_metric_changed,
                                                    self.metric()))
        ttk.Label(metric_row, text="(反相工件选 ignore)",
                  foreground="gray").pack(side=tk.LEFT)

        # Halcon's NumLevels second value: stop refining above full resolution.
        # Every level skipped roughly halves the refinement cost and doubles its
        # error, so 0 (full resolution) stays the default.
        verify_row = ttk.Frame(self._template_form)
        verify_row.pack(fill=tk.X, **pad)
        ttk.Label(verify_row, text="验证层 NumLevels 下限").pack(side=tk.LEFT)
        self._verify_level_var = tk.StringVar(value=str(DEFAULT_VERIFY_LEVEL))
        verify_entry = ttk.Entry(
            verify_row, textvariable=self._verify_level_var, width=4)
        verify_entry.pack(side=tk.LEFT, padx=4)
        ttk.Label(verify_row, text="(0=追到原分辨率, n=只到第 n 层)",
                  foreground="gray").pack(side=tk.LEFT)
        verify_entry.bind("<Return>",
                          lambda _event: self._fire(self.on_verify_level_changed,
                                                    self.verify_level()))
        verify_entry.bind("<FocusOut>",
                          lambda _event: self._fire(self.on_verify_level_changed,
                                                    self.verify_level()))

        # ROI display (read-only)
        self._roi_label = ttk.Label(tmpl_frame, text="ROI: (未设置)", foreground="gray")
        self._roi_label.pack(anchor=tk.W, **pad)

        # --- Control regions (multi-point alignment only) ---
        #
        # One row per rectangular control template.  The list is the model's
        # source of truth in the UI: drawing on the canvas appends here, and the
        # dialog edits the same fields the engine matches with, so nothing can be
        # shown that is not also persisted.
        self._control_form = ttk.Frame(tmpl_frame)
        ttk.Label(self._control_form, text="控制框 (每个 = 一个矩形模板)").pack(
            anchor=tk.W, **pad)
        control_columns = ("idx", "center", "size", "angle", "score", "preproc")
        self._control_tree = ttk.Treeview(
            self._control_form, columns=control_columns, show="headings", height=5)
        for column, title, width in (
            ("idx", "#", 24),
            ("center", "中心(r,c)", 78),
            ("size", "尺寸(h×w)", 62),
            ("angle", "角度", 40),
            ("score", "阈值", 40),
            ("preproc", "预处理", 52),
        ):
            self._control_tree.heading(column, text=title)
            self._control_tree.column(column, width=width, anchor=tk.CENTER)
        self._control_tree.pack(fill=tk.X, **pad)
        self._control_tree.bind("<Double-1>", self._on_control_tree_double_click)

        control_btn_row = ttk.Frame(self._control_form)
        control_btn_row.pack(fill=tk.X, **pad)
        ttk.Button(control_btn_row, text="编辑",
                   command=self._on_control_edit).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_btn_row, text="删除",
                   command=self._on_control_delete).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_btn_row, text="遮罩",
                   command=self._on_control_mask).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_btn_row, text="清空",
                   command=lambda: self._fire(self.on_control_box_clear)).pack(
            side=tk.LEFT, padx=2)

        ttk.Label(
            self._control_form,
            text="在画布上拖框新增；拖框可移动；右键删除；双击空白处完成。至少 3 个。",
            foreground="gray", wraplength=210, justify=tk.LEFT,
        ).pack(anchor=tk.W, **pad)

        # Create template button
        self._create_btn = ttk.Button(
            tmpl_frame, text="▶ 创建/更新模板",
            command=lambda: self._fire(self.on_create_template),
        )
        self._create_btn.pack(fill=tk.X, pady=5)

        # --- Detector-backed (OBB) settings ---
        #
        # Shown instead of the template widgets above when the alignment mode is
        # "obb".  A detector needs no ROI and none of the six search parameters —
        # those would silently do nothing, so they are hidden rather than disabled.
        self._obb_form = ttk.Frame(tmpl_frame)

        ttk.Label(self._obb_form, text="模型文件").pack(anchor=tk.W, **pad)
        model_row = ttk.Frame(self._obb_form)
        model_row.pack(fill=tk.X, **pad)
        self._obb_model_var = tk.StringVar(value="")
        ttk.Entry(model_row, textvariable=self._obb_model_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(model_row, text="浏览", width=6,
                   command=lambda: self._fire(self.on_browse_obb_model)).pack(
            side=tk.LEFT, padx=(4, 0))

        ttk.Label(self._obb_form, text="锚点框 (按置信度排序)").pack(
            anchor=tk.W, **pad)
        self._obb_anchor_var = tk.StringVar(value="")
        self._obb_anchor_combo = ttk.Combobox(
            self._obb_form, textvariable=self._obb_anchor_var,
            values=[], state="readonly", width=18,
        )
        self._obb_anchor_combo.pack(fill=tk.X, **pad)
        self._obb_anchor_combo.bind(
            "<<ComboboxSelected>>",
            lambda e: self._fire(self.on_obb_settings_changed))

        ttk.Label(self._obb_form, text="置信度阈值").pack(anchor=tk.W, **pad)
        self._obb_conf_var = tk.DoubleVar(value=0.5)
        ttk.Scale(self._obb_form, from_=0.0, to=1.0, variable=self._obb_conf_var,
                  orient=tk.HORIZONTAL).pack(fill=tk.X, **pad)
        self._obb_conf_label = ttk.Label(self._obb_form, text="0.50")
        self._obb_conf_label.pack(anchor=tk.W)

        ttk.Label(self._obb_form, text="推理尺寸").pack(anchor=tk.W, **pad)
        self._obb_imgsz_var = tk.StringVar(value="1024")
        ttk.Combobox(self._obb_form, textvariable=self._obb_imgsz_var,
                     values=["640", "1024", "1280", "1536"],
                     state="readonly", width=18).pack(fill=tk.X, **pad)

        # Model identity, so a swapped or retrained weight is visible rather than
        # silently producing different boxes.
        self._obb_digest_label = ttk.Label(
            self._obb_form, text="权重指纹: (未载入)", foreground="gray")
        self._obb_digest_label.pack(anchor=tk.W, **pad)

        self._obb_status_label = ttk.Label(
            self._obb_form, text="", foreground="gray", wraplength=200,
            justify=tk.LEFT)
        self._obb_status_label.pack(anchor=tk.W, **pad)

        # --- Measurement tool list ---
        tool_frame = ttk.LabelFrame(f, text="测量工具", padding=5)
        tool_frame.pack(fill=tk.X, padx=4, pady=2)

        # Treeview for tool list
        columns = ("visible", "label", "type")
        self._tool_tree = ttk.Treeview(tool_frame, columns=columns,
                                       show="headings", height=8)
        self._tool_tree.heading("visible", text="")
        self._tool_tree.heading("label", text="标签")
        self._tool_tree.heading("type", text="类型")
        self._tool_tree.column("visible", width=28, anchor=tk.CENTER)
        self._tool_tree.column("label", width=95)
        self._tool_tree.column("type", width=75)
        self._tool_tree.pack(fill=tk.X, **pad)

        # Click → toggle visibility, Double-click → edit
        self._tool_tree.bind("<ButtonRelease-1>", self._on_tree_click)
        self._tool_tree.bind("<Double-1>", self._on_tool_double_click)

        # Edit/Delete buttons
        btn_row = ttk.Frame(tool_frame)
        btn_row.pack(fill=tk.X, **pad)
        ttk.Button(btn_row, text="编辑", command=self._on_edit_tool).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="删除", command=self._on_delete_tool).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="上移", command=self._on_move_up).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="下移", command=self._on_move_down).pack(side=tk.LEFT, padx=2)

        # --- Composed measurement ---
        comp_frame = ttk.LabelFrame(f, text="组合测量", padding=5)
        comp_frame.pack(fill=tk.X, padx=4, pady=2)

        for object_type in COMPOSED_ORDER:
            ttk.Button(
                comp_frame,
                text="＋" + COMPOSED_TITLES[object_type]["button"],
                command=lambda t=object_type: self._add_composed(
                    t, COMPOSED_TITLES[t]["dialog"]),
                width=14).pack(fill=tk.X, **pad)

        # --- Execute ---
        exec_frame = ttk.Frame(f, padding=5)
        exec_frame.pack(fill=tk.X, padx=4, pady=5)

        # Debug save checkbox
        btn_frame = ttk.Frame(exec_frame)
        btn_frame.pack(fill=tk.X)
        self._debug_save_var = tk.BooleanVar(value=False)
        self._debug_cb = ttk.Checkbutton(
            btn_frame, text="保存调试图片",
            variable=self._debug_save_var,
            command=self._on_debug_save_toggle,
        )
        self._debug_cb.pack(side=tk.LEFT, padx=(0, 4))
        self._exec_btn = ttk.Button(
            btn_frame, text="▶ 执行测量",
            command=lambda: self._fire(self.on_execute),
        )
        self._exec_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)

        self._progress = ttk.Progressbar(exec_frame, mode="indeterminate")
        self._progress.pack(fill=tk.X, pady=2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_roi_info(self, center, size, angle_deg):
        """Update the ROI info label."""
        self._roi_label.config(
            text=f"ROI: ({center[0]:.0f},{center[1]:.0f}) {size[0]:.0f}×{size[1]:.0f} {angle_deg:.1f}°"
        )

    def clear_roi_info(self):
        """Clear ROI info."""
        self._roi_label.config(text="ROI: (未设置)", foreground="gray")

    # -- control regions ------------------------------------------------------

    def set_control_boxes(self, boxes: List[Dict[str, Any]]) -> None:
        """Render the control-region list.

        Values are formatted for reading; editing goes through the dialog, which
        receives the underlying mapping so a value the widget cannot display
        exactly (a 0.5 px centre) is not rounded away by a round trip through the
        tree.
        """
        self._control_boxes = [dict(box) for box in boxes]
        for item in self._control_tree.get_children():
            self._control_tree.delete(item)
        for index, box in enumerate(self._control_boxes):
            preproc = box.get("preprocessor_data") or {"type": "raw"}
            preproc_type = preproc.get("type", "raw") if isinstance(preproc, dict) else "raw"
            self._control_tree.insert("", tk.END, iid=str(index), values=(
                index,
                f"{box.get('center_row', 0):.0f},{box.get('center_col', 0):.0f}",
                f"{box.get('height', 0):.0f}×{box.get('width', 0):.0f}",
                f"{box.get('angle_deg', 0.0):.0f}°",
                f"{box.get('match_score_threshold', 0.5):.2f}",
                preproc_type,
            ))

    def get_control_boxes(self) -> List[Dict[str, Any]]:
        """Current control-region mappings, in list order."""
        return [dict(box) for box in self._control_boxes]

    def selected_control_index(self) -> Optional[int]:
        """Index of the selected control region, or None."""
        selection = self._control_tree.selection()
        if not selection:
            return None
        try:
            return int(selection[0])
        except ValueError:
            return None

    def select_control_box(self, index: int) -> None:
        """Highlight one row (used when the canvas reports a selection)."""
        item = str(int(index))
        if self._control_tree.exists(item):
            self._control_tree.selection_set(item)
            self._control_tree.focus(item)

    def _on_control_tree_double_click(self, _event) -> None:
        """Double-clicking a row edits that region."""
        index = self.selected_control_index()
        if index is not None:
            self._fire(self.on_control_box_edit, index)

    def _on_control_edit(self) -> None:
        index = self.selected_control_index()
        if index is None:
            return
        self._fire(self.on_control_box_edit, index)

    def _on_control_mask(self) -> None:
        index = self.selected_control_index()
        if index is None:
            return
        self._fire(self.on_control_box_mask, index)

    def _on_control_delete(self) -> None:
        index = self.selected_control_index()
        if index is None:
            return
        self._fire(self.on_control_box_delete, index)

    def set_template_created(self, created: bool):
        """Enable/disable measurement tool controls based on template state."""
        self._template_created = created
        if created:
            self._roi_label.config(foreground="lime")
        # Execution needs BOTH a taught model and, in detector modes, an attached
        # detector.  A detector is not persisted with the asset, so a reloaded OBB
        # project is taught yet unrunnable; enabling here would override that and
        # report zero targets instead of "no model attached".
        self._refresh_exec_state()

    def _refresh_exec_state(self) -> None:
        """Single decision point for whether Execute is available."""
        ready = self._template_created and (
            self._detector_ready or self.get_alignment_mode() != "obb")
        self._exec_btn.config(state=tk.NORMAL if ready else tk.DISABLED)

    def add_tool_to_list(self, label: str, obj_type: str):
        """Add a measurement tool to the list display (visible by default)."""
        is_visible = self._tool_visibility.get(label, True)
        vis_char = "☑" if is_visible else "☐"
        self._tool_tree.insert("", tk.END, iid=label,
                               values=(vis_char, label, obj_type))

    def remove_tool_from_list(self, label: str):
        """Remove a tool from the list display."""
        self._tool_visibility.pop(label, None)
        if self._tool_tree.exists(label):
            self._tool_tree.delete(label)

    def clear_tool_list(self):
        """Clear all tools from the list."""
        self._tool_visibility.clear()
        for item in self._tool_tree.get_children():
            self._tool_tree.delete(item)

    def get_tool_list_labels(self) -> List[str]:
        """Get all tool labels currently visible."""
        return list(self._tool_tree.get_children())

    def get_tool_list_order(self) -> List[str]:
        """Get ordered list of tool labels (for project manifest)."""
        return self.get_tool_list_labels()

    def restore_tool_list(self, tools: List[dict], order: List[str]):
        """Restore the tool list treeview from saved state.

        Args:
            tools: List of {object_type, label, params} from workflow.measurement_defs.
            order: Ordered list of labels from project manifest.
        """
        self.clear_tool_list()
        # Build lookup by label
        tool_map = {}
        for t in tools:
            label = t.get("label", "")
            obj_type = t.get("object_type", "?")
            if label:
                tool_map[label] = obj_type

        # Insert in saved order
        for label in order:
            obj_type = tool_map.pop(label, "?")
            if not self._tool_tree.exists(label):
                self._tool_visibility.setdefault(label, True)
                self._insert_tool_row(label, obj_type)

        # Insert any remaining tools not in order
        for label, obj_type in tool_map.items():
            if not self._tool_tree.exists(label):
                self._tool_visibility.setdefault(label, True)
                self._insert_tool_row(label, obj_type)

    def _insert_tool_row(self, label: str, obj_type: str):
        """Insert a single tool row into the treeview."""
        vis_char = "☑" if self._tool_visibility.get(label, True) else "☐"
        self._tool_tree.insert("", tk.END, iid=label,
                               values=(vis_char, label, obj_type))

    def _on_tree_click(self, event):
        """Toggle tool visibility when the ☑/☐ column is clicked."""
        region = self._tool_tree.identify_region(event.x, event.y)
        if region != "cell":
            return
        column = self._tool_tree.identify_column(event.x)  # "#1" = visible column
        if column != "#1":
            return
        iid = self._tool_tree.identify_row(event.y)
        if not iid:
            return
        # Toggle
        current = self._tool_visibility.get(iid, True)
        self._tool_visibility[iid] = not current
        vis_char = "☐" if current else "☑"
        self._tool_tree.set(iid, "visible", vis_char)
        if self.on_tool_visibility_changed:
            self.on_tool_visibility_changed(iid, not current)

    # ------------------------------------------------------------------
    # Preprocessing parameters (draft -> explicit apply)
    # ------------------------------------------------------------------

    def _on_preproc_type_changed(self) -> None:
        """Show the new type's parameters; the committed config is now stale."""
        self._build_preproc_params()
        self._mark_preproc_dirty(
            "预处理类型已切换，点击「应用预处理参数」保存"
        )
        self._fire(self.on_preprocessor_changed, self._preproc_var.get())

    def _build_preproc_params(self) -> None:
        """Rebuild the parameter widgets for the selected type."""
        for child in self._preproc_params_frame.winfo_children():
            child.destroy()
        self._preproc_vars.clear()
        self._preproc_labels.clear()

        kind = self._preproc_var.get()
        config = self._preproc_drafts.get(kind, {"type": kind})

        if kind == "raw":
            ttk.Label(self._preproc_params_frame, text="无参数").pack(anchor=tk.W)
        elif kind == "canny":
            self._add_preproc_float("t1", "低阈值", 0.0, 255.0,
                                    float(config.get("t1", 50.0)))
            self._add_preproc_float("t2", "高阈值", 0.0, 255.0,
                                    float(config.get("t2", 150.0)))
        elif kind == "sobel":
            self._add_preproc_choice("ksize", "核大小", ["1", "3", "5", "7"],
                                     str(config.get("ksize", 3)))
        elif kind == "clahe":
            self._add_preproc_float("clip_limit", "clip_limit", 0.5, 40.0,
                                    float(config.get("clip_limit", 2.0)))
            tile = list(config.get("tile_grid_size", [8, 8]))
            self._add_preproc_int("tile_x", "tile 宽", 2, 16, int(tile[0]))
            self._add_preproc_int("tile_y", "tile 高", 2, 16, int(tile[1]))
        elif kind == "threshold":
            self._add_preproc_float("threshold", "阈值", 0.0, 255.0,
                                    float(config.get("threshold", 128.0)))
            self._add_preproc_choice("mode", "模式", ["binary", "binary_inv"],
                                     str(config.get("mode", "binary")))

        for key, var in self._preproc_vars.items():
            # trace callbacks receive (name, index, mode); drop them.
            var.trace_add("write", lambda *_args: self._mark_preproc_dirty())
            label = self._preproc_labels.get(key)
            if label is not None:
                var.trace_add(
                    "write",
                    lambda *_a, v=var, lb=label: lb.config(
                        text=f"{float(v.get()):.2f}"),
                )

    def _preproc_row(self, label: str) -> tk.Frame:
        row = ttk.Frame(self._preproc_params_frame)
        row.pack(fill=tk.X, pady=1)
        ttk.Label(row, text=label, width=10).pack(side=tk.LEFT)
        return row

    def _add_preproc_float(self, key: str, label: str, lo: float, hi: float,
                           value: float) -> None:
        row = self._preproc_row(label)
        value_label = ttk.Label(row, width=6)
        value_label.pack(side=tk.RIGHT)
        var = tk.DoubleVar(value=value)
        self._preproc_vars[key] = var
        self._preproc_labels[key] = value_label

        def _on_move(raw: str) -> None:
            value_label.config(text=f"{float(raw):.2f}")

        ttk.Scale(row, from_=lo, to=hi, variable=var, orient=tk.HORIZONTAL,
                  command=_on_move).pack(side=tk.LEFT, fill=tk.X, expand=True)
        value_label.config(text=f"{value:.2f}")

    def _add_preproc_int(self, key: str, label: str, lo: int, hi: int,
                         value: int) -> None:
        row = self._preproc_row(label)
        var = tk.IntVar(value=value)
        self._preproc_vars[key] = var
        ttk.Spinbox(row, from_=lo, to=hi, width=5,
                    textvariable=var).pack(side=tk.LEFT)

    def _add_preproc_choice(self, key: str, label: str, values: List[str],
                            value: str) -> None:
        row = self._preproc_row(label)
        var = tk.StringVar(value=value)
        self._preproc_vars[key] = var
        ttk.Combobox(row, textvariable=var, values=values, state="readonly",
                     width=10).pack(side=tk.LEFT)

    def _mark_preproc_dirty(self, message: str = "") -> None:
        self._preproc_status.set(
            message or "参数已修改，点击「应用预处理参数」保存"
        )

    def _current_preproc_config(self) -> Dict[str, Any]:
        """Assemble the draft config from the current widgets."""
        values = {key: var.get() for key, var in self._preproc_vars.items()}
        return config_from_values(self._preproc_var.get(), values)

    def _on_apply_preprocessor(self) -> None:
        """Commit the draft parameters as the config the next teach will use."""
        config = self._current_preproc_config()
        self._preproc_drafts[config["type"]] = dict(config)
        self._preproc_committed = dict(config)
        self._preproc_status.set(f"已应用：{describe_config(config)}")
        self._fire(self.on_preprocessor_apply, dict(config))

    def apply_preprocessor_config(self, config: Dict[str, Any]) -> None:
        """Restore a committed config (project load) into widgets and state."""
        kind = config.get("type", "raw")
        if kind not in PREPROCESSOR_TYPES:
            kind = "raw"
            config = {"type": "raw"}
        self._preproc_drafts[kind] = dict(config)
        self._preproc_committed = dict(config)
        self._preproc_var.set(kind)
        self._build_preproc_params()
        self._preproc_status.set("")

    def get_preprocessor_config(self) -> Dict[str, Any]:
        """The committed preprocessor config (what the next teach will use)."""
        return dict(self._preproc_committed)

    def matching_kwargs(self) -> dict:
        """Return every matching setting the teach call needs, as keyword args.

        Teaching used to pick the widgets apart one by one at the call site, so a
        newly added control was shown to the operator and then silently ignored:
        a model taught with "shape" selected was saved with the default "ncc"
        and ran correlation forever. Building the whole set in one place means a
        new control only has to be added here.

        Returns:
            Keyword arguments accepted by
            ``MultiTargetWorkflow.teach_template``.
        """
        decimate, max_side = self.pyramid_config()
        return {
            "match_score_threshold": float(self._score_var.get()),
            "angle_step": float(self._angle_step_var.get()),
            "max_matches": int(self._max_matches_var.get()),
            "overlap": float(self._overlap_var.get()),
            "decimate_exponent": int(decimate),
            "coarse_template_side": int(max_side),
            "algorithm": self.algorithm(),
            "metric": self.metric(),
            "min_verify_level": self.verify_level(),
        }

    def algorithm(self) -> str:
        """Return the selected matcher: ``ncc`` or ``shape``."""
        value = str(self._algorithm_var.get()).strip()
        return value if value in ALGORITHM_VALUES else DEFAULT_ALGORITHM

    def set_algorithm(self, algorithm: str) -> None:
        """Restore the algorithm selector (project load / model switch)."""
        value = str(algorithm or "").strip()
        self._algorithm_var.set(value if value in ALGORITHM_VALUES else DEFAULT_ALGORITHM)

    @staticmethod
    def normalize_angle_range_half(value, fallback: int = DEFAULT_ANGLE_RANGE_HALF) -> int:
        """Round one angle half-range to whole degrees and clamp it to 0..180.

        Args:
            value: Candidate value; a model may carry a float (22.5) or a string.
            fallback: Returned when ``value`` cannot be read as a number.

        Returns:
            An integer half-range in ``[0, MAX_ANGLE_RANGE_HALF]``.
        """
        try:
            number = float(value)
        except (TypeError, ValueError):
            return int(fallback)
        if not math.isfinite(number):
            return int(fallback)
        number = max(0.0, min(float(MAX_ANGLE_RANGE_HALF), number))
        # Nearest integer, halves rounded up: 22.5 -> 23.  ``round()`` is
        # banker's rounding (22.5 -> 22), which surprises an operator.  The
        # widget only accepts integers, but an API-authored model can carry a
        # fraction, and truncating would silently shrink the taught range.
        return int(number + 0.5)

    def _validate_angle_text(self, proposed: str) -> bool:
        """Accept an empty box or an integer that does not exceed 180.

        Bound as the ``validate="key"`` command, so letters, signs, decimals and
        an out-of-range third digit never reach the variable -- including
        pasted text.

        Args:
            proposed: The value the widget would hold after this edit.

        Returns:
            True to allow the edit.
        """
        text = str(proposed).strip()
        if text == "":
            return True
        if not text.isdigit():
            return False
        return int(text) <= MAX_ANGLE_RANGE_HALF

    def _commit_angle_range(self) -> None:
        """Normalize the box and tell the app about the new half-range.

        An empty or unparsable box reverts to the last committed value instead of
        silently teaching a zero-degree search.
        """
        value = self.normalize_angle_range_half(
            str(self._angle_var.get()).strip(), self._angle_committed)
        self._angle_committed = value
        if str(self._angle_var.get()) != str(value):
            self._angle_var.set(str(value))
        self._fire(self.on_angle_range_changed, value)

    def angle_range_half(self) -> int:
        """Return the rotation half-range currently shown, in whole degrees.

        Reads the widget rather than a cached value so a teach/save that happens
        before ``<FocusOut>`` cannot pick up a stale range.
        """
        return self.normalize_angle_range_half(
            str(self._angle_var.get()).strip(), self._angle_committed)

    def set_angle_range_half(self, value) -> None:
        """Restore the widget from a model/project value (no callback)."""
        committed = self.normalize_angle_range_half(value)
        self._angle_committed = committed
        self._angle_var.set(str(committed))

    def verify_level(self) -> int:
        """Return how deep the refinement tracks (0 = full resolution)."""
        try:
            return max(0, int(float(self._verify_level_var.get())))
        except (TypeError, ValueError):
            return DEFAULT_VERIFY_LEVEL

    def set_verify_level(self, level: int) -> None:
        """Restore the verification-level widget (project load)."""
        try:
            value = max(0, int(level))
        except (TypeError, ValueError):
            value = DEFAULT_VERIFY_LEVEL
        self._verify_level_var.set(str(value))

    def metric(self) -> str:
        """Return the selected Halcon Metric policy."""
        value = str(self._metric_var.get()).strip()
        return value if value in METRIC_VALUES else DEFAULT_METRIC

    def set_metric(self, metric: str) -> None:
        """Restore the Metric widget (project load / model switch)."""
        value = str(metric or "").strip()
        self._metric_var.set(value if value in METRIC_VALUES else DEFAULT_METRIC)

    def pyramid_config(self) -> tuple:
        """Return ``(decimate_exponent, coarse_template_side)`` from the widgets.

        ``decimate_exponent`` is the real exponent the engine applies: 0 turns
        the coarse pyramid off, ``n`` targets ``2**-n`` resolution. It is a
        number rather than a flag because taught models use 2 and 3, which a
        checkbox could not express.

        A blank or malformed field falls back to the engine default instead of
        silently disabling the pyramid; a negative exponent clamps to 0.
        """
        try:
            decimate = int(float(self._pyramid_decimate_var.get()))
        except (TypeError, ValueError):
            decimate = DEFAULT_DECIMATE_EXPONENT
        decimate = max(0, decimate)
        try:
            size = int(float(self._pyramid_size_var.get()))
        except (TypeError, ValueError):
            size = DEFAULT_COARSE_TEMPLATE_SIDE
        if size <= 0:
            size = DEFAULT_COARSE_TEMPLATE_SIDE
        return (decimate, size)

    def set_pyramid_config(self, decimate: int, max_template_size: int,
                           template_longest_side: Optional[int] = None) -> None:
        """Restore the pyramid widgets (project load / model switch)."""
        self._pyramid_decimate_var.set(str(int(decimate)))
        self._pyramid_size_var.set(str(int(max_template_size)))
        self.update_pyramid_factor(template_longest_side)

    def update_pyramid_factor(self, template_longest_side: Optional[int] = None) -> None:
        """Show the ratio the engine would actually use.

        Args:
            template_longest_side: Longest side of the current template. Without
                it only the bounds can be shown, because the ratio depends on
                the support size.
        """
        decimate, size = self.pyramid_config()
        if not decimate:
            text = "实际比例: 1.00× (未降采样)"
        elif template_longest_side and template_longest_side > 0:
            # Same rule the engine applies: the more aggressive of the exponent
            # and the side cap. Showing the cap alone would report 1.00x for a
            # small support that the exponent does decimate.
            factor = min(2.0 ** -decimate, size / float(template_longest_side))
            factor = min(1.0, max(factor, min(1.0, 6.0 / float(template_longest_side))))
            text = f"实际比例: {factor:.2f}×"
        else:
            text = f"实际比例: ≤{2.0 ** -decimate:.2f}× (上限 {size}px)"
        self._pyramid_factor_label.config(text=text)

    def _fire_pyramid(self) -> None:
        """Push the pyramid widgets to the app and refresh the ratio label."""
        decimate, size = self.pyramid_config()
        self.update_pyramid_factor()
        self._fire(self.on_pyramid_changed, decimate, size)

    def set_matching_params(self, preprocessor_type: str,
                            score_threshold: float,
                            angle_range_half: float,
                            max_matches: int,
                            overlap: float = 0.3,
                            angle_step_deg: float = 1.0,
                            preprocessor: Optional[Dict[str, Any]] = None,
                            decimate_exponent: Optional[int] = None,
                            coarse_template_side: Optional[int] = None,
                            template_longest_side: Optional[int] = None,
                            metric: Optional[str] = None,
                            min_verify_level: Optional[int] = None,
                            algorithm: Optional[str] = None):
        """Set matching parameter widgets programmatically (for project restore).

        Args:
            preprocessor_type: One of raw/canny/sobel/clahe/threshold.
            score_threshold: Match score threshold (0.1-1.0).
            angle_range_half: Half-range in degrees (e.g. 30 for +/-30 deg).
            max_matches: Max number of matches (0 = unlimited).
            overlap: Max allowed IoU overlap in [0, 1] (default 0.3).
            angle_step_deg: Angle step in degrees (default 1.0).
            preprocessor: Full serialized config from the model manifest. When
                given, its parameters (clip_limit, thresholds, ...) are restored
                too; ``preprocessor_type`` alone cannot carry them, which used
                to make a re-taught template silently revert to the defaults.
            decimate_exponent: Non-zero enables the pyramid coarse search. When
                ``None`` the current widget value is kept (legacy callers).
            coarse_template_side: Longest template side on the coarse level.
            template_longest_side: Current template side, only used to render the
                actual downsampling ratio next to the widgets.
            metric: Halcon Metric policy; ``None`` keeps the current selection.
            min_verify_level: How deep refinement tracks; ``None`` keeps the
                current widget value.
            algorithm: Matcher to run; ``None`` keeps the current selection.
        """
        if preprocessor:
            self.apply_preprocessor_config(dict(preprocessor))
        else:
            # Legacy/partial callers know only the type; commit that type's
            # built-in defaults so the committed config never disagrees with the
            # widgets shown to the operator.
            self._preproc_var.set(preprocessor_type)
            self._build_preproc_params()
            self._preproc_committed = self._current_preproc_config()
        self._score_var.set(score_threshold)
        self.set_angle_range_half(angle_range_half)
        self._max_matches_var.set(max_matches)
        self._overlap_var.set(overlap)
        self._angle_step_var.set(angle_step_deg)
        if decimate_exponent is not None:
            self.set_pyramid_config(decimate_exponent,
                                    coarse_template_side if coarse_template_side is not None else 128,
                                    template_longest_side)
        if metric is not None:
            self.set_metric(metric)
        if min_verify_level is not None:
            self.set_verify_level(min_verify_level)
        if algorithm is not None:
            self.set_algorithm(algorithm)

    def get_alignment_mode(self) -> str:
        """Return the selected alignment mode key.

        An unrecognised label falls back to ``single_box`` rather than guessing,
        so a stale combobox value cannot silently select a different strategy
        than the one on screen.
        """
        return self._ALIGNMENT_LABELS.get(
            self._alignment_var.get(), "single_box")

    def set_alignment_mode(self, mode: str):
        """Select an alignment mode by key, e.g. ``'multi_point'``.

        An unknown key is displayed verbatim rather than coerced, so the label
        never claims one strategy while the workflow holds another.

        The combobox is ``readonly``, so a value outside its ``values`` list
        cannot normally be shown.  Callers that need to display a not-yet-
        selectable mode (``fixed_roi``/``none`` arriving from a loaded asset) go
        through :meth:`show_external_alignment_mode` instead, which temporarily
        widens the list.
        """
        self._alignment_var.set(self._KEY_TO_LABEL.get(mode, mode))

    def set_alignment_form(self, mode: Optional[str] = None) -> None:
        """Show the settings that belong to ``mode``.

        The widget set is a function of the alignment mode, so the swap happens in
        one place instead of at every call site that changes the mode.  Detector
        modes hide the template widgets rather than disabling them: six search
        parameters that silently do nothing are worse than six that are absent.
        """
        if mode is None:
            mode = self.get_alignment_mode()
        is_detector = mode == "obb"

        if is_detector:
            self._template_form.pack_forget()
            self._obb_form.pack(fill=tk.X)
        else:
            self._obb_form.pack_forget()
            self._template_form.pack(fill=tk.X)

        # The button means different things per mode, so its label must follow.
        self._create_btn.config(
            text="▶ 载入模型并自检" if is_detector else "▶ 创建/更新模板")
        # A detector needs no ROI; saying otherwise would invite a pointless step.
        self._roi_label.pack_forget() if is_detector else self._roi_label.pack(
            anchor=tk.W, padx=4, pady=2)

        # Control regions only exist for multi-point alignment.  Hidden (not
        # disabled) elsewhere: an empty list plus three buttons that cannot act
        # reads as a broken feature.
        if mode == "multi_point" and not is_detector:
            self._control_form.pack(fill=tk.X, before=self._create_btn)
        else:
            self._control_form.pack_forget()

    # -- detector settings ----------------------------------------------------

    def get_obb_settings(self) -> Dict[str, Any]:
        """Current detector settings, as passed to the adapter."""
        return {
            "model_path": self._obb_model_var.get().strip(),
            "conf": float(self._obb_conf_var.get()),
            "imgsz": int(self._obb_imgsz_var.get()),
        }

    def set_obb_detections(self, observations) -> None:
        """List every detection as a selectable anchor, best first.

        The unit of choice is a *box*, not a class.  A class alone is ambiguous
        when the reference image holds many instances of it — on a 169-detection
        sample, choosing "ship" says nothing about which ship sets the patch frame
        and the anchor pose.  Listing detections lets the user point at the actual
        part.

        Entries are named ``类别_编号`` and ordered by descending confidence, which
        is also the default selection, so the common case needs no interaction.
        """
        self._obb_detections = list(observations)
        entries = []
        for index, obs in enumerate(self._obb_detections):
            name = obs.class_name or str(obs.class_id)
            score = "n/a" if obs.score is None else f"{obs.score:.3f}"
            entries.append(f"{name}_{index}  ({score})")
        self._obb_anchor_combo.configure(values=entries)
        if entries:
            self._obb_anchor_var.set(entries[0])
        else:
            self._obb_anchor_var.set("")

    def get_anchor_index(self) -> Optional[int]:
        """Index into the detection list, or None when nothing is selected."""
        text = self._obb_anchor_var.get()
        if "_" not in text:
            return None
        try:
            return int(text.rsplit("_", 1)[1].split()[0])
        except (ValueError, IndexError):
            return None

    def get_anchor_observation(self):
        """The selected detection, or None."""
        index = self.get_anchor_index()
        detections = getattr(self, "_obb_detections", [])
        if index is None or not (0 <= index < len(detections)):
            return None
        return detections[index]

    def set_anchor_index(self, index: Optional[int]) -> None:
        """Select a detection by index."""
        detections = getattr(self, "_obb_detections", [])
        if index is None or not (0 <= index < len(detections)):
            self._obb_anchor_var.set("")
            return
        obs = detections[index]
        name = obs.class_name or str(obs.class_id)
        score = "n/a" if obs.score is None else f"{obs.score:.3f}"
        self._obb_anchor_var.set(f"{name}_{index}  ({score})")

    def get_anchor_class_id(self) -> Optional[int]:
        """Class of the selected detection, for messages and diagnostics."""
        obs = self.get_anchor_observation()
        return None if obs is None else obs.class_id

    def get_anchor_class_label(self) -> str:
        """Readable name of the selected detection."""
        obs = self.get_anchor_observation()
        if obs is None:
            return ""
        return obs.class_name or str(obs.class_id)

    def set_obb_model(self, model_path: str, digest: Optional[str] = None) -> None:
        """Record the loaded model path and display a short digest."""
        self._obb_model_var.set(model_path)
        self._obb_digest_label.config(
            text=(f"权重指纹: {digest[:12]}…" if digest else "权重指纹: (未载入)"),
            foreground="gray")

    def set_obb_status(self, text: str, ok: Optional[bool] = None) -> None:
        """Show the model self-check result (detections found, or why not)."""
        colour = {True: "green", False: "red", None: "gray"}[ok]
        self._obb_status_label.config(text=text, foreground=colour)

    def set_detector_ready(self, ready: bool) -> None:
        """Gate execution on a detector actually being loaded.

        A detector is not persisted with the model asset, so a reloaded OBB
        project starts with no detector.  Leaving Execute enabled would return
        zero targets and read as "no part on this image" rather than "no model
        attached" — a costly misdiagnosis on a production line.
        """
        self._detector_ready = ready
        self._refresh_exec_state()

    def _on_alignment_selected(self) -> None:
        """React to a user picking a mode: swap the form, then notify."""
        self.set_alignment_form()
        self._fire(self.on_alignment_mode_changed, self._alignment_var.get())

    @classmethod
    def _selectable_alignment_labels(cls) -> Tuple[str, ...]:
        return tuple(cls._SELECTABLE_ALIGNMENT_LABELS)

    def show_external_alignment_mode(self, mode: str) -> None:
        """Display a mode that is not user-selectable in this combobox.

        Used when a loaded model carries ``fixed_roi``/``none``: the mode is real
        and must be visible, but no teaching flow exists for it yet, so it is
        added to the list only for as long as it is the active value.
        """
        label = self._KEY_TO_LABEL.get(mode, mode)
        combo = self._alignment_combo
        if combo is not None:
            values = list(self._selectable_alignment_labels())
            if label not in values:
                values.append(label)
            combo.configure(values=values)
        self._alignment_var.set(label)
        self._using_external_alignment_mode = label not in set(
            self._selectable_alignment_labels())

    def _reset_alignment_choices(self) -> None:
        """Restore the combobox to its user-selectable options."""
        if self._alignment_combo is not None:
            self._alignment_combo.configure(
                values=self._selectable_alignment_labels())
        self._using_external_alignment_mode = False

    @property
    def debug_save_enabled(self) -> bool:
        """Whether debug image saving is enabled."""
        return self._debug_save_enabled

    @debug_save_enabled.setter
    def debug_save_enabled(self, value: bool):
        self._debug_save_enabled = value
        self._debug_save_var.set(value)

    def _on_debug_save_toggle(self):
        self._debug_save_enabled = self._debug_save_var.get()
        self._fire(self.on_debug_save_changed, self._debug_save_enabled)

    def set_progress(self, running: bool):
        """Start/stop the progress bar."""
        if running:
            self._progress.start(10)
        else:
            self._progress.stop()

    def enable_ui(self, enabled: bool):
        """Enable or disable all UI controls."""
        state = tk.NORMAL if enabled else tk.DISABLED
        for child in self.winfo_children():
            try:
                child.config(state=state)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fire(self, callback, *args):
        """Safely call a callback if set."""
        if callback is not None:
            if args:
                callback(*args)
            else:
                callback()

    def _on_tool_double_click(self, event):
        """Double-click a tool to edit."""
        selection = self._tool_tree.selection()
        if selection:
            label = selection[0]
            self._fire(self.on_tool_edit, label)

    def _on_edit_tool(self):
        selection = self._tool_tree.selection()
        if selection:
            self._fire(self.on_tool_edit, selection[0])

    def _on_delete_tool(self):
        selection = self._tool_tree.selection()
        if selection:
            label = selection[0]
            self._fire(self.on_tool_delete, label)

    def _on_move_up(self):
        selection = self._tool_tree.selection()
        if selection:
            label = selection[0]
            prev = self._tool_tree.prev(label)
            if prev:
                self._tool_tree.move(label, "", self._tool_tree.index(prev))

    def _on_move_down(self):
        selection = self._tool_tree.selection()
        if selection:
            label = selection[0]
            nxt = self._tool_tree.next(label)
            if nxt:
                self._tool_tree.move(label, "", self._tool_tree.index(nxt) + 1)

    def _add_composed(self, obj_type: str, title: str):
        """Show the dependency picker for a composed measurement.

        The slot names come from the registry (``spec.dep_param_names``), so the
        dialog cannot drift from the object the workflow will build.
        """
        if not self._template_created:
            messagebox.showwarning("提示", "请先创建模板")
            return

        entries = []
        for label in self._tool_tree.get_children():
            values = self._tool_tree.item(label, "values")
            object_type = values[2] if len(values) > 2 else ""
            entries.append((label, object_type))

        spec = get_spec(obj_type)
        candidates = composable_candidates(entries, list(spec.deps))
        for (dep_param, expected_type), slot in zip(spec.deps, candidates):
            if not slot:
                messagebox.showwarning(
                    "提示",
                    f"没有可用作「{_DEPENDENCY_HINTS.get(expected_type, expected_type)}」"
                    "的测量结果。\n"
                    f"请先添加对应的测量工具（当前需要填写 {dep_param}）。",
                )
                return

        result = ComposedMeasureDialog.ask(
            self, title=title, input_labels=candidates,
            param_keys=list(spec.dep_param_names),
        )

        if result:
            label = f"{obj_type}_{len(self._tool_tree.get_children()) + 1}"
            self._fire(self.on_add_composed, obj_type, label, result)
