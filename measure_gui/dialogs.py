"""
Parameter dialogs for measurement tool configuration.

Each dialog is a tk.Toplevel that allows editing algorithm parameters
(sigma, threshold, transition, etc.) for a specific measurement tool.

The coordinate parameters (row, col, angle, length1, length2, etc.) are
typically set via interactive drawing on the template view and passed in,
while algorithm parameters are edited here.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable, Dict, Optional

import numpy as np


class BaseParamDialog(tk.Toplevel):
    """Base class for parameter dialogs."""

    def __init__(self, parent: tk.Widget, title: str = "Parameters",
                 params: Optional[Dict[str, Any]] = None):
        super().__init__(parent)
        self.title(title)
        self.result: Optional[Dict[str, Any]] = None
        self._params = params or {}
        self._vars: Dict[str, tk.Variable] = {}

        self.transient(parent)

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

        # Defer grab_set until window is viewable
        self.after(100, self._safe_grab_set)

        # Center on parent
        self.update_idletasks()
        if parent.winfo_rootx() > 0:
            x = parent.winfo_rootx() + parent.winfo_width() // 2 - self.winfo_width() // 2
            y = parent.winfo_rooty() + parent.winfo_height() // 2 - self.winfo_height() // 2
            self.geometry(f"+{x}+{y}")

    def _safe_grab_set(self):
        """Attempt grab_set, silently ignore if window not viewable yet."""
        try:
            self.grab_set()
        except tk.TclError:
            pass

    def _build_ui(self):
        # Subclasses override
        pass

    def _add_float_entry(self, parent: tk.Widget, label: str, key: str,
                         default: float, row: int, from_val: float = 0.0,
                         to_val: float = 1000.0):
        """Add a labeled float entry with a spinbox."""
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
        var = tk.DoubleVar(value=self._params.get(key, default))
        spin = ttk.Spinbox(parent, textvariable=var, from_=from_val, to=to_val,
                          increment=0.1, width=12)
        spin.grid(row=row, column=1, sticky=tk.W, padx=5, pady=2)
        self._vars[key] = var

    def _add_int_entry(self, parent: tk.Widget, label: str, key: str,
                       default: int, row: int, from_val: int = 0, to_val: int = 1000):
        """Add a labeled integer spinbox."""
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
        var = tk.IntVar(value=self._params.get(key, default))
        spin = ttk.Spinbox(parent, textvariable=var, from_=from_val, to=to_val,
                          increment=1, width=12)
        spin.grid(row=row, column=1, sticky=tk.W, padx=5, pady=2)
        self._vars[key] = var

    def _add_combo(self, parent: tk.Widget, label: str, key: str,
                   values: list, default: str, row: int):
        """Add a labeled combobox."""
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
        var = tk.StringVar(value=self._params.get(key, default))
        combo = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=15)
        combo.grid(row=row, column=1, sticky=tk.W, padx=5, pady=2)
        self._vars[key] = var

    def _add_buttons(self, parent: tk.Widget, row: int):
        """Add OK/Cancel buttons."""
        btn_frame = ttk.Frame(parent)
        btn_frame.grid(row=row, column=0, columnspan=2, pady=10)

        ttk.Button(btn_frame, text="确定", command=self._on_ok).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="取消", command=self._on_cancel).pack(side=tk.LEFT, padx=5)

    def _on_ok(self):
        self.result = {key: var.get() for key, var in self._vars.items()}
        self.destroy()

    def _on_cancel(self):
        self.result = None
        self.destroy()

    @classmethod
    def ask(cls, parent: tk.Widget, params: Optional[Dict[str, Any]] = None,
            **kwargs) -> Optional[Dict[str, Any]]:
        """Convenience: create dialog, wait, return result dict or None."""
        dlg = cls(parent, params=params, **kwargs)
        dlg.wait_window()
        return dlg.result


class EdgePointDialog(BaseParamDialog):
    """Dialog for EdgePointObject parameters."""

    def __init__(self, parent, params=None):
        super().__init__(parent, "边缘点参数 (Edge Point)", params)

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(main, text="算法参数", font=("TkDefaultFont", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        row += 1

        self._add_float_entry(main, "Length1 (采样框半长)", "length1", 50.0, row, 1.0, 2000.0); row += 1
        self._add_float_entry(main, "Length2 (采样框半宽)", "length2", 5.0, row, 1.0, 500.0); row += 1
        self._add_float_entry(main, "Sigma (平滑)", "sigma", 1.0, row, 0.0, 100.0); row += 1
        self._add_float_entry(main, "Threshold (阈值)", "threshold", 30.0, row, 0.0, 255.0); row += 1
        self._add_combo(main, "Interpolation (插值)", "interpolation",
                       ["linear", "cubic", "nearest"], "linear", row); row += 1

        self._add_buttons(main, row + 1)


class EdgePairDialog(BaseParamDialog):
    """Dialog for EdgePairObject parameters."""

    def __init__(self, parent, params=None):
        super().__init__(parent, "边缘对参数 (Edge Pair)", params)

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(main, text="算法参数", font=("TkDefaultFont", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        row += 1

        self._add_float_entry(main, "Length1 (采样框半长)", "length1", 50.0, row, 1.0, 2000.0); row += 1
        self._add_float_entry(main, "Length2 (采样框半宽)", "length2", 5.0, row, 1.0, 500.0); row += 1
        self._add_float_entry(main, "Sigma (平滑)", "sigma", 1.0, row, 0.0, 100.0); row += 1
        self._add_float_entry(main, "Threshold (阈值)", "threshold", 30.0, row, 0.0, 255.0); row += 1
        self._add_combo(main, "Interpolation (插值)", "interpolation",
                       ["linear", "cubic", "nearest"], "linear", row); row += 1

        self._add_buttons(main, row + 1)


class FitLineDialog(BaseParamDialog):
    """Dialog for FitLineObject parameters."""

    def __init__(self, parent, params=None):
        super().__init__(parent, "拟合直线参数 (Fit Line)", params)

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(main, text="算法参数", font=("TkDefaultFont", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        row += 1

        self._add_int_entry(main, "Num Measures (测量线数)", "num_measures", 10, row, 2, 200); row += 1
        self._add_float_entry(main, "平均宽度 (Avg Width)", "measure_length1", 10.0, row, 0.1, 1000.0); row += 1
        self._add_float_entry(main, "搜索深度 (Search Depth)", "measure_length2", 25.0, row, 0.1, 1000.0); row += 1
        self._add_float_entry(main, "Sigma (平滑)", "sigma", 1.0, row, 0.0, 100.0); row += 1
        self._add_float_entry(main, "Threshold (阈值)", "threshold", 30.0, row, 0.0, 255.0); row += 1
        self._add_combo(main, "Transition (边缘方向)", "transition",
                       ["all", "positive", "negative"], "all", row); row += 1

        self._add_buttons(main, row + 1)


class FitCircleDialog(BaseParamDialog):
    """Dialog for FitCircleObject parameters."""

    def __init__(self, parent, params=None):
        super().__init__(parent, "拟合圆参数 (Fit Circle)", params)

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(main, text="算法参数", font=("TkDefaultFont", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        row += 1

        self._add_int_entry(main, "Num Measures (测量线数)", "num_measures", 12, row, 3, 360); row += 1
        self._add_float_entry(main, "Measure Length1 (径向半长)", "measure_length1", 20.0, row, 0.1, 1000.0); row += 1
        self._add_float_entry(main, "Measure Length2 (切向半宽)", "measure_length2", 10.0, row, 0.1, 1000.0); row += 1
        self._add_float_entry(main, "Sigma (平滑)", "sigma", 1.0, row, 0.0, 100.0); row += 1
        self._add_float_entry(main, "Threshold (阈值)", "threshold", 30.0, row, 0.0, 255.0); row += 1
        self._add_combo(main, "Transition (边缘方向)", "transition",
                       ["all", "positive", "negative"], "all", row); row += 1
        # Which edge of each radial probe feeds the fit.  The probe scans from
        # outside the expected circle inward, so 'first' is the outermost edge
        # and 'last' the innermost one.  Mirrors the v2 measurements.circles
        # ``selection`` contract; 'nearest' keeps the legacy behaviour.
        self._add_combo(main, "Selection (边缘选择)", "selection",
                       ["nearest", "first", "last", "all"], "nearest", row); row += 1

        self._add_buttons(main, row + 1)


#: Display names for the composed measurement's dependency slots.  Showing the
#: raw parameter key ("line_a_label:") made the operator translate engine
#: vocabulary; the key is still the dict key handed to the workflow.
_DEPENDENCY_LABELS = {
    "point_a_label": "点 A",
    "point_b_label": "点 B",
    "point_label": "点",
    "line_a_label": "线段 A",
    "line_b_label": "线段 B",
    "line_label": "线段",
    "circle_label": "圆",
}


class ComposedMeasureDialog(BaseParamDialog):
    """Dialog for composed measurement (distance, angle) — just label selection."""

    def __init__(self, parent, title: str, input_labels,
                 param_keys: list, params=None):
        """Build the label picker.

        Args:
            parent: Tk parent widget.
            title: Dialog title.
            input_labels: Either one flat label list shared by every field
                (legacy shape) or one list per field, in ``param_keys`` order.
                Per-field lists are what keeps a line out of a point slot.
            param_keys: Dependency parameter names, in dependency order.
            params: Existing values to preselect (edit mode).
        """
        self._param_keys = list(param_keys)
        # Normalize to one candidate list per field.  The legacy flat shape is
        # still accepted so an out-of-tree caller cannot break on the change.
        if input_labels and all(isinstance(item, str) for item in input_labels):
            self._input_labels = [list(input_labels) for _ in self._param_keys]
        else:
            self._input_labels = [list(items) for items in input_labels]
        super().__init__(parent, title, params)

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0
        preselected = set()
        for index, key in enumerate(self._param_keys):
            candidates = (
                self._input_labels[index]
                if index < len(self._input_labels) else []
            )
            label = _DEPENDENCY_LABELS.get(key, key)
            ttk.Label(main, text=f"{label}:").grid(
                row=row, column=0, sticky=tk.W, padx=5, pady=2)
            current = self._params.get(key, "")
            if not current and candidates:
                # Preselect something usable instead of an empty readonly
                # combobox -- but never the same result twice.  Defaulting both
                # slots of "two-point line" to the same point silently produced a
                # degenerate segment (``coincident_points``) that looked like an
                # engine fault rather than a dialog default.
                current = next(
                    (c for c in candidates if c not in preselected),
                    candidates[0],
                )
            preselected.add(current)
            var = tk.StringVar(value=current)
            combo = ttk.Combobox(main, textvariable=var, values=candidates,
                                state="readonly", width=20)
            combo.grid(row=row, column=1, sticky=tk.W, padx=5, pady=2)
            self._vars[key] = var
            row += 1

        self._add_buttons(main, row + 1)

    def _on_ok(self):
        """Refuse to close while a slot is unset or two slots share one result."""
        missing = [key for key in self._param_keys if not self._vars[key].get()]
        if missing:
            messagebox.showwarning(
                "提示",
                "请为每个输入选择测量结果：\n"
                + "\n".join(_DEPENDENCY_LABELS.get(key, key) for key in missing),
            )
            return
        chosen = [self._vars[key].get() for key in self._param_keys]
        if len(set(chosen)) != len(chosen):
            # Two inputs bound to the same measurement is never the intent for
            # the composed types offered here, and the engine can only answer
            # with a degenerate result (zero-length line, zero distance).
            messagebox.showwarning(
                "提示",
                "每个输入必须选择不同的测量结果。\n"
                "同一个测量结果不能同时填入两个输入。",
            )
            return
        super()._on_ok()


class TemplateMatchPointDialog(BaseParamDialog):
    """Dialog for template-matching point measurement parameters."""

    def __init__(self, parent, params=None):
        defaults = {
            "template_size": 40,
            "preprocessor_type": "raw",
            "match_score_threshold": 0.5,
            "angle_range_half": 15.0,
            "angle_step": 1.0,
            "use_subpixel": True,
            "decimate_exponent": 0,
            "coarse_template_side": 128,
            "metric": "use_polarity",
            "algorithm": "ncc",
        }
        if params:
            defaults.update(params)
        super().__init__(parent, "模板匹配点参数", defaults)

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(main, text="算法参数", font=("TkDefaultFont", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        row += 1

        self._add_int_entry(main, "模板尺寸 (px)", "template_size", 40, row, 10, 200); row += 1
        self._add_combo(main, "预处理类型", "preprocessor_type",
                       ["raw", "canny", "sobel", "clahe", "threshold"],
                       "raw", row); row += 1
        self._add_float_entry(main, "匹配分数阈值", "match_score_threshold", 0.5, row, 0.1, 1.0); row += 1
        self._add_float_entry(main, "角度搜索范围 (±度)", "angle_range_half", 15.0, row, 0.0, 180.0); row += 1
        self._add_float_entry(main, "角度步长 (度)", "angle_step", 1.0, row, 0.1, 10.0); row += 1

        # Subpixel checkbox (no _add_checkbox helper)
        ttk.Label(main, text="亚像素精度:").grid(
            row=row, column=0, sticky=tk.W, padx=5, pady=2)
        var = tk.BooleanVar(value=self._params.get("use_subpixel", True))
        cb = ttk.Checkbutton(main, variable=var)
        cb.grid(row=row, column=1, sticky=tk.W, padx=5, pady=2)
        self._vars["use_subpixel"] = var
        row += 1

        # Pyramid: an on/off switch plus the size cap that actually sets the
        # downsampling ratio (the engine ignores the level number, so the old
        # 2x/4x/8x list offered three labels for one behaviour).
        ttk.Label(main, text="降采样指数 (0=关):").grid(
            row=row, column=0, sticky=tk.W, padx=5, pady=2)
        decimate_var = tk.StringVar(
            value=str(int(self._params.get("decimate_exponent", 1))))
        decimate_entry = ttk.Entry(main, textvariable=decimate_var, width=6)
        decimate_entry.grid(row=row, column=1, sticky=tk.W, padx=5, pady=2)
        self._vars["decimate_exponent"] = decimate_var
        row += 1

        self._add_int_entry(main, "模板边长上限 (px)", "coarse_template_side",
                            128, row, 16, 100000); row += 1

        # Halcon's Metric: the tolerant mode also accepts a part whose contrast
        # is globally inverted, at the cost of accepting its negative too.
        self._add_combo(main, "极性 Metric", "metric",
                        ["use_polarity", "ignore_global_polarity"],
                        "use_polarity", row); row += 1
        # Which matcher this tool runs. Both settings must reach the tool's own
        # TemplatePoint: showing a control that nothing reads is worse than not
        # showing it at all.
        self._add_combo(main, "匹配算法 Algorithm", "algorithm",
                        ["ncc", "shape"], "ncc", row); row += 1

        self._add_buttons(main, row + 1)

    def _on_ok(self):
        """Normalize the pyramid widget values before they reach the model.

        The checkbox yields a bool while the manifest stores an int, and a
        cleared size entry would otherwise reach ``TemplatePoint`` as 0.
        """
        super()._on_ok()
        if self.result is None:
            return
        # The exponent is a number, not a flag: taught models use 2 and 3.
        # A blank field keeps the engine default rather than turning the
        # pyramid off, which is what the previous checkbox logic did.
        try:
            decimate = int(float(self.result.get("decimate_exponent")))
        except (TypeError, ValueError):
            decimate = 1
        self.result["decimate_exponent"] = max(0, decimate)
        try:
            size = int(self.result.get("coarse_template_side", 128))
        except (TypeError, ValueError):
            size = 128
        self.result["coarse_template_side"] = max(16, size)


class ControlBoxDialog(BaseParamDialog):
    """Parameters of one rectangular control region.

    The region replaces the old "click a point, get a fixed 40 px square" model:
    width and height are independent, the angle is editable, and the matching
    knobs that used to be hard-coded per control point live here instead.
    """

    #: Preprocessor types offered per region.  Same vocabulary as the template
    #: preprocessor so a model cannot mix two spellings.
    PREPROCESSOR_TYPES = ("raw", "canny", "sobel", "clahe", "threshold")

    def __init__(self, parent, params=None):
        defaults = {
            "center_row": 0.0,
            "center_col": 0.0,
            "height": 40.0,
            "width": 40.0,
            "angle_deg": 0.0,
            "match_score_threshold": 0.5,
            "angle_range_half": 10.0,
            "angle_step": 1.0,
            "search_radius_px": 0.0,
            "use_subpixel": True,
            "preprocessor_type": "raw",
            "preprocessor_params": "",
        }
        if params:
            source = dict(params)
            preproc = source.pop("preprocessor_data", None)
            if isinstance(preproc, dict):
                source.setdefault("preprocessor_type", preproc.get("type", "raw"))
                extra = {k: v for k, v in preproc.items() if k != "type"}
                if extra and not source.get("preprocessor_params"):
                    source["preprocessor_params"] = "; ".join(
                        f"{k}={v}" for k, v in extra.items()
                    )
            angle_range = source.pop("angle_range", None)
            if angle_range is not None and "angle_range_half" not in source:
                source["angle_range_half"] = max(
                    abs(float(angle_range[0])), abs(float(angle_range[1]))
                )
            defaults.update(source)
        super().__init__(parent, "控制框参数 (Control Region)", defaults)

    def _build_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(main, text="几何 (拉直模板坐标系)",
                  font=("TkDefaultFont", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        row += 1

        self._add_float_entry(main, "中心行 (px)", "center_row", 0.0, row, 0.0, 100000); row += 1
        self._add_float_entry(main, "中心列 (px)", "center_col", 0.0, row, 0.0, 100000); row += 1
        self._add_float_entry(main, "高 (px)", "height", 40.0, row, 8.0, 100000); row += 1
        self._add_float_entry(main, "宽 (px)", "width", 40.0, row, 8.0, 100000); row += 1
        self._add_float_entry(main, "角度 (°, 逆时针正)", "angle_deg", 0.0, row, -180.0, 180.0); row += 1

        ttk.Label(main, text="匹配",
                  font=("TkDefaultFont", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, pady=(8, 5))
        row += 1

        self._add_float_entry(main, "匹配分数阈值", "match_score_threshold", 0.5, row, 0.05, 1.0); row += 1
        self._add_float_entry(main, "角度搜索范围 (±°)", "angle_range_half", 10.0, row, 0.0, 180.0); row += 1
        self._add_float_entry(main, "角度步长 (°)", "angle_step", 1.0, row, 0.1, 10.0); row += 1
        self._add_float_entry(main, "搜索半径 (px, 0=整个模板)", "search_radius_px", 0.0, row, 0.0, 5000.0); row += 1

        ttk.Label(main, text="亚像素精度:").grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
        subpixel_var = tk.BooleanVar(value=bool(self._params.get("use_subpixel", True)))
        ttk.Checkbutton(main, variable=subpixel_var).grid(
            row=row, column=1, sticky=tk.W, padx=5, pady=2)
        self._vars["use_subpixel"] = subpixel_var
        row += 1

        self._add_combo(main, "预处理类型", "preprocessor_type",
                        list(self.PREPROCESSOR_TYPES), "raw", row); row += 1

        ttk.Label(main, text="预处理参数").grid(
            row=row, column=0, sticky=tk.W, padx=5, pady=2)
        params_var = tk.StringVar(value=str(self._params.get("preprocessor_params", "")))
        ttk.Entry(main, textvariable=params_var, width=22).grid(
            row=row, column=1, sticky=tk.W, padx=5, pady=2)
        self._vars["preprocessor_params"] = params_var
        row += 1
        ttk.Label(main, text="例: clip_limit=3.0; tile=8 （留空用默认）",
                  foreground="gray").grid(row=row, column=0, columnspan=2,
                                          sticky=tk.W, padx=5)
        row += 1

        self._add_buttons(main, row + 1)

    def _on_ok(self):
        """Validate the geometry and fold the free-form parameters into a dict.

        Validation happens here rather than in the caller so an out-of-range
        value cannot travel to the engine and only surface as a failed template
        build much later.
        """
        super()._on_ok()
        if self.result is None:
            return
        try:
            height = float(self.result["height"])
            width = float(self.result["width"])
            if height < 8.0 or width < 8.0:
                raise ValueError("控制框的高和宽都必须 ≥ 8 px")
            angle_half = abs(float(self.result["angle_range_half"]))
            if angle_half > 180.0:
                raise ValueError("角度搜索范围不得超过 ±180°")
            preproc_data = build_control_preprocessor_data(
                str(self.result.get("preprocessor_type", "raw")),
                str(self.result.get("preprocessor_params", "")),
            )
        except ValueError as exc:
            messagebox.showwarning("参数不合法", str(exc), parent=self)
            self.result = None
            return

        self.result.update({
            "center_row": float(self.result["center_row"]),
            "center_col": float(self.result["center_col"]),
            "height": height,
            "width": width,
            "angle_deg": float(self.result["angle_deg"]),
            "match_score_threshold": float(self.result["match_score_threshold"]),
            "angle_range": (-angle_half, angle_half),
            "angle_step": float(self.result["angle_step"]),
            "search_radius_px": float(self.result["search_radius_px"]),
            "use_subpixel": bool(self.result["use_subpixel"]),
            "preprocessor_data": preproc_data,
        })


def build_control_preprocessor_data(kind: str, text: str = "") -> Dict[str, Any]:
    """Build a serialised preprocessor dict for one control region.

    The dialog offers a type plus a free-form ``key=value; key=value`` field
    instead of five parameter widgets: the parameters differ per type, and the
    ones that matter (CLAHE clip limit, Canny thresholds) are the same names the
    template preprocessor already stores.  Defaults come from the registry, so a
    blank field means "the type's defaults" rather than an incomplete dict.

    Args:
        kind: One of :data:`ControlBoxDialog.PREPROCESSOR_TYPES`.
        text: ``key=value`` pairs separated by ``;`` or ``,``.

    Returns:
        A dict ready to store as ``ControlPoint.preprocessor_data``.

    Raises:
        ValueError: On an unknown type, an unknown key, or an unparsable pair.
    """
    from measure.measure_template import _PREPROCESSOR_REGISTRY

    kind = str(kind or "raw")
    if kind not in _PREPROCESSOR_REGISTRY:
        raise ValueError(f"未知的预处理类型: {kind}")
    data = dict(_PREPROCESSOR_REGISTRY[kind]().serialize())

    pairs = [chunk.strip() for chunk in str(text).replace(",", ";").split(";")]
    for pair in pairs:
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"预处理参数 '{pair}' 缺少 '='")
        key, value = (part.strip() for part in pair.split("=", 1))
        if key in ("type", ""):
            raise ValueError("预处理参数不能覆盖 type")
        # ``tile`` is the shorthand the dialog hint advertises; the registry key is
        # ``tile_grid_size``.  Accepting both keeps the hint from lying.
        if key == "tile" and "tile_grid_size" in data:
            key = "tile_grid_size"
        if key not in data:
            raise ValueError(
                f"预处理类型 {kind} 没有参数 '{key}'（可用: "
                f"{', '.join(k for k in data if k != 'type') or '无'}）"
            )
        data[key] = _coerce_param(data[key], value)

    if kind == "clahe" and "tile_grid_size" in data:
        tile = data["tile_grid_size"]
        if isinstance(tile, (int, float)):
            data["tile_grid_size"] = [int(tile), int(tile)]
        elif isinstance(tile, (list, tuple)) and len(tile) == 1:
            # ``tile=6`` names one side; CLAHE stores a pair.
            data["tile_grid_size"] = [int(tile[0]), int(tile[0])]
    return data


def _coerce_param(current: Any, text: str) -> Any:
    """Coerce ``text`` to the type of ``current`` for parameter overrides."""
    if isinstance(current, (list, tuple)):
        values = [chunk.strip() for chunk in text.strip("[]() ").split(",") if chunk.strip()]
        return [int(v) for v in values]
    if isinstance(current, bool):
        return text.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(float(text))
    if isinstance(current, float):
        return float(text)
    return text


class RegionMaskDialog(tk.Toplevel):
    """Paint the inclusion mask of one control region ("ignore" brush).

    Why a dialog rather than an on-canvas tool: the mask lives in **support**
    coordinates (the straightened region crop), while the main canvas shows the
    reference image.  Painting on the crop is the only way the operator sees
    exactly which pixels the correlation will use — and it is what OV20i's aligner
    calls the ignore brush.

    The returned mask is a boolean array of the support's own shape; ``None``
    means "no mask" (use every pixel).
    """

    MAX_DISPLAY = 420
    BRUSH_RADIUS = 6

    def __init__(self, parent, crop: np.ndarray, mask: Optional[np.ndarray] = None,
                 title: str = "控制框遮罩 (Ignore)"):
        super().__init__(parent)
        self.title(title)
        self.result: Optional[np.ndarray] = None
        #: False when the operator cancelled; ``result is None`` alone cannot say
        #: that, because "no mask" is a legitimate accepted answer.
        self.accepted = False
        self._crop = np.asarray(crop)
        if self._crop.ndim == 3:
            self._crop = self._crop[:, :, 0]
        height, width = self._crop.shape[:2]
        self._mask = (np.ones((height, width), bool) if mask is None
                      else np.array(mask, dtype=bool, copy=True))
        self._erasing = tk.BooleanVar(value=False)
        self._brush = tk.IntVar(value=self.BRUSH_RADIUS)
        self._scale = min(1.0, self.MAX_DISPLAY / max(height, width))
        self._photo = None

        self.transient(parent)
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        # Keep the id so closing before it fires cancels it: a pending callback
        # against a destroyed widget raises TclError and can take the interpreter
        # down for whatever runs next.
        self._grab_timer = self.after(100, self._safe_grab_set)
        self.update_idletasks()
        if parent.winfo_rootx() > 0:
            x = parent.winfo_rootx() + parent.winfo_width() // 2 - self.winfo_width() // 2
            y = parent.winfo_rooty() + parent.winfo_height() // 2 - self.winfo_height() // 2
            self.geometry(f"+{x}+{y}")

    def _safe_grab_set(self) -> None:
        self._grab_timer = None
        try:
            self.grab_set()
        except tk.TclError:
            pass

    def destroy(self) -> None:
        """Cancel the pending grab before tearing the window down."""
        timer = getattr(self, "_grab_timer", None)
        if timer is not None:
            try:
                self.after_cancel(timer)
            except tk.TclError:
                pass
            self._grab_timer = None
        super().destroy()

    # -- UI -------------------------------------------------------------------

    def _build_ui(self) -> None:
        from measure_gui.utils import cv2_to_tk

        frame = ttk.Frame(self, padding=8)
        frame.pack(fill=tk.BOTH, expand=True)

        height, width = self._crop.shape[:2]
        ttk.Label(
            frame,
            text=(f"支撑 {width}×{height} px — 涂掉不参与匹配的像素"
                  f"（眩光、背景纹理、标签）"),
            foreground="gray",
        ).pack(anchor=tk.W, pady=(0, 4))

        canvas_w = max(1, int(round(width * self._scale)))
        canvas_h = max(1, int(round(height * self._scale)))
        self._canvas = tk.Canvas(frame, width=canvas_w, height=canvas_h,
                                 bg="#1e1e1e", highlightthickness=0,
                                 cursor="crosshair")
        self._canvas.pack()
        self._photo = cv2_to_tk(self._crop, master=self._canvas)
        self._canvas.create_image(0, 0, anchor=tk.NW, image=self._photo)
        self._overlay = self._canvas.create_image(0, 0, anchor=tk.NW)

        self._canvas.bind("<Button-1>", self._on_paint)
        self._canvas.bind("<B1-Motion>", self._on_paint)
        self._canvas.bind("<Button-3>", self._on_erase)
        self._canvas.bind("<B3-Motion>", self._on_erase)

        controls = ttk.Frame(frame)
        controls.pack(fill=tk.X, pady=(6, 0))
        ttk.Checkbutton(controls, text="橡皮擦 (也可右键涂)",
                        variable=self._erasing).pack(side=tk.LEFT)
        ttk.Label(controls, text="笔刷").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Spinbox(controls, from_=2, to=40, textvariable=self._brush,
                    width=4).pack(side=tk.LEFT)

        buttons = ttk.Frame(frame)
        buttons.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(buttons, text="清空遮罩",
                   command=self._on_clear).pack(side=tk.LEFT)
        ttk.Button(buttons, text="取消",
                   command=self._on_cancel).pack(side=tk.RIGHT, padx=4)
        ttk.Button(buttons, text="确定",
                   command=self._on_ok).pack(side=tk.RIGHT)

        self._refresh_overlay()

    # -- painting --------------------------------------------------------------

    def _support_pixel(self, canvas_x: float, canvas_y: float):
        scale = self._scale if self._scale > 0 else 1.0
        return int(canvas_y / scale), int(canvas_x / scale)

    def _paint_at(self, canvas_x: float, canvas_y: float, value: bool) -> None:
        row, col = self._support_pixel(canvas_x, canvas_y)
        height, width = self._mask.shape
        if not (0 <= row < height and 0 <= col < width):
            return
        radius = max(1, int(round(self._brush.get() / max(self._scale, 1e-6))))
        r0, r1 = max(0, row - radius), min(height, row + radius + 1)
        c0, c1 = max(0, col - radius), min(width, col + radius + 1)
        yy, xx = np.ogrid[r0:r1, c0:c1]
        disc = (yy - row) ** 2 + (xx - col) ** 2 <= radius ** 2
        self._mask[r0:r1, c0:c1][disc] = value
        self._refresh_overlay()

    def _on_paint(self, event) -> None:
        self._paint_at(event.x, event.y, not self._erasing.get())

    def _on_erase(self, event) -> None:
        self._paint_at(event.x, event.y, False)

    def _refresh_overlay(self) -> None:
        """Dim the excluded pixels so the operator sees the mask itself."""
        height, width = self._mask.shape
        rgb = np.zeros((height, width, 3), np.uint8)
        rgb[self._mask] = (80, 190, 80)
        rgb[~self._mask] = (40, 40, 200)
        if self._scale != 1.0:
            import cv2
            rgb = cv2.resize(rgb, (max(1, int(width * self._scale)),
                                   max(1, int(height * self._scale))),
                             interpolation=cv2.INTER_NEAREST)
        from measure_gui.utils import cv2_to_tk

        self._photo_overlay = cv2_to_tk(rgb, master=self._canvas)
        self._canvas.itemconfig(self._overlay, image=self._photo_overlay)

    # -- result ----------------------------------------------------------------

    def _on_clear(self) -> None:
        self._mask[:, :] = True
        self._refresh_overlay()

    def _on_ok(self) -> None:
        self.accepted = True
        self.result = (None if bool(self._mask.all())
                       else np.array(self._mask, dtype=bool, copy=True))
        self.destroy()

    def _on_cancel(self) -> None:
        self.result = None
        self.destroy()

    @classmethod
    def ask(cls, parent, crop, mask=None, title="控制框遮罩 (Ignore)"):
        """Return ``(accepted, mask)``; ``mask`` is None when nothing is excluded."""
        dialog = cls(parent, crop, mask=mask, title=title)
        dialog.wait_window()
        return dialog.accepted, dialog.result
