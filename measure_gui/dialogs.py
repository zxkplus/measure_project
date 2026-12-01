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
