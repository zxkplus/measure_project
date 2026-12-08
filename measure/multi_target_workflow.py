"""
Unified multi-target measurement workflow.

This is the single implementation shared by the GUI, the v1 REST API and the
v2 engine.  It was promoted from ``measure_gui.multi_target`` so that no API
layer has to import from a GUI package.

Pipeline
--------
Teach:
    1. ``teach_template`` defines an oriented ROI (a rotated box) on the
       reference image and derives the straightened patch template.
    2. Measurement tools are then defined in **patch coordinates**.
Inspect:
    1. Multi-target template matching finds all instances of the ROI.
    2. For each instance the patch is straightened and the tools run on it.
    3. Results are mapped back to the inspection image via the alignment
       inverse transform (``AlignResult.M_inv``).

Alignment is pluggable via :mod:`measure.alignment` (single-box rigid or
multi-control-point affine refinement).
"""

from __future__ import annotations
import time

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cv2
import logging
logger = logging.getLogger(__name__)
import numpy as np

from measure.constants import EPS
from measure.viz import to_bgr, draw_text_shadow
from measure.computation_types import (
    CircleValue,
    ComputationContractError,
    LineValue,
    Space,
    observed,
)
from measure.geometry_ops import (
    line_angle,
    line_through_points,
    point_circle_distance,
    point_distance,
    point_line_distance,
    segment_distance,
)
from measure.measure_workflow import (
    EdgePairObject,
    EdgePointObject,
    FitCircleObject,
    FitLineObject,
    MeasurementWorkflow,
    PointCircleDistanceObject,
    PointLineDistanceObject,
    TemplateMatchPointObject,
    TwoLinesAngleObject,
    TwoPointsDistanceObject,
    TwoPointsLineObject,
)
from measure.measure_template import (
    CannyPreprocessor,
    CLAHEPreprocessor,
    Preprocessor,
    RawPreprocessor,
    SobelPreprocessor,
    TemplatePoint,
    ThresholdPreprocessor,
    _PREPROCESSOR_REGISTRY,
    _fine_candidate_limit,
    pyramid_setting,
    _deserialize_preprocessor,
)

from measure.object_specs import (
    OBJECT_SPECS,
    accepts_result_type,
    defaults_for,
    factory_table,
    get_spec,
)
from measure.alignment import (
    AlignmentStrategy,
    AlignResult,
    FixedRoiAlignment,
    NoneAlignment,
    ObbAlignment,
    SingleBoxAlignment,
    MultiPointAlignment,
    strategy_from_roi_state,
)
from measure.rectify import (
    crop_and_straighten,
    map_point_to_original,
    map_point_via_affine,
)
from measure.result_format import (
    _format_geometric_result,
    _format_result_dict,
)

# The object-type registry lives in measure.object_specs; these aliases
# keep the historical private names working inside this module and for
# callers that imported them from here.
_OBJECT_FACTORIES = factory_table()
_get_defaults = defaults_for


@dataclass
class TargetResult:
    """Aggregated measurement results for a single matched target.

    ``id`` is a 1-based display index matching the order returned by
    :meth:`MultiTargetWorkflow.measure` (both for valid instances and for
    matches that fell below the score threshold).

    ``measurements`` maps measurement label -> result.  Primitive results are
    stored as the JSON-serializable dicts produced by
    :func:`_map_result_to_original` (coordinates already mapped back to the
    inspection image); this is why the values are dicts rather than
    ``GeometricResult`` instances.

    ``valid`` means "this target's output can be trusted", defined as:

      * no tools defined  -> decided by the locator alone (a match above the
        score threshold).  This is a supported configuration, not a degenerate
        one: for a pure localisation task the pose *is* the deliverable.
      * tools defined     -> locator matched AND every tool produced a valid
        result.

    A model with no tools therefore reports ``valid=True`` with an empty
    ``measurements`` — do not read that emptiness as failure; check
    :attr:`is_localization_only` if you need to distinguish the cases.

    ``rotation_deg`` is the target's **absolute orientation**, in degrees, in the
    same sense as :func:`measure.rectify.compute_rotated_box_corners` (visually
    counter-clockwise positive).  It is not a delta from the taught/reference
    orientation, so drawing a box around the target needs no further sign change.

    Stage 1 reports a *relative* rotation and the two locator families encode it
    with opposite signs — a template matcher gives ``absolute - taught``, a
    detector gives ``taught - absolute`` — so the conversion lives with the
    strategy (:meth:`AlignmentStrategy.absolute_rotation`) rather than here.
    Confusing the two is near-invisible: every locator reports zero at the taught
    pose, so only a rotated part reveals it, and then as twice the deviation in
    the mirrored direction.  ``tests/test_absolute_rotation.py`` pins this
    against ground truth.
    """

    id: int
    #: Correlation score from stage 1, or ``None`` when nothing was searched
    #: (the ``none`` / ``fixed_roi`` alignment modes).  Callers comparing this
    #: against a threshold must handle None explicitly — ``None < t`` raises.
    score: Optional[float]
    rotation_deg: float
    scale: float
    center_row: float
    center_col: float
    valid: bool
    measurements: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def pose(self) -> Dict[str, float]:
        """Stage-1 localisation result as one dict.

        These five values are produced by the locator alone — they exist even
        when the model defines no measurement tools, which is the whole output
        of a pure localisation task.  Exposed as a view over the existing fields
        (never copied) so the two cannot drift apart.
        """
        return {
            "center_row": self.center_row,
            "center_col": self.center_col,
            "angle_deg": self.rotation_deg,
            "scale": self.scale,
            "score": self.score,
        }

    @property
    def is_localization_only(self) -> bool:
        """True when the model defined no tools, so ``pose`` is the entire result."""
        return not self.measurements

    def to_dict(self) -> Dict[str, Any]:
        # Existing keys are load-bearing for shipped callers; only ever append.
        return {
            "id": self.id,
            "score": self.score,
            "rotation_deg": self.rotation_deg,
            "scale": self.scale,
            "center_row": self.center_row,
            "center_col": self.center_col,
            "valid": self.valid,
            "measurements": {
                label: _result_to_dict(r)
                for label, r in self.measurements.items()
            },
            "meta": self.meta,
            "pose": self.pose,
            "is_localization_only": self.is_localization_only,
        }

    def summary_text(self) -> str:
        """Single-line summary for target list display."""
        # ``score`` is None for search-free models; a bare format spec would
        # raise TypeError deep inside the GUI's result rendering.
        score_txt = "n/a" if self.score is None else f"{self.score:.3f}"
        return (
            f"[Target #{self.id}] score={score_txt}, "
            f"rot={self.rotation_deg:.1f}°, "
            f"center=({self.center_row:.1f}, {self.center_col:.1f}), "
            f"{'✓' if self.valid else '✗'}"
        )


def _fmt_score(score: Optional[float], digits: int = 3) -> str:
    """Render a stage-1 score, or ``"n/a"`` when nothing was searched.

    Search-free alignment modes leave ``TargetResult.score`` as None; every
    display path formats it, so the guard lives here instead of at each site.
    """
    if score is None:
        return "n/a"
    return f"{float(score):.{digits}f}"


def _result_to_dict(result) -> Dict[str, Any]:
    """Convert a GeometricResult to a plain dict.

    Some measurement objects publish an already plain mapping rather than a
    ``GeometricResult``; returning it as a copy keeps ``TargetResult.to_dict()``
    usable for both shapes instead of raising ``AttributeError`` on ``.type``.
    """
    if result is None:
        return {"valid": False}
    if isinstance(result, dict):
        return dict(result)
    d = {
        "type": result.type,
        "label": result.label,
        "valid": result.valid,
    }
    # Add type-specific values
    if hasattr(result, "row") and hasattr(result, "col"):
        d["row"] = result.row
        d["col"] = result.col
    if hasattr(result, "value"):
        d["value"] = result.value
    if hasattr(result, "a") and hasattr(result, "b") and hasattr(result, "c"):
        d["a"] = result.a
        d["b"] = result.b
        d["c"] = result.c
    if hasattr(result, "start_row"):
        d["start_row"] = result.start_row
        d["start_col"] = result.start_col
        d["end_row"] = result.end_row
        d["end_col"] = result.end_col
    if hasattr(result, "radius"):
        d["radius"] = result.radius
        d["center_row"] = result.center_row
        d["center_col"] = result.center_col
    if hasattr(result, "value_deg"):
        d["value_deg"] = result.value_deg
    if result.meta:
        d["meta"] = result.meta
    return d


# ===========================================================================
# Known object types for serialization
# ===========================================================================

# Maps object_type string -> (constructor_fn, params_from_dict_fn)

class _VirtualPoint:
    """Lightweight wrapper for virtual EdgePair endpoints in measurement_objects."""

    def __init__(self, label: str, result: "PointResult"):
        self.label = label
        self.result = result
        self._cached_measure = None












# ===========================================================================
# Profile debug image builder
# ===========================================================================


def _build_profile_image(
    roi_img: Optional[np.ndarray],
    gradient: np.ndarray,
    threshold: float,
    label: str,
    obj_type: str,
    img_width: int = 600,
    roi_height: int = 80,
    curve_height: int = 150,
) -> np.ndarray:
    """生成 ROI + 曲线上下拼接的 profile 调试图。

    上半部分：摆正的 ROI 小图（灰度转BGR）
    下半部分：gradient 曲线 + 阈值线

    Args:
        roi_img: ROI图像（可选）
        gradient: 梯度数据
        threshold: 阈值
        label: 标签名称
        obj_type: 对象类型
        img_width: 输出图像宽度
        roi_height: ROI区域高度
        curve_height: 曲线区域高度

    Returns:
        BGR 图像
    """
    margin = 10
    label_h = 25  # 标签区域高度
    total_h = label_h + roi_height + curve_height
    total_w = img_width

    canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 240

    # --- 标签区域 ---
    type_str = "EdgePt" if obj_type == "EdgePoint" else "EdgePr"
    label_text = f"{label} ({type_str}) threshold={threshold:.1f}"
    cv2.putText(canvas, label_text, (margin, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.line(canvas, (0, label_h), (total_w, label_h), (200, 200, 200), 1)

    # --- ROI 区域 ---
    roi_y_start = label_h

    # 计算曲线绘图区左右边界（ROI 与曲线共用，确保 X 轴一一对齐）
    plot_x0_roi = margin + 30  # 左边留空给Y轴标签
    plot_x1_roi = total_w - margin

    if roi_img is not None:
        # 确保是 BGR 格式
        if len(roi_img.shape) == 2:
            roi_img = cv2.cvtColor(roi_img, cv2.COLOR_GRAY2BGR)
        roi_h, roi_w = roi_img.shape[:2]
        if roi_h > 0 and roi_w > 0:
            # 缩放到 roi_height 高度，宽度按比例
            scale = roi_height / roi_h
            new_w = int(roi_w * scale)
            plot_roi_w = plot_x1_roi - plot_x0_roi
            new_w = min(new_w, plot_roi_w)
            if new_w > 10:
                roi_resized = cv2.resize(roi_img, (new_w, roi_height))
                # 与曲线共用相同的左边界居中
                x_offset = plot_x0_roi + (plot_roi_w - new_w) // 2
                canvas[roi_y_start:roi_y_start + roi_height, x_offset:x_offset + new_w] = roi_resized
                # 边框
                cv2.rectangle(canvas, (x_offset, roi_y_start),
                              (x_offset + new_w, roi_y_start + roi_height), (180, 180, 180), 1)

    # --- 曲线区域 ---
    curve_y_start = roi_y_start + roi_height
    cv2.line(canvas, (0, curve_y_start), (total_w, curve_y_start), (200, 200, 200), 1)

    plot_x0 = plot_x0_roi  # 与 ROI 共用左边界
    plot_x1 = total_w - margin
    plot_y0 = curve_y_start + margin
    plot_y1 = curve_y_start + curve_height - margin
    plot_h = plot_y1 - plot_y0
    plot_w = plot_x1 - plot_x0

    # 绘制边框
    cv2.rectangle(canvas, (plot_x0, plot_y0), (plot_x1, plot_y1), (200, 200, 200), 1)

    # 归一化 gradient
    g_min = gradient.min()
    g_max = gradient.max()
    g_range = g_max - g_min
    if g_range < 1e-6:
        g_range = 1.0

    # 绘制零线
    zero_y = plot_y0 + int((0 - g_min) / g_range * plot_h)
    zero_y = max(plot_y0, min(plot_y1, zero_y))
    cv2.line(canvas, (plot_x0, zero_y), (plot_x1, zero_y), (180, 180, 180), 1, cv2.LINE_AA)

    # 绘制阈值线
    if threshold > 0:
        thresh_pos_y = plot_y0 + int((threshold - g_min) / g_range * plot_h)
        thresh_pos_y = max(plot_y0, min(plot_y1, thresh_pos_y))
        cv2.line(canvas, (plot_x0, thresh_pos_y), (plot_x1, thresh_pos_y), (0, 0, 200), 1, cv2.LINE_AA)

        thresh_neg_y = plot_y0 + int((-threshold - g_min) / g_range * plot_h)
        thresh_neg_y = max(plot_y0, min(plot_y1, thresh_neg_y))
        cv2.line(canvas, (plot_x0, thresh_neg_y), (plot_x1, thresh_neg_y), (0, 0, 200), 1, cv2.LINE_AA)

    # 绘制 Y 轴标签
    cv2.putText(canvas, f"{g_max:.0f}", (margin, plot_y0 + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{g_min:.0f}", (margin, plot_y1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(canvas, "0", (margin, zero_y + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (80, 80, 80), 1, cv2.LINE_AA)

    # 绘制 gradient 曲线（与采样框长度对齐）
    n = len(gradient)
    if n > 1 and plot_w > 0:
        # 使用与上方 ROI 相同的缩放比例，使曲线与 ROI 显示宽度对齐
        if roi_img is not None and roi_img.shape[0] > 0:
            roi_h = roi_img.shape[0]
            scale = roi_height / roi_h
            curve_width = min(int(n * scale), plot_w)
        else:
            curve_width = plot_w
        curve_x0 = plot_x0 + (plot_w - curve_width) // 2
        curve_x1 = curve_x0 + curve_width
        
        # 绘制采样框长度的标记线
        cv2.line(canvas, (curve_x0, plot_y1 + 2), (curve_x0, plot_y1 + 8), (100, 100, 100), 1)
        cv2.line(canvas, (curve_x1, plot_y1 + 2), (curve_x1, plot_y1 + 8), (100, 100, 100), 1)
        
        # 绘制宽度标签（纯数字，对应gradient数据点个数）
        length_text = f"{n}pts"
        text_size = cv2.getTextSize(length_text, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)[0]
        text_x = (curve_x0 + curve_x1 - text_size[0]) // 2
        cv2.putText(canvas, length_text, (text_x, plot_y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1, cv2.LINE_AA)
        
        # 绘制曲线
        points = []
        for i in range(n):
            x = curve_x0 + int(i * curve_width / (n - 1))
            y = plot_y0 + int((gradient[i] - g_min) / g_range * plot_h)
            y = max(plot_y0, min(plot_y1, y))
            points.append([x, y])
        points = np.array(points, dtype=np.int32)
        cv2.polylines(canvas, [points], False, (0, 180, 180), 1, cv2.LINE_AA)

    return canvas


















# ===========================================================================
# Model asset format (manifest v3.0)
# ===========================================================================

MANIFEST_FILENAME = "manifest.json"
REFERENCE_FILENAME = "reference.npy"
#: Portable copy of the reference image, written by the GUI so a project can be
#: moved between machines.  Also the source for rebuilding ``reference.npy`` when
#: that file is lost, since the pixels are identical.
_PORTABLE_REFERENCE_FILENAME = "reference.png"
DERIVED_FILENAME = "workflow.npz"
MANIFEST_CONTRACT_VERSION = "3.1"

#: Contracts a current reader can still open.  Kept as an explicit list rather
#: than a numeric comparison: a version is only compatible if someone has decided
#: it is, and silently accepting an arbitrary older number is how a reader ends up
#: guessing at fields it does not understand.
#:
#: 3.0 -> 3.1 added detector-based localisation (``alignment.mode == "obb"``,
#: carrying ``model_ref`` and ``nominal_size`` inside ``roi_state``).  Nothing was
#: removed or reinterpreted, so 3.0 assets load unchanged and keep their template
#: or fixed-ROI behaviour.
COMPATIBLE_MANIFEST_CONTRACT_VERSIONS = ("3.0", "3.1")


def _rebuild_reference_from_png(
    model_dir: Path, manifest: Dict[str, Any]
) -> Optional[Path]:
    """Recreate ``reference.npy`` from the portable PNG copy.

    Returns the rebuilt path, or ``None`` when there is nothing to rebuild from.
    The rebuild is deliberately strict about shape: a PNG of the wrong size is a
    different image, and accepting it would silently mis-register every taught
    tool.  The manifest records the expected shape, so this is checkable.

    The digest stored for the original ``.npy`` cannot be reused — PNG round-tripping
    is lossless for the pixel values but produces a different file encoding — so the
    manifest is updated with the digest of what was actually written.  Doing that
    here, rather than leaving a mismatch behind, keeps the asset self-consistent.
    """
    png_path = model_dir / _PORTABLE_REFERENCE_FILENAME
    if not png_path.is_file():
        return None

    import cv2

    image = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None

    expected_shape = manifest.get("reference_image", {}).get("shape")
    if expected_shape is not None:
        actual_shape = [int(image.shape[0]), int(image.shape[1])]
        if actual_shape != [int(v) for v in expected_shape]:
            raise ValueError(
                f"Cannot rebuild '{REFERENCE_FILENAME}' from "
                f"'{_PORTABLE_REFERENCE_FILENAME}': shape {actual_shape} does not "
                f"match the manifest's {list(expected_shape)}. The PNG is a "
                f"different image, so rebuilding would mis-register every tool."
            )

    reference_path = model_dir / REFERENCE_FILENAME
    np.save(str(reference_path), np.ascontiguousarray(image), allow_pickle=False)

    # Keep the recorded digest truthful about what is on disk now.
    digest = _sha256_file(reference_path)
    manifest.setdefault("files", {})[REFERENCE_FILENAME] = digest
    manifest["reference_image"]["sha256"] = digest
    try:
        (model_dir / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        # Read-only media: the rebuilt array is still usable this session even
        # though the digest could not be persisted.
        pass

    logger.warning(
        "Rebuilt %s from %s (the original was missing).",
        reference_path, png_path,
    )
    return reference_path


def _sha256_bytes(payload: bytes) -> str:
    """Hex sha256 of a byte string."""
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    """Hex sha256 of a file's contents."""
    return _sha256_bytes(Path(path).read_bytes())


def _stable_object_id(label: str) -> str:
    """Deterministic object id for a measurement label.

    Model assets use stable ids (derived from the label) rather than the
    session-scoped random ids the modelling API hands out, so that re-saving a
    model produces a byte-identical manifest.
    """
    return hashlib.sha1(label.encode("utf-8")).hexdigest()[:16]


# ===========================================================================
# MultiTargetWorkflow
# ===========================================================================




class MultiTargetWorkflow:
    """
    Multi-target measurement workflow.

    Teaching:
        wf = MultiTargetWorkflow()
        wf.teach_template(ref_img, center=(200, 300), size=(120, 180), angle_deg=15)
        wf.add_measurement("EdgePoint", "edge_top", row=10, col=60, angle=0, length1=50, length2=5)
        wf.add_measurement("EdgePoint", "edge_bot", row=110, col=60, angle=0, length1=50, length2=5)
        wf.add_measurement("TwoPointsDistance", "gap", point_a_label="edge_top", point_b_label="edge_bot")
        wf.save("project.mtwf")

    Inspection:
        wf = MultiTargetWorkflow.load("project.mtwf")
        results = wf.measure(insp_img)
        for r in results:
            print(r.summary_text())
            for label, m in r.measurements.items():
                print(f"  {label}: {m}")
        vis = wf.visualize(insp_img)
    """

    def __init__(self):
        # Alignment strategy (defaults to single-box mode)
        self._alignment: AlignmentStrategy = SingleBoxAlignment()

        # Matching parameters (may be overridden before teach_template)
        self._match_score_threshold: float = 0.5
        self._angle_range: Tuple[float, float] = (-30.0, 30.0)
        self._angle_step: float = 1.0
        self._max_matches: int = 0
        self._overlap: float = 0.3
        self._coarse_fine: bool = True
        self._coarse_angle_step: float = 5.0

        # Measurement definitions (ordered list)
        self._measurement_defs: List[Dict[str, Any]] = []

        # TemplateMatchPoint template cache: label -> TemplatePoint
        self._template_match_points: Dict[str, Any] = {}

        # Last results
        self._results: List[TargetResult] = []
        self._last_inspection_image: Optional[np.ndarray] = None

        # Debug image saving
        self._debug_dir: Optional[str] = None

        # Optional pixel->physical scale (mm/pixel) from checkerboard
        # calibration.  None (or 0) means "uncalibrated" — results stay in px.
        self._physical_scale_mm: Optional[float] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def physical_scale_mm(self) -> Optional[float]:
        """mm/pixel scale from checkerboard calibration (None = uncalibrated)."""
        return self._physical_scale_mm

    @physical_scale_mm.setter
    def physical_scale_mm(self, value: Optional[float]) -> None:
        self._physical_scale_mm = float(value) if value else None

    @property
    def alignment(self) -> AlignmentStrategy:
        """The active alignment strategy."""
        return self._alignment

    @alignment.setter
    def alignment(self, value: AlignmentStrategy):
        self._alignment = value

    @property
    def template_image(self) -> Optional[np.ndarray]:
        """The straightened template image (for display in GUI)."""
        return self._alignment.template_image

    @property
    def reference_image(self) -> Optional[np.ndarray]:
        """The stored reference image (for project save/load)."""
        return self._alignment._reference_image

    @property
    def is_taught(self) -> bool:
        """Whether a model has been taught and can be saved / executed.

        Deliberately *not* "has a template": the search-free alignment modes
        (``none``, ``fixed_roi``) are fully usable without one, so callers that
        gate on ``template_point`` wrongly reject them.  The real requirement is
        a reference image — without it nothing can be reconstructed — which is
        exactly what :meth:`save` and :meth:`_manifest` check internally.  Use
        this instead of poking private attributes from the UI or API layers.
        """
        return self._alignment._reference_image is not None

    @property
    def box_center(self) -> Tuple[float, float]:
        return self._alignment.box_center

    @property
    def box_size(self) -> Tuple[float, float]:
        return self._alignment.box_size

    @property
    def box_angle_deg(self) -> float:
        return self._alignment.box_angle_deg

    @property
    def measurement_defs(self) -> List[Dict[str, Any]]:
        return list(self._measurement_defs)

    @property
    def results(self) -> List[TargetResult]:
        return list(self._results)

    @property
    def angle_range(self) -> Tuple[float, float]:
        return self._angle_range

    @angle_range.setter
    def angle_range(self, value: Tuple[float, float]):
        self._angle_range = value

    @property
    def match_score_threshold(self) -> float:
        return self._match_score_threshold

    @match_score_threshold.setter
    def match_score_threshold(self, value: float):
        self._match_score_threshold = value

    @property
    def max_matches(self) -> int:
        return self._max_matches

    @max_matches.setter
    def max_matches(self, value: int):
        self._max_matches = value
        tp = self._alignment.template_point
        if tp is not None:
            tp.max_matches = value

    @property
    def overlap(self) -> float:
        return self._overlap

    @overlap.setter
    def overlap(self, value: float):
        self._overlap = float(value)
        tp = self._alignment.template_point
        if tp is not None:
            tp.overlap = float(value)

    @property
    def preprocessor_type(self) -> str:
        tp = self._alignment.template_point
        if tp is None:
            return "raw"
        return tp.preprocessor.name

    @property
    def debug_dir(self) -> Optional[str]:
        """Directory for saving debug images. None disables debug output."""
        return self._debug_dir

    @debug_dir.setter
    def debug_dir(self, path: Optional[str]):
        self._debug_dir = path

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------

    def _debug_save(self, filename: str, image: np.ndarray):
        """Save a debug image if debug_dir is set."""
        if not self._debug_dir:
            return
        import os
        os.makedirs(self._debug_dir, exist_ok=True)
        filepath = os.path.join(self._debug_dir, filename)
        cv2.imwrite(filepath, image)

    def _debug_save_inspection_boxes(self, inspection_image: np.ndarray):
        """Draw rotated target boxes on the inspection image and save."""
        vis = to_bgr(inspection_image)

        color_palette = [
            (0, 255, 0),     # green
            (0, 255, 255),   # yellow
            (255, 0, 255),   # magenta
            (255, 255, 0),   # cyan
            (0, 165, 255),   # orange
            (255, 0, 0),     # blue
            (128, 0, 128),   # dark magenta
            (0, 128, 128),   # dark yellow
        ]

        for target in self._results:
            color = color_palette[target.id % len(color_palette)]

            # Draw rotated box
            corners = _compute_target_box_corners(target, self._alignment.box_size)
            pts = corners[:, ::-1].astype(np.int32).reshape((-1, 1, 2))
            thickness = 2 if target.valid else 1
            cv2.polylines(vis, [pts], True, color, thickness=thickness)

            # Label
            label_text = (
                f"T#{target.id} s={_fmt_score(target.score)} "
                f"r={target.rotation_deg:.1f}° "
                f"{'OK' if target.valid else 'FAIL'}"
            )
            font_scale = 0.45
            cv2.putText(
                vis, label_text,
                (int(target.center_col) + 5, int(target.center_row) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA,
            )

        # Summary
        n_valid = sum(1 for t in self._results if t.valid)
        summary = (
            f"MultiTarget: {len(self._results)} targets, "
            f"{n_valid} valid"
        )
        cv2.putText(
            vis, summary,
            (10, vis.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )

        self._debug_save("inspection_boxes.png", vis)

    def _debug_draw_measurements_on_patch(
        self,
        patch: np.ndarray,
        raw_results: Dict[str, Any],
    ) -> np.ndarray:
        """Draw measurement tool ROIs and detected results on a patch copy.

        Uses OpenCV drawing to overlay:
        - Tool ROIs in light blue (where each tool is looking)
        - Valid detections in green
        - Invalid detections in red
        - Composed measurement connecting lines in yellow

        Returns:
            BGR image with overlays drawn.
        """
        vis = to_bgr(patch)

        h, w = vis.shape[:2]

        # Colors
        ROI_COLOR = (255, 180, 80)       # light blue (BGR)
        VALID_COLOR = (0, 255, 0)        # green
        INVALID_COLOR = (0, 0, 255)      # red
        COMPOSED_COLOR = (0, 255, 255)   # yellow
        TICK_COLOR = (180, 180, 180)     # gray

        # --- Pass 1: draw each measurement tool's ROI ---
        for d in self._measurement_defs:
            obj_type = d["object_type"]
            label = d["label"]
            params = d["params"]

            result = raw_results.get(label)
            is_valid = (
                result.valid
                if (result is not None and hasattr(result, "valid"))
                else False
            )

            if obj_type in ("EdgePoint", "EdgePair"):
                self._debug_draw_edge_roi(vis, params, is_valid)

            elif obj_type == "FitLine":
                self._debug_draw_fit_line_roi(vis, params, is_valid)

            elif obj_type == "FitCircle":
                self._debug_draw_fit_circle_roi(vis, params, is_valid)

            elif obj_type == "TemplateMatchPoint":
                self._debug_draw_tmpl_match_roi(vis, params, is_valid)

        # --- Pass 2: draw measurement results ---
        from measure.measure_workflow import CircleResult, LineResult, PointResult

        for label, result in raw_results.items():
            if label == "_error" or not hasattr(result, "valid"):
                continue

            color = VALID_COLOR if result.valid else INVALID_COLOR

            if isinstance(result, PointResult) and result.valid:
                pt = (int(round(result.col)), int(round(result.row)))
                cv2.drawMarker(
                    vis, pt, color,
                    markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2,
                )
                cv2.putText(
                    vis, label, (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
                )

            elif isinstance(result, LineResult) and result.valid:
                pt1 = (int(round(result.start_col)), int(round(result.start_row)))
                pt2 = (int(round(result.end_col)), int(round(result.end_row)))
                cv2.line(vis, pt1, pt2, color, thickness=2)
                mid = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
                cv2.putText(
                    vis, label, (mid[0] + 5, mid[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
                )

            elif isinstance(result, CircleResult) and result.valid:
                ct = (int(round(result.center_col)), int(round(result.center_row)))
                cv2.circle(vis, ct, int(round(result.radius)), color, thickness=2)
                cv2.putText(
                    vis, label, (ct[0] + 5, ct[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
                )
                # 绘制最长半径和最短半径线
                meta = getattr(result, "meta", {})
                max_radius_point = meta.get("max_radius_point")
                min_radius_point = meta.get("min_radius_point")
                max_radius = meta.get("max_radius", 0)
                min_radius = meta.get("min_radius", 0)
                if max_radius_point:
                    max_pt = (int(round(max_radius_point[0])), int(round(max_radius_point[1])))
                    cv2.line(vis, ct, max_pt, (0, 0, 255), 2, cv2.LINE_AA)  # 红色
                    cv2.circle(vis, max_pt, 4, (0, 0, 255), -1)
                    # 显示最长半径值
                    max_label = f"Rmax={max_radius:.1f}"
                    max_label_pos = ((ct[0] + max_pt[0]) // 2, (ct[1] + max_pt[1]) // 2 - 10)
                    cv2.putText(vis, max_label, max_label_pos,
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
                if min_radius_point:
                    min_pt = (int(round(min_radius_point[0])), int(round(min_radius_point[1])))
                    cv2.line(vis, ct, min_pt, (255, 0, 0), 2, cv2.LINE_AA)  # 蓝色
                    cv2.circle(vis, min_pt, 4, (255, 0, 0), -1)
                    # 显示最短半径值
                    min_label = f"Rmin={min_radius:.1f}"
                    min_label_pos = ((ct[0] + min_pt[0]) // 2, (ct[1] + min_pt[1]) // 2 + 15)
                    cv2.putText(vis, min_label, min_label_pos,
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1, cv2.LINE_AA)
                # 显示椭圆度
                ellipticity = meta.get("ellipticity", 0)
                if ellipticity > 0:
                    ell_label = f"Ellipticity={ellipticity:.1f}"
                    cv2.putText(vis, ell_label, (ct[0] + 5, ct[1] + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

        # --- Pass 3: draw composed measurement connections ---
        for d in self._measurement_defs:
            obj_type = d["object_type"]
            params = d["params"]

            if obj_type in ("TwoPointsDistance", "TwoPointsLine"):
                p1 = raw_results.get(params.get("point_a_label", ""))
                p2 = raw_results.get(params.get("point_b_label", ""))
                if p1 and p2 and p1.valid and p2.valid:
                    if not (hasattr(p1, "col") and hasattr(p1, "row")
                            and hasattr(p2, "col") and hasattr(p2, "row")):
                        continue
                    pt1 = (int(p1.col), int(p1.row))
                    pt2 = (int(p2.col), int(p2.row))
                    cv2.line(vis, pt1, pt2, COMPOSED_COLOR, thickness=2)

            elif obj_type == "PointLineDistance":
                pt = raw_results.get(params.get("point_label", ""))
                line = raw_results.get(params.get("line_label", ""))
                if (pt and line and pt.valid and line.valid
                        and hasattr(pt, "col") and hasattr(pt, "row")
                        and hasattr(line, "a") and hasattr(line, "c")):
                    a, b, c = line.a, line.b, line.c
                    denom = a * a + b * b
                    if denom > EPS:
                        proj_col = (b * b * pt.col - a * b * pt.row - a * c) / denom
                        proj_row = (-a * b * pt.col + a * a * pt.row - b * c) / denom
                        p1 = (int(pt.col), int(pt.row))
                        p2 = (int(proj_col), int(proj_row))
                        cv2.line(vis, p1, p2, COMPOSED_COLOR, thickness=1,
                                 lineType=cv2.LINE_AA)

            elif obj_type == "TwoLinesDistance":
                # Draw what the number means: both endpoints of the measured
                # (shorter) segment dropped onto the reference segment's line.
                # ``meta["reference"]`` is the engine's own choice, so the
                # drawing cannot disagree with the value.
                measured = raw_results.get(d["label"])
                l1 = raw_results.get(params.get("line_a_label", ""))
                l2 = raw_results.get(params.get("line_b_label", ""))
                if (measured is not None and getattr(measured, "valid", False)
                        and l1 and l2 and l1.valid and l2.valid
                        and hasattr(l1, "start_row") and hasattr(l2, "start_row")):
                    reference_is_a = (
                        getattr(measured, "meta", {}).get("reference", "line_a")
                        == "line_a")
                    reference, other = (l1, l2) if reference_is_a else (l2, l1)
                    a, b, c = reference.a, reference.b, reference.c
                    for row, col in ((other.start_row, other.start_col),
                                     (other.end_row, other.end_col)):
                        offset = a * col + b * row + c
                        foot = (col - a * offset, row - b * offset)
                        cv2.line(
                            vis,
                            (int(round(col)), int(round(row))),
                            (int(round(foot[0])), int(round(foot[1]))),
                            COMPOSED_COLOR, thickness=1, lineType=cv2.LINE_AA,
                        )

        # Legend
        cv2.putText(
            vis, "Green=Valid  Red=Invalid  Blue=ROI  Yellow=Composed",
            (5, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1,
            cv2.LINE_AA,
        )

        return vis

    def _save_profile_debug_images(
        self,
        target_index: int,
        patch: np.ndarray,
        measurement_objects: Dict[str, Any],
    ) -> None:
        """为每条 EdgePoint/EdgePair 保存独立的 profile 调试图。"""
        if not self._debug_dir:
            return

        patch_gray = patch if len(patch.shape) == 2 else cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

        for d in self._measurement_defs:
            obj_type = d["object_type"]
            label = d["label"]
            if obj_type not in ("EdgePoint", "EdgePair"):
                continue

            obj = measurement_objects.get(label)
            if obj is None:
                continue
            measure = getattr(obj, "_cached_measure", None)
            if measure is None or measure.last_gradient is None:
                continue

            # 提取摆正的 ROI
            roi_img = None
            try:
                roi_img = measure.extract_roi(patch_gray)
                if len(roi_img.shape) == 2:
                    roi_img = cv2.cvtColor(roi_img, cv2.COLOR_GRAY2BGR)
            except Exception:
                pass

            # 生成上下拼接图
            profile_img = _build_profile_image(
                roi_img, measure.last_gradient, measure.last_threshold,
                label, obj_type,
            )

            # 保存
            self._debug_save(
                f"target_{target_index + 1:02d}_profile_{label}.png",
                profile_img,
            )


    # --- Per-type ROI drawing helpers ---

    @staticmethod
    def _debug_draw_edge_roi(vis: np.ndarray, params: dict, is_valid: bool):
        """Draw caliper ROI rectangle and direction arrow."""
        color = (0, 255, 0) if is_valid else (0, 0, 255)
        roi_color = (255, 180, 80)

        row, col = params["row"], params["col"]
        angle = params["angle"]          # radians
        length1 = params["length1"]      # half-length along probe direction
        length2 = params["length2"]      # half-width perpendicular

        # Direction vector (matching measure1D convention: 0=right, pi/2=down)
        dr = np.sin(angle)
        dc = np.cos(angle)
        # Perpendicular direction (rotate 90 degrees counterclockwise)
        pr = -dc
        pc = dr

        corners = np.array([
            [row - dr * length1 - pr * length2, col - dc * length1 - pc * length2],
            [row - dr * length1 + pr * length2, col - dc * length1 + pc * length2],
            [row + dr * length1 + pr * length2, col + dc * length1 + pc * length2],
            [row + dr * length1 - pr * length2, col + dc * length1 - pc * length2],
        ], dtype=np.float64)
        pts = corners[:, ::-1].reshape((-1, 1, 2)).astype(np.int32)
        cv2.polylines(vis, [pts], True, roi_color, thickness=1)

        # Direction arrow from center
        pt_start = (int(col), int(row))
        pt_end = (int(col + dc * length1 * 0.7), int(row + dr * length1 * 0.7))
        cv2.arrowedLine(vis, pt_start, pt_end, roi_color, thickness=1, tipLength=0.2)

    @staticmethod
    def _debug_draw_fit_line_roi(vis: np.ndarray, params: dict, is_valid: bool):
        """Draw fit line ROI with perpendicular measurement ticks."""
        color = (0, 255, 0) if is_valid else (0, 0, 255)
        roi_color = (255, 180, 80)
        tick_color = (180, 180, 180)

        start = params["start"]
        end = params["end"]
        pt1 = (int(start[1]), int(start[0]))
        pt2 = (int(end[1]), int(end[0]))

        # Dashed main line
        num_segments = 20
        for i in range(0, num_segments, 2):
            t1 = i / num_segments
            t2 = min((i + 1) / num_segments, 1.0)
            s1 = (int(start[1] + t1 * (end[1] - start[1])),
                  int(start[0] + t1 * (end[0] - start[0])))
            s2 = (int(start[1] + t2 * (end[1] - start[1])),
                  int(start[0] + t2 * (end[0] - start[0])))
            cv2.line(vis, s1, s2, roi_color, thickness=1)

        # Endpoint dots
        cv2.circle(vis, pt1, 3, roi_color, -1)
        cv2.circle(vis, pt2, 3, roi_color, -1)

        # Perpendicular measurement ticks
        num_measures = params.get("num_measures", 10)
        measure_length2 = params.get("measure_length2", 25.0)
        dr = end[0] - start[0]
        dc = end[1] - start[1]
        line_len = np.sqrt(dr**2 + dc**2)
        if line_len > EPS:
            for i in range(num_measures):
                t = (i + 0.5) / num_measures
                mr = start[0] + t * dr
                mc = start[1] + t * dc
                pdr = -dc / line_len * measure_length2
                pdc = dr / line_len * measure_length2
                t1 = (int(mc - pdc), int(mr - pdr))
                t2 = (int(mc + pdc), int(mr + pdr))
                cv2.line(vis, t1, t2, tick_color, thickness=1)

    @staticmethod
    def _debug_draw_fit_circle_roi(vis: np.ndarray, params: dict, is_valid: bool):
        """Draw fit circle ROI (center cross + expected radius circle)."""
        color = (0, 255, 0) if is_valid else (0, 0, 255)
        roi_color = (255, 180, 80)

        center = params["center"]
        radius = params.get("radius", 50.0)
        ct = (int(center[1]), int(center[0]))

        # Expected radius circle
        cv2.circle(vis, ct, int(radius), roi_color, thickness=1)
        # Center crosshair
        cv2.drawMarker(
            vis, ct, roi_color,
            markerType=cv2.MARKER_CROSS, markerSize=12, thickness=1,
        )

    @staticmethod
    def _debug_draw_tmpl_match_roi(vis: np.ndarray, params: dict, is_valid: bool):
        """Draw template-matching point ROI (bounding box + crosshair)."""
        color = (0, 255, 0) if is_valid else (0, 0, 255)
        roi_color = (255, 180, 80)

        row, col = params["row"], params["col"]
        size = params.get("template_size", 40)
        half = size // 2

        pt1 = (int(col - half), int(row - half))
        pt2 = (int(col + half), int(row + half))
        cv2.rectangle(vis, pt1, pt2, roi_color, thickness=1)
        cv2.drawMarker(
            vis, (int(col), int(row)), roi_color,
            markerType=cv2.MARKER_CROSS, markerSize=8, thickness=1,
        )

    # ------------------------------------------------------------------
    # Teaching
    # ------------------------------------------------------------------

    def teach_without_search(
        self,
        reference_image: np.ndarray,
        center: Tuple[float, float],
        size: Tuple[float, float],
        angle_deg: float = 0.0,
    ) -> None:
        """Teach a model that performs no template search.

        Public entry point for the ``none`` and ``fixed_roi`` alignment modes:
        stage 1 is skipped, so there are no matching parameters to tune and no
        template to build.  The ROI geometry is still recorded because it defines
        the measurement frame and drives visualisation.

        Args:
            reference_image: The reference (teaching) image.
            center: ``(row, col)`` of the fixed ROI; ignored by ``none`` mode.
            size: ``(height, width)`` of the fixed ROI.
            angle_deg: ROI rotation in degrees.
        """
        strategy = self._alignment
        if not isinstance(strategy, (NoneAlignment, FixedRoiAlignment)):
            raise RuntimeError(
                f"Alignment mode '{strategy.mode_name}' requires a template "
                f"search; use teach_template() instead."
            )
        strategy.teach(reference_image, center, size, angle_deg)
        self._after_teach()

    def _teach_without_search(
        self,
        reference_image: np.ndarray,
        alignment: Dict[str, Any],
    ) -> None:
        """Restore a search-free model from its manifest ``alignment`` block."""
        self.teach_without_search(
            reference_image,
            center=tuple(alignment["box_center"]),
            size=tuple(alignment["box_size"]),
            angle_deg=float(alignment["box_angle_deg"]),
        )

    def _teach_obb(
        self,
        reference_image: np.ndarray,
        alignment: Dict[str, Any],
    ) -> None:
        """Restore a detector-backed model from its manifest ``alignment`` block.

        The strategy was already rebuilt by ``strategy_from_roi_state``, so this
        only re-establishes the reference image and the shared caches.  Detection
        is deliberately *not* re-run: it would need a live detector (an injected
        capability, absent at load time) and would re-derive a nominal patch size
        from whatever the model happened to report today instead of honouring the
        frame the tools were taught in.
        """
        stored = self._alignment
        stored._reference_image = np.asarray(reference_image).copy()
        stored._template_image = stored._reference_image
        self._after_teach()

    def _after_teach(self) -> None:
        """Refresh the workflow-level caches shared by every teach path."""
        # Convenience: keep local references to frequently-accessed items
        self._template_image_legacy = self._alignment.template_image
        self._box_center_legacy = self._alignment.box_center
        self._box_size_legacy = self._alignment.box_size
        self._box_angle_deg_legacy = self._alignment.box_angle_deg
        # Build TemplateMatchPoint instances from the template image
        self._build_template_match_points()

    def teach_template(
        self,
        reference_image: np.ndarray,
        center: Tuple[float, float],
        size: Tuple[float, float],
        angle_deg: float,
        preprocessor: Optional[Preprocessor] = None,
        match_score_threshold: float = 0.5,
        angle_range: Tuple[float, float] = (-30.0, 30.0),
        angle_step: float = 1.0,
        max_matches: int = 0,
        overlap: float = 0.3,
        coarse_fine: bool = True,
        coarse_angle_step: float = 5.0,
        decimate_exponent: int = 0,
        coarse_template_side: int = 128,
        metric: str = "use_polarity",
        min_verify_level: int = 0,
        algorithm: str = "ncc",
        min_contrast: float = 0.0,
    ):
        """
        Define the template from a rotated bounding box on the reference image.

        Args:
            reference_image: Grayscale reference image.
            center: (row, col) center of the rotated box.
            size: (height, width) of the box (in unrotated space).
            angle_deg: Rotation angle of the box in degrees.
            preprocessor: Preprocessor for template matching (default RawPreprocessor).
            match_score_threshold: Minimum NCC score for valid match.
            angle_range: (min, max) search range in degrees.
            angle_step: Step size for fine angle search.
            max_matches: Max matches to return (0 = unlimited).
            overlap: Maximum allowed IoU overlap in [0, 1] for NMS.
                     0 = no overlap at all (default 0.3).
            coarse_fine: Use two-stage coarse-to-fine search.
            coarse_angle_step: Step size for coarse angle search.
            decimate_exponent: Pyramid decimation level (0=disabled).
            coarse_template_side: Max template side length after decimation.
            metric: Halcon Metric policy: ``use_polarity`` requires the part to
                keep its contrast, ``ignore_global_polarity`` also accepts a
                globally inverted one.
        """
        self._alignment.teach(
            reference_image, center, size, angle_deg,
            preprocessor=preprocessor,
            match_score_threshold=match_score_threshold,
            angle_range=angle_range, angle_step=angle_step,
            max_matches=max_matches, overlap=overlap,
            coarse_fine=coarse_fine, coarse_angle_step=coarse_angle_step,
            decimate_exponent=decimate_exponent,
            coarse_template_side=coarse_template_side,
            metric=metric,
            min_verify_level=min_verify_level,
            algorithm=algorithm,
            min_contrast=min_contrast,
        )

        # Keep the workflow-level matching cache in sync with what was taught.
        # Without this the public match_score_threshold / angle_range / ...
        # properties keep reporting stale defaults after a re-teach.
        self._match_score_threshold = float(match_score_threshold)
        self._angle_range = tuple(angle_range)
        self._angle_step = float(angle_step)
        self._max_matches = int(max_matches)
        self._overlap = float(overlap)
        self._coarse_fine = bool(coarse_fine)
        self._coarse_angle_step = float(coarse_angle_step)

        self._after_teach()

    def _build_template_match_points(self):
        """Create TemplatePoint instances for all TemplateMatchPoint definitions.

        Must be called after teach_template() when alignment.template_image is available.
        Uses the straightened template image as the reference for cropping.
        """
        preproc_map = {
            "raw": RawPreprocessor(),
            "canny": CannyPreprocessor(50.0, 150.0),
            "sobel": SobelPreprocessor(3),
            "clahe": CLAHEPreprocessor(2.0),
            "threshold": ThresholdPreprocessor(128.0),
        }

        self._template_match_points.clear()
        for d in self._measurement_defs:
            if d["object_type"] == "TemplateMatchPoint":
                label = d["label"]
                params = d["params"]
                preprocessor = preproc_map.get(
                    params.get("preprocessor_type", "raw"), RawPreprocessor()
                )
                angle_range_half = float(params.get("angle_range_half", 15.0))
                _pd_raw = params.get("decimate_exponent", 0)
                _pd_map = {"禁用": 0, "2x": 1, "4x": 2, "8x": 3}
                if isinstance(_pd_raw, str):
                    # 兼容 "2x"/"4x"/"8x" 字符串和 "禁用" 中文
                    decimate_exponent = _pd_map.get(_pd_raw, 0)
                else:
                    try:
                        decimate_exponent = int(_pd_raw)
                    except (ValueError, TypeError):
                        decimate_exponent = 0
                # When pyramid is enabled, compute max_template_size to enforce
                # downsampling: target scaled template side length ~ 200px
                _pms = int(params.get("coarse_template_side", 128))
                if decimate_exponent > 0:
                    _ts = int(params.get("template_size", 40))
                    _pms = min(_pms, max(_ts // 2, 80))
                tp = TemplatePoint(
                    self._alignment.template_image,
                    click_row=float(params["row"]),
                    click_col=float(params["col"]),
                    template_size=int(params.get("template_size", 40)),
                    preprocessor=preprocessor,
                    match_score_threshold=float(
                        params.get("match_score_threshold", 0.5)
                    ),
                    use_subpixel=bool(params.get("use_subpixel", True)),
                    rotation_invariant=(angle_range_half > 0),
                    angle_range=(-angle_range_half, angle_range_half),
                    angle_step=float(params.get("angle_step", 1.0)),
                    multi_target=False,
                    decimate_exponent=decimate_exponent,
                    coarse_template_side=_pms,
                    # The tool's own matcher settings. Without these the tool
                    # silently ran correlation with strict polarity no matter
                    # what the dialog showed.
                    algorithm=str(params.get("algorithm", "ncc")),
                    metric=str(params.get("metric", "use_polarity")),
                    min_verify_level=max(0, int(params.get("min_verify_level", 0))),
                )
                self._template_match_points[label] = tp

    def add_measurement(self, object_type: str, label: str, **params):
        """
        Add a measurement definition.

        Args:
            object_type: One of 'EdgePoint', 'EdgePair', 'FitLine', 'FitCircle',
                        'TwoPointsLine', 'TwoPointsDistance', 'PointLineDistance',
                        'TwoLinesAngle', 'PointCircleDistance'.
            label: Unique label for this measurement.
            **params: Parameters for the measurement object constructor.
                     Coordinates should be in the **straightened template** space.
        """
        if object_type not in _OBJECT_FACTORIES:
            raise ValueError(
                f"Unknown object_type: {object_type}. "
                f"Known types: {list(_OBJECT_FACTORIES.keys())}"
            )

        # Validate params completeness
        _, expected_keys = _OBJECT_FACTORIES[object_type]
        for key in expected_keys:
            if key not in params and key not in _get_defaults(object_type):
                raise ValueError(
                    f"Missing required parameter '{key}' for {object_type}"
                )

        # Merge defaults
        full_params = _get_defaults(object_type).copy()
        full_params.update(params)

        # A composed tool resolves its inputs by label while the target is being
        # measured, in declaration order.  A label that is not defined yet used to
        # produce an invalid result with no error at all -- the tool looked
        # configured and just measured nothing.  Reject the declaration instead.
        spec = get_spec(object_type)
        if spec.is_composed:
            available = _resolvable_labels(self._measurement_defs)
            for name, expected in spec.deps:
                target = full_params.get(name)
                if target is None:
                    continue
                actual = available.get(target)
                if actual is None:
                    raise ValueError(
                        f"Dependency '{target}' (key={name}) is not defined yet for "
                        f"{object_type} '{label}'. Add the measurement it names "
                        f"first. Available: {sorted(available)}"
                    )
                if not accepts_result_type(expected, actual):
                    raise ValueError(
                        f"Dependency '{target}' (key={name}) produces '{actual}' but "
                        f"{object_type} requires '{expected}'"
                    )

        self._measurement_defs.append({
            "object_type": object_type,
            "label": label,
            "params": full_params,
        })

        # If adding a TemplateMatchPoint and template image is available,
        # immediately build its TemplatePoint instance.
        if object_type == "TemplateMatchPoint" and self._alignment.template_image is not None:
            self._build_template_match_points()

        return self

    def remove_measurement(self, label: str):
        """Remove a measurement definition and every composed tool fed by it.

        A composed tool may feed another composed tool, so the cascade keeps going
        until nothing references a removed label.  A single pass would leave a
        dangling reference behind, which measures nothing without ever failing.
        """
        self._measurement_defs = [
            d for d in self._measurement_defs if d["label"] != label
        ]
        # Also remove cached TemplateMatchPoint
        self._template_match_points.pop(label, None)
        pending = [label]
        while pending:
            current = pending.pop(0)
            dependents = [
                d["label"] for d in self._measurement_defs
                if _references_label(d, current)
            ]
            if not dependents:
                continue
            self._measurement_defs = [
                d for d in self._measurement_defs if d["label"] not in dependents
            ]
            for name in dependents:
                self._template_match_points.pop(name, None)
                pending.append(name)

    def update_measurement(self, label: str, **params):
        """Update a measurement definition's params by label.

        Merges the given params into the existing definition, then rebuilds
        cached TemplateMatchPoint instances if needed.  Retargeting a composed
        tool is checked like a declaration: pointing it at a tool that executes
        later would silently measure nothing.

        Raises:
            ValueError: When the new params introduce a dependency that executes
                after this tool.
        """
        for d in self._measurement_defs:
            if d["label"] == label:
                previous = dict(d["params"])
                broken_before = len(_unresolved_dependencies(self._measurement_defs))
                d["params"].update(params)
                if len(_unresolved_dependencies(self._measurement_defs)) > broken_before:
                    d["params"] = previous
                    raise ValueError(
                        f"Updating '{label}' would make it depend on a tool that "
                        f"executes later; dependencies must run first."
                    )
                break
        # Rebuild cached TemplateMatchPoint if the updated tool is one
        if self._alignment.template_image is not None:
            self._build_template_match_points()

    def clear_measurements(self):
        """Remove all measurement definitions."""
        self._measurement_defs = []
        self._template_match_points.clear()

    def move_measurement_up(self, label: str):
        """Move a measurement up in the execution order.

        Raises:
            ValueError: When the move would put a composed tool before one of its
                inputs.  Execution follows this order, so crossing a dependency
                would silently turn that tool into an invalid result.
        """
        for i, d in enumerate(self._measurement_defs):
            if d["label"] == label and i > 0:
                self._swap_or_raise(i, i - 1, "up")
                break

    def move_measurement_down(self, label: str):
        """Move a measurement down in the execution order.

        Raises:
            ValueError: When the move would put a composed tool before one of its
                inputs.
        """
        for i, d in enumerate(self._measurement_defs):
            if d["label"] == label and i < len(self._measurement_defs) - 1:
                self._swap_or_raise(i, i + 1, "down")
                break

    def _swap_or_raise(self, i: int, j: int, direction: str) -> None:
        """Swap two definitions, keeping every composed tool after its inputs.

        Args:
            i: Index of the definition being moved.
            j: Index it is moving to.
            direction: ``"up"`` or ``"down"``, for the error message.

        Raises:
            ValueError: When the swap introduces a dependency that executes later.
        """
        defs = self._measurement_defs
        broken_before = len(_unresolved_dependencies(defs))
        defs[i], defs[j] = defs[j], defs[i]
        if len(_unresolved_dependencies(defs)) > broken_before:
            defs[i], defs[j] = defs[j], defs[i]
            raise ValueError(
                f"Moving '{defs[i]['label']}' {direction} would place it before one "
                f"of its inputs; dependencies must execute first."
            )

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def measure(self, inspection_image: np.ndarray) -> List[TargetResult]:
        """
        Execute multi-target measurement on an inspection image.

        Steps:
        1. Multi-target template matching
        2. For each match: crop+straighten, run measurements, map results back

        Args:
            inspection_image: Grayscale inspection image.

        Returns:
            List of TargetResult, one per detected target.
        """
        self._last_inspection_image = inspection_image.copy()
        self._results = []

        # Stage 1 is pluggable, and "no stage 1" is a legitimate choice.
        # Strategies without a template (``none``, ``fixed_roi``) synthesise one
        # pseudo-match so the rest of the pipeline — per-target measurement,
        # coordinate mapping, debug capture — stays on a single path instead of
        # branching.  The score is 1.0 because there was nothing to score.
        t0 = time.perf_counter()
        self._timer_match = t0
        if hasattr(self._alignment, "detect"):
            # Detector-backed stage 1 (OBB).  `detect()` returns the same match
            # dicts the template matcher produces, so everything downstream —
            # per-target measurement, coordinate mapping, debug capture — stays
            # on one path.  It also carries `box_size`, because unlike a template
            # each instance has its own extent.
            if self._debug_dir and self._alignment.template_image is not None:
                self._debug_save("reference.png", self._alignment.template_image)
            matches = self._alignment.detect(inspection_image)
            if not matches:
                logger.info("ObbAlignment detected no targets")
                return []
        elif self._alignment.template_point is None:
            centre_row, centre_col = self._alignment.box_center
            height, width = self._alignment.box_size
            if height <= 0 or width <= 0:
                raise RuntimeError(
                    "No template defined and no ROI taught. Call teach_template() "
                    "first, or use an alignment mode that stores a fixed ROI."
                )
            # Score is None, not 1.0. Nothing was searched, so there is no
            # correlation value to report; claiming a perfect match made every
            # image look located (a blank frame scored exactly like the
            # reference) and let any downstream threshold pass silently.
            # None is honest *and* JSON-safe, unlike NaN which breaks
            # json.dumps(allow_nan=False) on every API response.
            matches = [{
                "matched_row": centre_row,
                "matched_col": centre_col,
                "match_score": None,
                "best_rotation_deg": 0.0,
                "best_scale": 1.0,
                "valid": True,
            }]
        else:
            # Debug: save template image used for matching
            if self._debug_dir and self._alignment.template_image is not None:
                self._debug_save("template.png", self._alignment.template_image)

            # Step 1: Multi-target matching
            match_result = self._alignment.template_point.measure(inspection_image)
            matches = match_result.get("matches", [])

            if not matches:
                # Try single-target result
                if match_result.get("valid", False):
                    matches = [match_result]
                else:
                    return []

        # Step 2: Process each match
        t_match_end = time.perf_counter()
        logger.info("[TIMING] MultiTargetWorkflow.measure: template_matching=%+.1fms  n_matches=%d",
                     (t_match_end - t0) * 1000, len(matches))
        for i, m in enumerate(matches):
            target_result = self._measure_one_target(inspection_image, m, i)
            self._results.append(target_result)
        logger.info("[TIMING] MultiTargetWorkflow.measure: per_target_done=%+.1fms  target=%d",
                     (time.perf_counter() - t_match_end) * 1000, i)

        # Debug: save inspection image with all matched target boxes
        if self._debug_dir:
            self._debug_save_inspection_boxes(inspection_image)

        return self._results

    def _absolute_rotation(self, reported_rotation: float) -> float:
        """Convert a locator's reported rotation into an absolute orientation.

        The conversion belongs to the strategy, not to this engine, because the
        two locator families encode "rotation from the taught pose" with opposite
        signs (see :meth:`AlignmentStrategy.absolute_rotation`): a template
        matcher reports ``absolute - taught`` while a detector reports
        ``taught - absolute``.  One shared expression here therefore had to be
        wrong for one of them, and it was: template models reported the negated
        deviation — right at the taught pose, and drifting to *twice* the
        deviation as soon as the part actually rotated.

        Delegating also keeps future locators honest: a new strategy either
        inherits the documented convention or overrides it deliberately.
        """
        return float(self._alignment.absolute_rotation(float(reported_rotation)))

    def _measure_one_target(
        self,
        inspection_image: np.ndarray,
        match: Dict[str, Any],
        index: int,
    ) -> TargetResult:
        """Run all measurements on a single matched target.

        Rather than using MeasurementWorkflow (which requires localization
        calibration and complex dependency resolution), we directly:
        1. Create and run each measurement object on the straightened patch
        2. Compute composed measurements from the collected results
        3. Map point results back to inspection image coordinates
        """
        matched_row = match["matched_row"]
        matched_col = match["matched_col"]
        match_score = match.get("match_score", 0.0)
        rotation_deg = match.get("best_rotation_deg", 0.0)
        scale = match.get("best_scale", 1.0)
        valid_match = match.get("valid", True)
        # Detector-based locators report an extent per instance; template
        # matches do not and fall back to the strategy's taught box.
        box_size = match.get("box_size")

        if not valid_match:
            # Even for invalid matches, store the absolute rotation for correct
            # box drawing in debug visualizations.
            absolute_rotation = self._absolute_rotation(rotation_deg)
            return TargetResult(
                id=index + 1,
                score=match_score,
                rotation_deg=absolute_rotation,
                scale=scale,
                center_row=matched_row,
                center_col=matched_col,
                valid=False,
                meta={"reason": "match below threshold"},
            )

        # Delegate alignment to the strategy (handles both rigid and
        # affine-refined alignment modes transparently).
        align_result = self._alignment.align(
            inspection_image, matched_row, matched_col, rotation_deg,
            box_size=box_size,
        )
        patch = align_result.patch
        M_inv = align_result.M_inv  # 2x3 affine matrix
        t_align = time.perf_counter()

        # Debug: save straightened patch
        self._debug_save(f"target_{index + 1:02d}_patch.png", patch)

        # Run measurements directly on the straightened patch
        raw_results: Dict[str, Any] = {}  # label -> GeometricResult
        measurement_objects: Dict[str, Any] = {}  # label -> MeasureObject (for debug profile)
        all_valid = True
        t_meas_start = time.perf_counter()

        for d in self._measurement_defs:
            obj_type = d["object_type"]
            label = d["label"]
            params = d["params"]
            try:

                if obj_type in ("EdgePoint", "EdgePair", "FitLine", "FitCircle"):
                    # Primitive: create object and measure on patch
                    factory, _ = _OBJECT_FACTORIES[obj_type]
                    obj = factory(label, **params)
                    result = obj.measure(patch)
                    measurement_objects[label] = obj

                    if obj_type == "EdgePair" and result.valid:
                        # Store two virtual endpoints instead of center
                        pa = obj.point_a
                        pb = obj.point_b
                        raw_results[label + "_A"] = pa
                        raw_results[label + "_B"] = pb
                        measurement_objects[label + "_A"] = _VirtualPoint(label + "_A", pa)
                        measurement_objects[label + "_B"] = _VirtualPoint(label + "_B", pb)
                    else:
                        raw_results[label] = result
                        if not result.valid:
                            all_valid = False

                elif obj_type == "TemplateMatchPoint":
                    # Template-matching point: use pre-built TemplatePoint
                    tp = self._template_match_points.get(label)
                    if tp is not None:
                        match_result = tp.measure(patch)
                        from measure.measure_workflow import PointResult
                        result = PointResult(
                            label=label,
                            row=match_result["matched_row"],
                            col=match_result["matched_col"],
                            valid=match_result["valid"],
                            meta={
                                "match_score": match_result["match_score"],
                                "dx": match_result["dx"],
                                "dy": match_result["dy"],
                                "teach_row": params["row"],
                                "teach_col": params["col"],
                                "best_rotation_deg": match_result.get(
                                    "best_rotation_deg", 0.0
                                ),
                            },
                        )
                    else:
                        result = PointResult(
                            label=label,
                            row=params["row"],
                            col=params["col"],
                            valid=False,
                            meta={"reason": "TemplateMatchPoint not taught"},
                        )
                    raw_results[label] = result
                    if not result.valid:
                        all_valid = False

                elif obj_type == "TwoPointsLine":
                    from measure.measure_workflow import LineResult
                    p1 = raw_results.get(params["point_a_label"])
                    p2 = raw_results.get(params["point_b_label"])
                    if p1 and p2 and p1.valid and p2.valid:
                        shared = line_through_points(
                            observed(_ENGINE_SPACE, (p1.col, p1.row)),
                            observed(_ENGINE_SPACE, (p2.col, p2.row)))
                    else:
                        shared = None
                    if shared is not None and shared.valid:
                        value = shared.value
                        length = float(np.hypot(value.end[0] - value.start[0],
                                                value.end[1] - value.start[1]))
                        result = LineResult(
                            label=label, a=value.coefficients[0],
                            b=value.coefficients[1], c=value.coefficients[2],
                            start_row=value.start[1], start_col=value.start[0],
                            end_row=value.end[1], end_col=value.end[0], valid=True,
                            meta={"point_a_label": params["point_a_label"],
                                  "point_b_label": params["point_b_label"],
                                  "length": length})
                    else:
                        result = LineResult(label=label, valid=False,
                                            meta={"reason": getattr(shared, "reason", None)
                                                  or "input points invalid"})
                    raw_results[label] = result

                elif obj_type == "TwoPointsDistance":
                    from measure.measure_workflow import DistanceResult
                    p1 = raw_results.get(params["point_a_label"])
                    p2 = raw_results.get(params["point_b_label"])
                    if p1 and p2 and p1.valid and p2.valid:
                        shared = point_distance(
                            observed(_ENGINE_SPACE, (p1.col, p1.row)),
                            observed(_ENGINE_SPACE, (p2.col, p2.row)))
                    else:
                        shared = None
                    result = DistanceResult(
                        label=label,
                        value=float(shared.value) if shared and shared.valid else 0.0,
                        valid=bool(shared and shared.valid))
                    raw_results[label] = result

                elif obj_type == "PointLineDistance":
                    from measure.measure_workflow import DistanceResult
                    pt = raw_results.get(params["point_label"])
                    line = raw_results.get(params["line_label"])
                    shared = None
                    if (pt and line and pt.valid and line.valid and
                            hasattr(line, "a") and hasattr(line, "b") and hasattr(line, "c")):
                        try:
                            shared = point_line_distance(
                                observed(_ENGINE_SPACE, (pt.col, pt.row)),
                                observed(_ENGINE_SPACE,
                                         LineValue((line.a, line.b, line.c))))
                        except ComputationContractError:
                            shared = None
                    result = DistanceResult(
                        label=label,
                        value=float(shared.value) if shared and shared.valid else 0.0,
                        valid=bool(shared and shared.valid))
                    raw_results[label] = result

                elif obj_type == "TwoLinesAngle":
                    from measure.measure_workflow import AngleResult
                    l1 = raw_results.get(params["line_a_label"])
                    l2 = raw_results.get(params["line_b_label"])
                    shared = None
                    if (l1 and l2 and l1.valid and l2.valid and
                            hasattr(l1, "a") and hasattr(l2, "a")):
                        try:
                            shared = line_angle(
                                observed(_ENGINE_SPACE, LineValue((l1.a, l1.b, l1.c))),
                                observed(_ENGINE_SPACE, LineValue((l2.a, l2.b, l2.c))))
                        except ComputationContractError:
                            shared = None
                    result = AngleResult(
                        label=label,
                        value_rad=float(shared.value) if shared and shared.valid else 0.0,
                        valid=bool(shared and shared.valid))
                    raw_results[label] = result

                elif obj_type == "TwoLinesDistance":
                    from measure.measure_workflow import DistanceResult
                    l1 = raw_results.get(params["line_a_label"])
                    l2 = raw_results.get(params["line_b_label"])
                    shared = None
                    contract_failure = None
                    if (l1 and l2 and l1.valid and l2.valid and
                            hasattr(l1, "segment_endpoints") and
                            hasattr(l2, "segment_endpoints")):
                        try:
                            # Measured extent, not the 10% display overhang: the
                            # datum is chosen by length and the reported lengths
                            # must describe the support the probes covered.
                            start1, end1 = l1.segment_endpoints()
                            start2, end2 = l2.segment_endpoints()
                            shared = segment_distance(
                                observed(_ENGINE_SPACE,
                                         LineValue((l1.a, l1.b, l1.c),
                                                   start=start1, end=end1)),
                                observed(_ENGINE_SPACE,
                                         LineValue((l2.a, l2.b, l2.c),
                                                   start=start2, end=end2)))
                        except ComputationContractError as error:
                            contract_failure = error.code
                    meta = dict(shared.diagnostics) if shared is not None else {}
                    if shared is None or not shared.valid:
                        meta["reason"] = (
                            contract_failure
                            or (shared.reason if shared is not None else "invalid_input")
                        )
                    result = DistanceResult(
                        label=label,
                        value=float(shared.value) if shared and shared.valid else 0.0,
                        valid=bool(shared and shared.valid),
                        meta=meta)
                    raw_results[label] = result

                elif obj_type == "PointCircleDistance":
                    from measure.measure_workflow import DistanceResult
                    pt = raw_results.get(params["point_label"])
                    circ = raw_results.get(params["circle_label"])
                    shared = None
                    if (pt and circ and pt.valid and circ.valid and
                            hasattr(circ, "center_row") and hasattr(circ, "radius")):
                        try:
                            shared = point_circle_distance(
                                observed(_ENGINE_SPACE, (pt.col, pt.row)),
                                observed(_ENGINE_SPACE,
                                         CircleValue((circ.center_col, circ.center_row),
                                                     circ.radius)))
                        except ComputationContractError:
                            shared = None
                    result = DistanceResult(
                        label=label,
                        value=float(shared.value) if shared and shared.valid else 0.0,
                        valid=bool(shared and shared.valid))
                    raw_results[label] = result

            except Exception as error:
                # Isolate the failure to this tool (D06).  Independent tools keep
                # their results; dependants read an invalid typed placeholder
                # instead of a string ``_error`` entry.
                all_valid = False
                raw_results[label] = _failed_tool_result(obj_type, label, error)
        t_meas_end = time.perf_counter()
        logger.info("[TIMING]   target=%d: align=%+.1fms  measurements=%+.1fms  patch=%dx%d",
                     index,
                     (t_meas_start - t_align) * 1000,
                     (t_meas_end - t_meas_start) * 1000,
                     patch.shape[1], patch.shape[0])

        # Debug: save patch with measurement overlays
        if self._debug_dir:
            debug_vis = self._debug_draw_measurements_on_patch(patch, raw_results)
            valid_str = "OK" if all_valid else "FAIL"
            self._debug_save(
                f"target_{index + 1:02d}_measured_{valid_str}.png", debug_vis
            )
            # 保存 profile 调试图
            self._save_profile_debug_images(index, patch, measurement_objects)

        # Map point results back to original image coordinates
        measurements = {}
        for label, result in raw_results.items():
            if label == "_error":
                measurements["_error"] = result
            else:
                measurements[label] = _map_result_to_original(result, M_inv)

        return TargetResult(
            id=index + 1,
            score=match_score,
            rotation_deg=self._absolute_rotation(rotation_deg),
            scale=scale,
            center_row=matched_row,
            center_col=matched_col,
            # With no tools defined `all_valid` stays at its True initial value,
            # which is the intended reading (see TargetResult.valid): validity is
            # then decided purely by the locator.  Anchored here because an
            # unrelated change to that initialiser would silently invert it.
            valid=valid_match and all_valid,
            measurements=measurements,
            meta={
                "match_score": match_score,
                "patch_shape": patch.shape,
                "M_inv": M_inv,
                "localization_only": not self._measurement_defs,
                # Multi-point models can degrade to a rigid crop without failing
                # (fewer than three control regions matched, or the estimated
                # transform was rejected).  Reporting it is the difference
                # between "this frame is fine" and "this frame silently measured
                # a slightly wrong pose".
                "alignment_refined": bool(
                    getattr(align_result, "alignment_refined", False)
                ),
                "alignment_fallback_reason": getattr(
                    align_result, "alignment_fallback_reason", None
                ),
                "control_matches": getattr(align_result, "control_matches", None),
            },
        )

    def _build_workflow(self) -> MeasurementWorkflow:
        """Build a MeasurementWorkflow from stored definitions."""
        wf = MeasurementWorkflow()
        for d in self._measurement_defs:
            obj_type = d["object_type"]
            label = d["label"]
            params = d["params"]

            factory, _ = _OBJECT_FACTORIES[obj_type]
            obj = factory(label, **params)
            wf.add(obj)

        return wf

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def visualize(
        self,
        inspection_image: Optional[np.ndarray] = None,
        color_palette: Optional[List[Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """
        Render all matched targets and their measurements on the inspection image.

        Args:
            inspection_image: Inspection image. Uses last measure() image if None.
            color_palette: List of BGR colors for each target.

        Returns:
            Annotated BGR image.
        """
        if inspection_image is None:
            if self._last_inspection_image is None:
                raise ValueError("No inspection image available.")
            inspection_image = self._last_inspection_image

        vis = to_bgr(inspection_image)

        if color_palette is None:
            color_palette = [
                (0, 255, 0),     # green
                (0, 255, 255),   # yellow
                (255, 0, 255),   # magenta
                (255, 255, 0),   # cyan
                (0, 165, 255),   # orange
                (255, 0, 0),     # blue
                (128, 0, 128),   # dark magenta
                (0, 128, 128),   # dark yellow
            ]

        for target in self._results:
            color = color_palette[target.id % len(color_palette)]

            # Draw rotated box around matched target
            if target.valid:
                corners = _compute_target_box_corners(target, self._alignment.box_size)
                pts = corners.astype(np.int32).reshape((-1, 1, 2))
                # Convert from (row, col) to (x, y) for OpenCV
                pts_xy = pts[:, :, ::-1]
                cv2.polylines(vis, [pts_xy], True, color, thickness=2)

                # Label the target
                label_text = (f"T#{target.id} s={_fmt_score(target.score)} "
                        f"r={target.rotation_deg:.1f}")
                cv2.putText(
                    vis,
                    label_text,
                    (int(target.center_col) + 5, int(target.center_row) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1,
                    cv2.LINE_AA,
                )

                # Draw measurement results for this target
                for label, result in target.measurements.items():
                    if isinstance(result, dict):
                        _draw_result_on_image(vis, result, color)
                    elif hasattr(result, "valid") and result.valid:
                        _draw_geometric_result(vis, result, color)

        # Draw summary at bottom
        summary = (
            f"MultiTarget: {len(self._results)} targets, "
            f"{sum(1 for t in self._results if t.valid)} valid"
        )
        cv2.putText(
            vis,
            summary,
            (10, vis.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        return vis

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def _manifest(self, model_id: str = "",
                  object_ids: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
        """Build the manifest payload for this workflow.

        Args:
            model_id: Optional platform identity for the model.
            object_ids: Optional ``{label: object_id}`` mapping so a caller that
                already minted object ids (the v2 modelling API does) keeps them
                across publish/measure.  When omitted, ids are derived from the
                labels so that saving is deterministic.

        Returns:
            JSON-serializable manifest body (without the ``files`` digests).
        """
        tp = self._alignment.template_point
        if self._alignment._reference_image is None:
            raise RuntimeError(
                "No reference image available on the alignment strategy; "
                "teach_template() must have been called with one."
            )

        spec_deps = {}
        objects = []
        for definition in self._measurement_defs:
            object_type = definition["object_type"]
            label = definition["label"]
            params = dict(definition["params"])
            spec = get_spec(object_type)
            dep_names = spec.dep_param_names
            input_labels: List[str] = []
            input_ids: List[str] = []
            for name in dep_names:
                target_label = params.pop(name, None)
                if target_label is None:
                    continue
                target_label = str(target_label)
                # Dependencies are labels, not necessarily objects: an EdgePair
                # exposes virtual endpoints named "<label>_A"/"<label>_B" which
                # composed tools may reference.  The label form is authoritative
                # (it round-trips those virtual endpoints); the id form is
                # derived for consumers that build an object graph.
                input_labels.append(target_label)
                input_ids.append(_stable_object_id(target_label))
            objects.append({
                "object_id": (
                    str(object_ids[label]) if object_ids and label in object_ids
                    else _stable_object_id(label)
                ),
                "object_type": object_type,
                "label": label,
                "parameters": params,
                "input_object_ids": input_ids,
                "input_labels": input_labels,
            })

        reference = np.ascontiguousarray(self._alignment._reference_image)
        return {
            "contract_version": MANIFEST_CONTRACT_VERSION,
            "model_id": model_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reference_image": {
                "file": REFERENCE_FILENAME,
                "shape": [int(reference.shape[0]), int(reference.shape[1])],
            },
            "alignment": {
                "mode": self._alignment.mode_name,
                "roi_state": self._alignment.get_roi_state(),
                "box_center": list(self._alignment.box_center),
                "box_size": list(self._alignment.box_size),
                "box_angle_deg": self._alignment.box_angle_deg,
                "template_size": self._alignment._template_size,
                "preprocessor": (tp.preprocessor.serialize() if tp is not None
                                 else None),
            },
            # Read from the template point — that is what actually runs at match
            # time.  The workflow-level attributes are only a cache:
            # teach_template() forwards its parameters to the alignment
            # strategy, so trusting the cache would persist whatever defaults
            # the widget never touched.
            #
            # Search-free modes (``none``, ``fixed_roi``) have no template and
            # therefore no matching behaviour to record; an empty dict says
            # "nothing was searched" honestly instead of storing defaults that
            # would look like real tuning.
            "matching": ({} if tp is None else {
                "match_score_threshold": float(tp.match_score_threshold),
                "angle_range": list(tp.angle_range),
                "angle_step": float(tp.angle_step),
                "max_matches": int(tp.max_matches),
                "overlap": float(tp.overlap),
                "coarse_fine": bool(tp.coarse_fine),
                "coarse_angle_step": float(tp.coarse_angle_step),
                "decimate_exponent": tp.decimate_exponent,
                "coarse_template_side": tp.coarse_template_side,
                "metric": getattr(tp, "metric", "use_polarity"),
                "min_verify_level": getattr(tp, "min_verify_level", 0),
                "algorithm": getattr(tp, "algorithm", "ncc"),
                "min_contrast": getattr(tp, "min_contrast", 0.0),
            }),
            "physical_scale_mm": self._physical_scale_mm,
            "objects": objects,
            "derived_fingerprint": self._derived_fingerprint(),
        }

    def _derived_fingerprint(self) -> str:
        """Hash of everything the derived template state depends on.

        The template image and edge template are fully determined by the
        reference image, the ROI geometry and the preprocessor, so this
        fingerprint pins the cache in ``workflow.npz`` to its inputs.
        """
        tp = self._alignment.template_point
        payload = {
            "reference": _sha256_bytes(
                np.ascontiguousarray(self._alignment._reference_image).tobytes()
            ),
            "box_center": list(self._alignment.box_center),
            "box_size": list(self._alignment.box_size),
            "box_angle_deg": self._alignment.box_angle_deg,
            "template_size": self._alignment._template_size,
            "mode": self._alignment.mode_name,
            "roi_state": self._alignment.get_roi_state(),
            "preprocessor": tp.preprocessor.serialize() if tp else None,
        }
        return _sha256_bytes(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        )

    def save(self, path: str, model_id: str = "",
             object_ids: Optional[Mapping[str, str]] = None) -> None:
        """Write this workflow as a manifest model asset.

        Args:
            path: Model directory, or a ``.npz`` file path inside one.  A
                ``.npz`` path is accepted so existing callers that saved to
                ``<model_dir>/workflow.npz`` keep working: its parent directory
                becomes the model directory.
            model_id: Optional platform identity recorded in the manifest.
            object_ids: Optional ``{label: object_id}`` mapping preserved in the
                manifest (see :meth:`_manifest`).

        The asset directory receives:

        * ``manifest.json`` — authoritative model definition
        * ``reference.npy`` — the raw reference image
        * ``workflow.npz`` — **derived cache only** (template image and edge
          template).  Loading always re-derives this state from the manifest,
          so the cache is never required and can be deleted safely.
        """
        if self._alignment._reference_image is None:
            raise RuntimeError(
                "Nothing taught yet: call teach_template() before saving.  "
                "A model with no reference image cannot be reconstructed."
            )

        target = Path(path)
        if target.suffix == ".npz":
            model_dir = target.parent
            derived_path = target
        else:
            model_dir = target
            derived_path = model_dir / DERIVED_FILENAME

        model_dir.mkdir(parents=True, exist_ok=True)

        reference = np.ascontiguousarray(self._alignment._reference_image)
        reference_path = model_dir / REFERENCE_FILENAME
        np.save(str(reference_path), reference, allow_pickle=False)

        tp = self._alignment.template_point
        if tp is None:
            # Search-free modes derive nothing from a template, so there is no
            # cache to write.  The manifest already declares the cache optional
            # ("derived cache only, safe to delete"), so omitting it entirely is
            # consistent — and writing an npz without edge_template would make
            # the loader's cache path disagree with its own contract.
            if derived_path.exists():
                derived_path.unlink()
            manifest = self._manifest(model_id=model_id, object_ids=object_ids)
            manifest["files"] = {REFERENCE_FILENAME: _sha256_file(reference_path)}
        else:
            np.savez_compressed(
                str(derived_path),
                edge_template=tp.edge_template,
                template_image=self._alignment.template_image,
            )
            manifest = self._manifest(model_id=model_id, object_ids=object_ids)
            manifest["files"] = {
                REFERENCE_FILENAME: _sha256_file(reference_path),
                derived_path.name: _sha256_file(derived_path),
            }
        # Same digest as files[reference.npy] — kept here too so a reader can
        # verify the reference image without knowing the asset's file layout.
        manifest["reference_image"]["sha256"] = manifest["files"][REFERENCE_FILENAME]
        (model_dir / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str) -> "MultiTargetWorkflow":
        """Load a workflow from a manifest model asset.

        Args:
            path: Model directory, its ``manifest.json``, or a ``.npz`` file
                inside the model directory.

        Returns:
            A fully reconstructed MultiTargetWorkflow ready for ``measure()``.

        Raises:
            ValueError: When the path holds a legacy single-file ``.npz``
                (written before the manifest format) or a v2 engine asset.
                Run ``scripts/migrate_models_to_manifest.py`` to convert it.

        The template image and edge template are re-derived from the reference
        image plus the manifest (they are deterministic), so ``workflow.npz``
        is never required.
        """
        target = Path(path)
        model_dir = target if target.is_dir() else target.parent
        manifest_path = (target if target.name == MANIFEST_FILENAME
                         else model_dir / MANIFEST_FILENAME)

        if not manifest_path.is_file():
            legacy_hint = ""
            candidate = target if target.suffix == ".npz" else model_dir / DERIVED_FILENAME
            if candidate.is_file():
                legacy_hint = (
                    f" Found legacy workflow file '{candidate}'. Legacy single-file "
                    f".npz models are no longer supported; convert it with "
                    f"scripts/migrate_models_to_manifest.py."
                )
            raise ValueError(
                f"No manifest model asset at '{manifest_path}'.{legacy_hint}"
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        contract = manifest.get("contract_version")
        if contract not in COMPATIBLE_MANIFEST_CONTRACT_VERSIONS:
            raise ValueError(
                f"Unsupported manifest contract_version: {contract!r}. "
                f"Supported: {', '.join(COMPATIBLE_MANIFEST_CONTRACT_VERSIONS)}."
            )

        reference_path = model_dir / manifest["reference_image"]["file"]
        if not reference_path.is_file():
            # The reference array is reconstructible when the portable PNG copy is
            # present: the GUI writes reference.png from the same pixels for exactly
            # this reason.  Rebuild rather than fail, because losing a derived copy
            # should not invalidate a model whose manifest is intact.
            reference_path = _rebuild_reference_from_png(model_dir, manifest)
            if reference_path is None:
                raise ValueError(
                    f"Model asset is incomplete: '{reference_path}' is missing and "
                    f"cannot be rebuilt. Expected {REFERENCE_FILENAME}, and either "
                    f"it or {_PORTABLE_REFERENCE_FILENAME} is required."
                )
        expected_sha = manifest["reference_image"].get("sha256")
        actual_sha = _sha256_file(reference_path)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"Model asset is corrupt: '{reference_path}' sha256 mismatch "
                f"(expected {expected_sha}, got {actual_sha})."
            )

        reference = np.load(str(reference_path), allow_pickle=False)

        alignment = manifest["alignment"]
        matching = manifest.get("matching") or {}

        wf = cls()
        wf._physical_scale_mm = manifest.get("physical_scale_mm")
        strategy = strategy_from_roi_state(
            alignment.get("roi_state", {}), reference
        )
        wf._alignment = strategy
        # Search-free modes store an empty ``matching`` block and must stay that
        # way.  Routing them through teach_template() would hand the base
        # implementation's TemplatePoint constructor a None preprocessor (it
        # defaults to RawPreprocessor, silently changing semantics) and would
        # rebuild exactly the matcher these modes exist to avoid.
        if isinstance(strategy, (NoneAlignment, FixedRoiAlignment)):
            wf._teach_without_search(reference, alignment)
        elif isinstance(strategy, ObbAlignment):
            # A detector-backed asset must NOT be routed through teach_template():
            # `matching` is empty for these, so rebuilding a template search would
            # raise on the missing keys — or worse, silently produce a model that
            # searches where it was taught to detect.  Reattach the stored
            # geometry only; the detector itself is an injected capability and is
            # supplied by the caller after load (see ObbAlignment.teach).
            wf._teach_obb(reference, alignment)
        else:
            wf.teach_template(
                reference,
                center=tuple(alignment["box_center"]),
                size=tuple(alignment["box_size"]),
                angle_deg=float(alignment["box_angle_deg"]),
                preprocessor=_deserialize_preprocessor(alignment["preprocessor"]),
                match_score_threshold=float(matching["match_score_threshold"]),
                angle_range=tuple(matching["angle_range"]),
                angle_step=float(matching["angle_step"]),
                max_matches=int(matching["max_matches"]),
                overlap=float(matching["overlap"]),
                coarse_fine=bool(matching["coarse_fine"]),
                coarse_angle_step=float(matching["coarse_angle_step"]),
                decimate_exponent=int(pyramid_setting(matching, "decimate_exponent", 0)),
                coarse_template_side=int(pyramid_setting(matching, "coarse_template_side", 128)),
                metric=str(matching.get("metric", "use_polarity")),
                min_verify_level=max(0, int(matching.get("min_verify_level", 0))),
                algorithm=str(matching.get("algorithm", "ncc")),
                min_contrast=max(0.0, float(matching.get("min_contrast", 0.0))),
            )

        # Control regions carry geometry only; their matchers are rebuilt from the
        # re-derived template.  Skipping this used to leave every region without a
        # matcher, so a reloaded multi-point model ran -- and silently aligned
        # rigidly -- forever after.
        if isinstance(strategy, MultiPointAlignment):
            strategy.build_all_control_matchers()

        # Translate the manifest's dependency references back to label form.
        label_by_id = {obj["object_id"]: obj["label"] for obj in manifest["objects"]}
        defs: List[Dict[str, Any]] = []
        for obj in manifest["objects"]:
            object_type = obj["object_type"]
            params = dict(obj.get("parameters", {}))
            dep_names = get_spec(object_type).dep_param_names
            if "input_labels" in obj:
                # authoritative: preserves virtual EdgePair endpoints
                labels = list(obj["input_labels"])
            else:
                labels = [label_by_id.get(i, i)
                          for i in obj.get("input_object_ids", [])]
            for name, target_label in zip(dep_names, labels):
                params[name] = target_label
            defs.append({
                "object_type": object_type,
                "label": obj["label"],
                "params": params,
            })
        wf._measurement_defs = defs
        wf._build_template_match_points()
        return wf

    @classmethod
    def load_legacy(cls, filepath: str) -> "MultiTargetWorkflow":
        """Load a legacy single-file ``.npz`` workflow (pre-manifest format).

        Kept solely so ``scripts/migrate_models_to_manifest.py`` can read old
        assets.  New code should use :meth:`load`.
        """
        data = np.load(filepath, allow_pickle=True)

        meta_raw = data["workflow_meta"]
        if isinstance(meta_raw, np.ndarray) and meta_raw.dtype == np.object_:
            meta = json.loads(str(meta_raw[0]))
        else:
            meta = json.loads(str(meta_raw))

        if meta.get("version", 0) != 1:
            raise ValueError(
                f"Unsupported project file version: {meta.get('version')}. "
                f"Expected version 1."
            )

        wf = cls()

        # Restore matching params
        wf._match_score_threshold = meta["match_score_threshold"]
        wf._angle_range = tuple(meta["angle_range"])
        wf._angle_step = meta["angle_step"]
        wf._max_matches = meta["max_matches"]
        wf._overlap = float(meta.get("overlap", 0.3))
        wf._coarse_fine = meta["coarse_fine"]
        wf._coarse_angle_step = meta["coarse_angle_step"]

        # Restore preprocessor
        preprocessor = _deserialize_preprocessor(meta["preprocessor_data"])

        # Restore template image and reference image
        template_image = None
        reference_image = None
        if "template_image" in data:
            template_image = data["template_image"]
        if "reference_image" in data:
            reference_image = data["reference_image"]

        # Restore alignment strategy
        alignment_mode = meta.get("alignment_mode", "single_box")
        if alignment_mode == "single_box" or "alignment_roi_state" not in meta:
            wf._alignment = SingleBoxAlignment()
        else:
            roi_state = meta["alignment_roi_state"]
            wf._alignment = strategy_from_roi_state(roi_state, reference_image)

        # Set alignment box params
        wf._alignment._box_center = tuple(meta["box_center"])
        wf._alignment._box_size = tuple(meta["box_size"])
        wf._alignment._box_angle_deg = meta["box_angle_deg"]
        wf._alignment._template_size = meta["template_size"]
        wf._alignment._template_image = template_image
        wf._alignment._reference_image = reference_image

        # Reconstruct TemplatePoint
        tp = TemplatePoint.__new__(TemplatePoint)
        tp.click_row = meta["click_row"]
        tp.click_col = meta["click_col"]
        tp.template_size = meta["template_size"]
        tp.match_score_threshold = meta["match_score_threshold"]
        tp.use_subpixel = True
        tp.edge_template = data["edge_template"]
        tp._crop_center_row = meta["crop_center_row"]
        tp._crop_center_col = meta["crop_center_col"]
        tp._crop_h = meta["crop_h"]
        tp._crop_w = meta["crop_w"]
        tp._actual_crop_bounds = (0, tp._crop_h, 0, tp._crop_w)
        tp.preprocessor = preprocessor
        tp.rotation_invariant = True
        tp.angle_range = wf._angle_range
        tp.angle_step = wf._angle_step
        tp.scale_invariant = False
        tp.scale_range = (0.9, 1.1)
        tp.scale_step = 0.02
        tp.coarse_fine = wf._coarse_fine
        tp.coarse_angle_step = wf._coarse_angle_step
        tp.coarse_scale_step = 0.1
        tp.multi_target = True
        tp.max_matches = wf._max_matches
        tp.overlap = wf._overlap
        tp.result = None
        # 初始化 pyramid 相关属性
        tp.decimate_exponent = pyramid_setting(meta, "decimate_exponent", 0)
        tp.coarse_template_side = pyramid_setting(meta, "coarse_template_side", 128)
        # __new__ bypasses __init__: every attribute it sets must be restored here.
        # An asset that never pinned the value follows the deployment setting,
        # exactly as a freshly constructed TemplatePoint does.
        tp.fine_candidates = (
            int(meta["fine_candidates"]) if "fine_candidates" in meta
            else _fine_candidate_limit())
        tp.metric = str(meta.get("metric", "use_polarity"))
        tp.min_verify_level = max(0, int(meta.get("min_verify_level", 0)))
        tp.algorithm = str(meta.get("algorithm", "ncc"))
        tp.min_contrast = max(0.0, float(meta.get("min_contrast", 0.0)))
        # 走 TemplatePoint 的唯一实现，避免第 3 份忽略 decimate 指数的算法
        tp._pyramid_scale = tp._compute_pyramid_scale()
        wf._alignment._template_point = tp

        # For multi-point alignment, rebuild the control-region matchers
        if alignment_mode == "multi_point" and template_image is not None:
            wf._alignment.build_all_control_matchers()

        # Restore measurement definitions
        wf._measurement_defs = meta.get("measurement_defs", [])

        # Rebuild TemplateMatchPoint instances from restored template image
        if wf._alignment.template_image is not None:
            wf._build_template_match_points()

        return wf

    def summary_text(self) -> str:
        """
        Generate a human-readable summary of all results.

        This corresponds to the user's requirement Step 5:
        "在一个文本框输出每个目标的测量结果"
        """
        lines = []
        lines.append("=" * 60)
        lines.append("测量结果汇总 (Multi-Target Measurement Results)")
        lines.append("=" * 60)

        if not self._results:
            lines.append("(无结果 / No results)")
            return "\n".join(lines)

        lines.append(f"共检测到 {len(self._results)} 个目标")
        lines.append(f"其中有效目标: {sum(1 for t in self._results if t.valid)}")
        lines.append("")

        for target in self._results:
            lines.append(
                f"[Target #{target.id}] "
                f"score={_fmt_score(target.score)}, "
                f"rotation={target.rotation_deg:.2f}°, "
                f"center=({target.center_row:.1f}, {target.center_col:.1f}), "
                f"status={'✓ 有效' if target.valid else '✗ 无效'}"
            )

            if not target.measurements:
                lines.append("  (无测量项)")
                continue

            for label, result in target.measurements.items():
                if isinstance(result, dict):
                    if label == "_error":
                        lines.append(f"  [ERROR] {result}")
                    else:
                        lines.append(_format_result_dict(
                            label, result, scale_mm=self.physical_scale_mm))
                elif hasattr(result, "valid"):
                    lines.append(_format_geometric_result(
                        label, result, scale_mm=self.physical_scale_mm))
                else:
                    lines.append(f"  {label}: {result}")

            lines.append("")

        return "\n".join(lines)


# Helpers
# ===========================================================================


def _references_label(defn: Dict[str, Any], target_label: str) -> bool:
    """Check if a composed measurement references the given label
    or its virtual EdgePair endpoints (label_A, label_B)."""
    params = defn.get("params", {})
    for key in ["point_a_label", "point_b_label", "point_label",
                "line_a_label", "line_b_label", "line_label",
                "circle_label"]:
        val = params.get(key, "")
        if val == target_label:
            return True
        # Also match virtual EdgePair endpoints (label_A, label_B)
        if val in (target_label + "_A", target_label + "_B"):
            return True
    return False


def _resolvable_labels(defs: List[Dict[str, Any]]) -> Dict[str, str]:
    """Map every label a composed tool may reference to its result type.

    A bare ``EdgePair`` label is deliberately absent: the engine publishes the
    pair's two detected edges as ``"<label>_A"`` / ``"<label>_B"`` and reserves the
    bare label for the invalid placeholder it writes when the pair fails, so a
    composed tool wired to the bare label would read a point that was never
    measured.

    Args:
        defs: Measurement definitions in declaration order.

    Returns:
        ``{label: result_type}``, including composed labels and EdgePair endpoints.
    """
    available: Dict[str, str] = {}
    for definition in defs:
        object_type = definition.get("object_type")
        label = definition.get("label")
        spec = OBJECT_SPECS.get(object_type)
        if spec is None or not label:
            continue
        if object_type == "EdgePair":
            available[label + "_A"] = "point"
            available[label + "_B"] = "point"
            continue
        available[label] = spec.result_type
    return available


def _unresolved_dependencies(defs: List[Dict[str, Any]]) -> List[str]:
    """Describe composed tools whose inputs are not defined earlier in ``defs``.

    Execution follows declaration order, so a dependency that comes later is never
    available: the tool reads nothing and reports an invalid result.  Counting the
    problems before and after an edit lets a reorder reject only the *new* breakage
    instead of refusing to touch a model that is already inconsistent.

    Args:
        defs: Measurement definitions in declaration order.

    Returns:
        One human-readable line per unresolved or type-incompatible dependency.
    """
    seen: Dict[str, str] = {}
    problems: List[str] = []
    for definition in defs:
        object_type = definition.get("object_type")
        label = definition.get("label")
        spec = OBJECT_SPECS.get(object_type)
        if spec is None or not label:
            continue
        if spec.is_composed:
            params = definition.get("params", {})
            for name, expected in spec.deps:
                target = params.get(name)
                if target is None:
                    continue
                actual = seen.get(target)
                if actual is None:
                    problems.append(f"'{label}': {name}='{target}' is not defined yet")
                elif not accepts_result_type(expected, actual):
                    problems.append(
                        f"'{label}': {name}='{target}' produces '{actual}', "
                        f"requires '{expected}'"
                    )
        if object_type == "EdgePair":
            seen[label + "_A"] = "point"
            seen[label + "_B"] = "point"
            continue
        seen[label] = spec.result_type
    return problems



def _compute_target_box_corners(
    target: TargetResult,
    size: Tuple[float, float],
) -> np.ndarray:
    """Compute the 4 corners of a target's rotated box in image coordinates.

    No sign correction here: ``TargetResult.rotation_deg`` is already an absolute
    orientation in ``compute_rotated_box_corners``' own convention.  The negation
    that used to live here assumed a delta-from-reference value and mirrored the
    box — measured 41.9 px of corner error on a real detection.
    """
    from measure.rectify import compute_rotated_box_corners

    return compute_rotated_box_corners(
        (target.center_row, target.center_col),
        size,
        target.rotation_deg,
    )


_ENGINE_SPACE = Space("engine", "px")


def _failed_tool_result(obj_type: str, label: str, error: Exception):
    """Build a typed invalid result for one failed tool.

    Args:
        obj_type: Registry object type, e.g. ``EdgePoint``.
        label: Measurement label.
        error: The exception raised while measuring.

    Returns:
        A ``GeometricResult`` whose ``type`` matches the tool's declared result
        type, so downstream serialization and dependency checks keep working.
    """
    from measure.measure_workflow import GeometricResult

    result_type = "point"
    try:
        from measure.object_specs import OBJECT_SPECS

        spec = OBJECT_SPECS.get(obj_type)
        if spec is not None:
            result_type = spec.result_type
    except Exception:  # pragma: no cover - registry import must never mask the tool error
        pass
    return GeometricResult(
        type=result_type,
        label=label,
        valid=False,
        meta={"reason": "tool_failed", "error": str(error),
              "error_type": type(error).__name__},
    )


def _map_result_to_original(result, M_inv: np.ndarray):
    """Map a GeometricResult's geometry back to the original image frame.

    Returns a serializable dict (the results are frozen dataclasses).  The
    geometry is transformed through :func:`measure.geometry_mapping.transform_geometry`,
    so line coefficients move together with their endpoints and a circle's
    radius scales with its centre — the two defects the old inline mapper had.

    ``M_inv`` keeps its historical meaning: a 2x3 or 3x3 matrix mapping
    **original -> patch** (the matrix passed to ``cv2.warpAffine``).
    """
    from measure.computation_types import (
        CircleValue,
        ComputationContractError,
        LineValue,
        Space,
        make_mapping,
        observed,
    )
    from measure.geometry_mapping import transform_geometry
    from measure.measure_workflow import (
        CircleResult,
        DistanceResult,
        LineResult,
        PointResult,
    )

    engine = Space("engine", "px")

    def _matrix_3x3(matrix: np.ndarray) -> np.ndarray:
        promoted = np.eye(3, dtype=np.float64)
        promoted[:2, :] = np.asarray(matrix, dtype=np.float64)[:2, :]
        return promoted

    def _invalid(kind: str, label: str, reason: str):
        return {"type": kind, "label": label, "valid": False, "reason": reason}

    try:
        # ``M_inv`` maps original -> patch; invert it so the mapping used below
        # and by ``transform_geometry`` runs patch -> original, matching the
        # historical ``map_point_via_affine`` direction.
        mapping = make_mapping(np.linalg.inv(_matrix_3x3(M_inv)),
                               source=engine, destination=engine, kind="affine")
    except ComputationContractError as error:
        return _invalid(getattr(result, "type", "unknown"), getattr(result, "label", ""),
                        f"invalid_mapping: {error.code}")

    def _mapped_points(*points):
        return mapping.apply([[point[0], point[1]] for point in points])

    if isinstance(result, PointResult):
        if not result.valid:
            return {"type": "point", "label": result.label, "valid": False,
                    "meta": dict(result.meta or {})}
        transformed = transform_geometry(observed(engine, (result.col, result.row)), mapping)
        if not transformed.valid:
            return _invalid("point", result.label, transformed.reason or "mapping_failed")
        col, row = transformed.value
        return {
            "type": "point",
            "label": result.label,
            "valid": True,
            "row": row,
            "col": col,
            "meta": result.meta,
        }

    elif isinstance(result, LineResult):
        if not result.valid:
            return {"type": "line", "label": result.label, "valid": False,
                    "meta": dict(result.meta or {})}
        try:
            line_value = LineValue((result.a, result.b, result.c))
        except ComputationContractError as error:
            return _invalid("line", result.label, error.code)
        transformed = transform_geometry(observed(engine, line_value), mapping)
        if not transformed.valid:
            return _invalid("line", result.label, transformed.reason or "mapping_failed")
        endpoints = _mapped_points((result.start_col, result.start_row),
                                   (result.end_col, result.end_row))
        return {
            "type": "line",
            "label": result.label,
            "valid": True,
            "start_row": float(endpoints[0][1]), "start_col": float(endpoints[0][0]),
            "end_row": float(endpoints[1][1]), "end_col": float(endpoints[1][0]),
            "a": transformed.value.coefficients[0],
            "b": transformed.value.coefficients[1],
            "c": transformed.value.coefficients[2],
            "meta": result.meta,
        }

    elif isinstance(result, CircleResult):
        if not result.valid:
            return {"type": "circle", "label": result.label, "valid": False,
                    "meta": dict(result.meta or {})}
        try:
            circle_value = CircleValue((result.center_col, result.center_row), result.radius)
        except ComputationContractError as error:
            return _invalid("circle", result.label, error.code)
        transformed = transform_geometry(observed(engine, circle_value), mapping)
        if not transformed.valid:
            return _invalid("circle", result.label, transformed.reason or "mapping_failed")
        center = transformed.value.center
        return {
            "type": "circle",
            "label": result.label,
            "valid": True,
            "center_row": center[1], "center_col": center[0],
            "radius": transformed.value.radius,
            "meta": result.meta,
        }

    elif isinstance(result, DistanceResult):
        return {
            "type": "distance",
            "label": result.label,
            "valid": result.valid,
            "value": result.value,
            # Additive, like point/line/circle: a composed distance may describe
            # *how* it was obtained (parallelity diagnostics for TwoLinesDistance).
            "meta": dict(result.meta or {}),
        }

    else:  # AngleResult etc.
        payload = {
            "type": result.type,
            "label": result.label,
            "valid": result.valid,
            "meta": result.meta,
        }
        # Only include a field that exists.  Writing ``"value": None`` for an angle
        # (which stores its number in ``value_deg``) makes ``dict.get("value",
        # fallback)`` return None instead of the fallback, because get() only
        # substitutes when the key is absent — a trap every downstream consumer
        # walks into.
        if hasattr(result, "value"):
            payload["value"] = result.value
        if hasattr(result, "value_deg"):
            payload["value_deg"] = result.value_deg
        return payload


def _draw_result_on_image(
    vis: np.ndarray,
    result: dict,
    color: Tuple[int, int, int],
):
    """Draw a mapped result dict onto the visualization image."""
    rtype = result.get("type", "")
    if not result.get("valid", False):
        return

    if rtype == "point":
        pt = (int(round(result["col"])), int(round(result["row"])))
        cv2.drawMarker(
            vis, pt, color, markerType=cv2.MARKER_CROSS,
            markerSize=8, thickness=1,
        )

    elif rtype == "line":
        pt1 = (int(round(result["start_col"])), int(round(result["start_row"])))
        pt2 = (int(round(result["end_col"])), int(round(result["end_row"])))
        cv2.line(vis, pt1, pt2, color, thickness=1)

    elif rtype == "circle":
        ct = (int(round(result["center_col"])), int(round(result["center_row"])))
        r = int(round(result["radius"]))
        cv2.circle(vis, ct, r, color, thickness=1)

    elif rtype in ("distance", "angle"):
        pass  # Distance/angle don't have inherent geometry to draw


def _draw_geometric_result(
    vis: np.ndarray,
    result,
    color: Tuple[int, int, int],
):
    """Draw a GeometricResult onto the visualization image."""
    # This is called when results haven't been mapped yet (fallback)
    if not result.valid:
        return
    if hasattr(result, "row") and hasattr(result, "col"):
        pt = (int(round(result.col)), int(round(result.row)))
        cv2.drawMarker(
            vis, pt, color, markerType=cv2.MARKER_CROSS,
            markerSize=8, thickness=1,
        )
    # 绘制圆的最长半径和最短半径线
    if hasattr(result, "type") and result.type == "circle":
        center = (int(round(result.center_col)), int(round(result.center_row)))
        radius = int(round(result.radius))
        # 绘制圆
        cv2.circle(vis, center, radius, color, 2, cv2.LINE_AA)
        # 绘制最长半径和最短半径线
        meta = getattr(result, "meta", {})
        max_radius_point = meta.get("max_radius_point")
        min_radius_point = meta.get("min_radius_point")
        max_radius = meta.get("max_radius", 0)
        min_radius = meta.get("min_radius", 0)
        if max_radius_point:
            max_pt = (int(round(max_radius_point[0])), int(round(max_radius_point[1])))
            cv2.line(vis, center, max_pt, (0, 0, 255), 2, cv2.LINE_AA)  # 红色
            cv2.circle(vis, max_pt, 4, (0, 0, 255), -1)
            # 显示最长半径值
            max_label = f"Rmax={max_radius:.1f}"
            max_label_pos = ((center[0] + max_pt[0]) // 2, (center[1] + max_pt[1]) // 2 - 10)
            cv2.putText(vis, max_label, max_label_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
        if min_radius_point:
            min_pt = (int(round(min_radius_point[0])), int(round(min_radius_point[1])))
            cv2.line(vis, center, min_pt, (255, 0, 0), 2, cv2.LINE_AA)  # 蓝色
            cv2.circle(vis, min_pt, 4, (255, 0, 0), -1)
            # 显示最短半径值
            min_label = f"Rmin={min_radius:.1f}"
            min_label_pos = ((center[0] + min_pt[0]) // 2, (center[1] + min_pt[1]) // 2 + 15)
            cv2.putText(vis, min_label, min_label_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1, cv2.LINE_AA)
        # 显示椭圆度
        ellipticity = meta.get("ellipticity", 0)
        if ellipticity > 0:
            ell_label = f"Ellipticity={ellipticity:.1f}"
            cv2.putText(vis, ell_label, (center[0] + 5, center[1] + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
