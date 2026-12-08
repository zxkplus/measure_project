"""
Alignment strategies for ROI extraction and straightening.

Modes:
  - NoneAlignment:       no localisation at all — the inspection image *is*
                         the measurement frame (fixed workpiece position)
  - FixedRoiAlignment:   crop a known ROI without searching for it
  - SingleBoxAlignment:  rigid (rotation + translation) via crop_and_straighten
  - MultiPointAlignment: affine refinement via control point matching

All implement the AlignmentStrategy interface so downstream measurement code
works identically regardless of the mode.

Architecture:
                              ┌── NoneAlignment ──────→ identity, full image
                              ├── FixedRoiAlignment ──→ crop, no search
  AlignmentStrategy ──────────┤
                              └── template-matching modes:
                                    SingleBoxAlignment → crop_and_straighten
                                    MultiPointAlignment → parent match →
                                        control-point refinement →
                                        getAffineTransform

Why the first two exist
-----------------------
Template matching is one way to answer "where is the part", but it is not free:
it costs time, can mismatch, and quantises orientation to ``angle_step``.  When
the part's pose is already known — a fixed fixture, or a detector upstream that
already returned a box — searching again is pure loss.  Worse, rectification
*removes* pose from the patch by design, so any measurement that needs the
orientation itself (for example a bearing between two detected centres) cannot be
expressed in a rectified frame.  These two modes make stage 1 explicitly
skippable instead of forcing every model through a template.
"""

from __future__ import annotations

#from measure_api.config import Config
import base64
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from measure.computation_types import (
    Array,
    Mapping2D,
    Observation,
    RotatedBox,
    Space,
    contract_error,
    invalid,
    make_mapping,
    observed,
    require_finite,
    require_xy_array,
)

from measure.measure_template import (
    Preprocessor,
    RawPreprocessor,
    TemplatePoint,
    _PREPROCESSOR_REGISTRY,
    _deserialize_preprocessor,
)

from measure.obb_source import ObbObservation, select_observations
from measure.preprocessing import preprocess_pixels, preprocessing_spec_from_dict
from measure.rectify import (
    build_inverse_transform,
    crop_and_straighten,
    crop_region,
)
from measure.template_search import (
    PreparedSupport,
    SearchOptions,
    search_support,
)


# =============================================================================
# AlignResult
# =============================================================================


@dataclass
class AlignResult:
    """Result of aligning a target ROI in an inspection image.

    Attributes:
        patch: Straightened (and optionally control-region refined) image patch.
        M_inv: 2x3 affine matrix mapping original image coords → patch coords.
               Use :func:`map_point_via_affine` to map back.
        control_matches: Per-control-region (row, col) match results, or None
                         for non-multi-point modes.
        alignment_refined: True when the control regions actually produced a
            refined warp.  False means the patch is the rigid crop, which is the
            normal outcome when fewer than three regions matched or when the
            estimated transform failed its residual check.
        alignment_fallback_reason: Why the refinement was not used, so a caller
            can surface "this frame degraded to rigid" instead of silently
            reporting a slightly wrong pose as if it were refined.
    """

    patch: np.ndarray
    M_inv: np.ndarray  # 2x3, original → patch
    control_matches: Optional[List[Optional[Tuple[float, float]]]] = None
    alignment_refined: bool = False
    alignment_fallback_reason: Optional[str] = None


# =============================================================================
# AlignmentStrategy
# =============================================================================


class AlignmentStrategy:
    """Abstract base for ROI alignment strategies.

    Each strategy handles two phases:

    **Teaching** (:meth:`teach`):
        Store the reference geometry and create the parent template for
        coarse localisation.

    **Inspection** (:meth:`align`):
        Given a matched target location (from the parent template),
        produce the straightened patch and the coordinate mapping needed
        to project measurement results back to the inspection image.
    """

    def __init__(self):
        self._box_center: Tuple[float, float] = (0.0, 0.0)
        self._box_size: Tuple[float, float] = (0.0, 0.0)
        self._box_angle_deg: float = 0.0
        self._template_size: int = 0
        self._template_image: Optional[np.ndarray] = None
        self._template_point: Optional[TemplatePoint] = None
        self._reference_image: Optional[np.ndarray] = None
        self._preprocessor: Optional[Preprocessor] = None

    # -- properties -----------------------------------------------------------

    @property
    def template_point(self) -> Optional[TemplatePoint]:
        """The parent TemplatePoint used for coarse multi-target matching."""
        return self._template_point

    @property
    def template_image(self) -> Optional[np.ndarray]:
        """The straightened template image (upright, deskewed)."""
        return self._template_image

    @property
    def box_center(self) -> Tuple[float, float]:
        return self._box_center

    @property
    def box_size(self) -> Tuple[float, float]:
        return self._box_size

    @property
    def box_angle_deg(self) -> float:
        return self._box_angle_deg

    # -- inspection-time angle conversion -------------------------------------

    def absolute_rotation(self, reported_rotation_deg: float) -> float:
        """Turn a match's reported rotation into the target's absolute orientation.

        Stage 1 reports a rotation *from the taught pose*, and the two locator
        families encode that same quantity with opposite signs, so the conversion
        cannot be one shared expression:

        * template matching (this base implementation) reports ``+delta``, i.e.
          ``absolute - taught`` — the angle the template was rotated by to match.
          An image rotated +10 degrees away from the reference therefore reports
          +10, making ``taught + reported`` the absolute orientation.
        * :class:`ObbAlignment` reports ``taught - absolute`` instead, because it
          formats a detector's *absolute* angle into the same field the template
          matcher uses.  It overrides this method.

        Getting the sign wrong is silent rather than loud: at the taught pose the
        reported value is zero for every locator, so a self-match or an
        unrotated inspection image looks perfect and only a rotated part exposes
        the error — as *twice* the deviation, mirrored.  That signature is what
        this method exists to prevent.
        """
        return float(self._box_angle_deg) + float(reported_rotation_deg)

    def crop_angle(self, rotation_deg: float) -> float:
        """Angle to hand to :func:`crop_and_straighten` for this target.

        Derived from :meth:`absolute_rotation` rather than re-derived, so the
        patch frame and the reported pose cannot disagree: straightening means
        rotating the crop *back* by the target's absolute orientation, and
        ``crop_and_straighten`` adds its angle to the content rather than
        removing it.

        Both halves of that sentence have been got wrong before.  Using the box
        angle alone left every target tilted by its own rotation; using the
        *negated* box-delta tilted them by **twice** their rotation, which still
        looks plausible in a small patch and only shows up as a measurement that
        follows the part's tilt instead of the taught direction.  Measured on a
        part rotated 14 degrees: the patch came out at 29 degrees.

        The reason this cannot be one formula at the call sites is the same as
        for :meth:`absolute_rotation` — the two locator families report the
        rotation with opposite signs.
        """
        return -self.absolute_rotation(float(rotation_deg))

    # -- teaching -------------------------------------------------------------

    def teach(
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
        """Store the reference geometry and create the parent template.

        Subclasses should call ``super().teach(...)`` and then add their
        own initialisation.
        """
        self._reference_image = reference_image.copy()
        self._box_center = (float(center[0]), float(center[1]))
        self._box_size = (float(size[0]), float(size[1]))
        self._box_angle_deg = float(angle_deg)
        self._preprocessor = preprocessor

        template_size = int(max(size))
        self._template_size = template_size
        self._template_image, _ = crop_and_straighten(
            reference_image, center, size, _crop_angle(angle_deg)
        )

        self._template_point = TemplatePoint(
            reference_image,
            click_row=center[0],
            click_col=center[1],
            template_size=template_size,
            preprocessor=preprocessor,
            match_score_threshold=match_score_threshold,
            use_subpixel=True,
            rotation_invariant=True,
            angle_range=angle_range,
            angle_step=angle_step,
            coarse_fine=coarse_fine,
            coarse_angle_step=coarse_angle_step,
            multi_target=True,
            max_matches=max_matches,
            overlap=overlap,
            decimate_exponent=decimate_exponent,
            coarse_template_side=coarse_template_side,
            metric=metric,
            min_verify_level=min_verify_level,
            algorithm=algorithm,
            min_contrast=min_contrast,
        )

        self._angle_range = angle_range
        self._angle_step = angle_step
        self._max_matches = max_matches
        self._overlap = float(overlap)
        self._coarse_fine = coarse_fine
        self._coarse_angle_step = coarse_angle_step
        self._coarse_angle_step = coarse_angle_step

    # -- inspection -----------------------------------------------------------

    def align(
        self,
        inspection_image: np.ndarray,
        matched_row: float,
        matched_col: float,
        rotation_deg: float,
        box_size: Optional[Tuple[float, float]] = None,
    ) -> AlignResult:
        """Align and crop the target from the inspection image.

        Args:
            inspection_image: Image being inspected.
            matched_row: Row of the detected target centre.
            matched_col: Column of the detected target centre.
            rotation_deg: Target rotation relative to the taught reference.
            box_size: ``(height, width)`` to crop, overriding the strategy's own
                geometry.  Strategies whose targets vary in size per instance —
                notably OBB detection, where every box is measured — need this;
                template-based modes leave it None and use the taught box.

        Returns:
            The straightened patch and its coordinate mapping.

        Subclasses must implement this.
        """
        raise NotImplementedError

    # -- serialization --------------------------------------------------------

    def get_roi_state(self) -> Dict[str, Any]:
        """Return serialisable ROI geometry for ``project.json``."""
        return {
            "alignment_mode": self.mode_name,
            "box_center": list(self._box_center),
            "box_size": list(self._box_size),
            "box_angle_deg": self._box_angle_deg,
        }

    @property
    def mode_name(self) -> str:
        raise NotImplementedError

    @classmethod
    def from_roi_state(
        cls, data: Dict[str, Any], **kwargs
    ) -> "AlignmentStrategy":
        """Restore from a ``get_roi_state()`` dict.

        The caller is responsible for calling :meth:`teach` afterwards
        with the full set of parameters.
        """
        raise NotImplementedError


def _crop_angle(box_angle_deg: float, rotation_deg: float = 0.0) -> float:
    """Convert a box orientation into the angle ``crop_and_straighten`` expects.

    The two conventions are negatives of each other, which is easy to miss because
    everything still "works" when the box is axis-aligned:

    * ``compute_rotated_box_corners`` (and every box angle in the manifest) is in
      ``(row, col)`` with positive meaning *visually* counter-clockwise, i.e. the
      long edge tilting upwards on screen.
    * ``crop_and_straighten``'s matrix acts on ``(x, y) = (col, row)`` in the
      usual maths sense, so feeding it the box angle rotates the patch the wrong
      way.

    Passing the un-negated angle leaves the part tilted inside its patch and pads
    the rest with background: measured on a 50x120 box, a 20 degree input gave a
    0.65 fill with ``+angle`` versus 1.00 with ``-angle``.  Detected angles came
    out systematically wrong by roughly twice the box angle.

    Kept as a function rather than a sign at each call site so the reasoning lives
    in one place and a new call site cannot silently pick the wrong convention.

    Three conventions exist in this codebase, and getting one wrong is silent
    because an axis-aligned box hides the sign entirely:

    ==========================================  =====================
    where                                       positive means
    ==========================================  =====================
    manifest / ``compute_rotated_box_corners``  visually CCW (row, col)
    ``crop_and_straighten`` (this function)     maths CCW on (x, y) = (col, row)
    ``ImageCanvas._roi_angle``                  visually CW
    ==========================================  =====================

    So a manifest angle reaching ``crop_and_straighten`` must be negated (this
    function), and one reaching the canvas must be negated too.  Five call sites
    have been wrong at one time or another; ``grep -n "set_roi("`` and this
    docstring are the checklist.

    This two-argument form follows the **template** locator's convention, where
    ``rotation_deg`` is ``absolute - taught``.  It is correct only for a box that
    is not moving; a locator-aware crop must go through
    :meth:`AlignmentStrategy.crop_angle`, which derives the angle from the
    strategy's own :meth:`AlignmentStrategy.absolute_rotation`.  Using this
    function with a detector's (oppositely signed) delta tilted every patch by
    twice the target's rotation.

    Args:
        box_angle_deg: Box orientation as stored (visually CCW positive).
        rotation_deg: Target rotation relative to the taught box, in the template
            locator's sign convention.

    Returns:
        The angle to hand to :func:`measure.rectify.crop_and_straighten`.
    """
    return -(float(box_angle_deg) + float(rotation_deg))


# =============================================================================
# NoneAlignment — stage 1 skipped entirely
# =============================================================================


class NoneAlignment(AlignmentStrategy):
    """Skip localisation: the inspection image is already the measurement frame.

    For a fixed-position workpiece, or when some upstream detector has already
    established the pose.  :meth:`align` returns the image untouched with an
    identity mapping, so measurement coordinates *are* image coordinates and
    orientation-dependent measurements remain expressible.

    Teaching still records geometry for visualisation, but deliberately creates
    no :class:`TemplatePoint`: there is nothing to search for, and a template
    would imply a search that this mode exists to avoid.
    """

    mode_name = "none"

    def teach(self, *args, **kwargs) -> None:
        """Store geometry only — never builds a matching template."""
        reference_image = args[0] if args else kwargs.get("reference_image")
        if reference_image is None:
            raise ValueError("teach() requires a reference image")
        center = args[1] if len(args) > 1 else kwargs.get("center", (0.0, 0.0))
        size = args[2] if len(args) > 2 else kwargs.get("size", (0.0, 0.0))
        angle_deg = args[3] if len(args) > 3 else kwargs.get("angle_deg", 0.0)

        self._reference_image = np.asarray(reference_image).copy()
        self._box_center = (float(center[0]), float(center[1]))
        self._box_size = (float(size[0]), float(size[1]))
        self._box_angle_deg = float(angle_deg)
        self._template_point = None
        self._template_image = self._reference_image
        self._template_size = int(max(self._reference_image.shape[:2]))

    def align(
        self,
        inspection_image: np.ndarray,
        matched_row: float,
        matched_col: float,
        rotation_deg: float,
        box_size: Optional[Tuple[float, float]] = None,
    ) -> AlignResult:
        """Return the full image with an identity mapping.

        ``matched_*`` / ``rotation_deg`` are ignored: with no stage 1 there is no
        match to consume.  The engine supplies the image centre and 0.0 in that
        case (see :meth:`MultiTargetWorkflow.measure`).
        """
        image = np.asarray(inspection_image)
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        return AlignResult(patch=image, M_inv=identity)

    @classmethod
    def from_roi_state(cls, data, **kwargs) -> "NoneAlignment":
        return cls()


# =============================================================================
# FixedRoiAlignment — crop a known ROI without searching
# =============================================================================


class FixedRoiAlignment(AlignmentStrategy):
    """Crop a taught ROI from every inspection image, with no template search.

    Use when the part's position is repeatable enough that finding it again is
    waste, but the measurement still wants a rectified patch rather than the raw
    frame.  This mirrors v2's ``Localization.fixed_roi``: exactly one source is
    active, and here that source is the stored ROI itself.

    Unlike :class:`NoneAlignment` this *does* deskew, so it removes pose from
    the patch; use ``none`` when the orientation must survive into the
    measurement stage.
    """

    mode_name = "fixed_roi"

    def teach(self, *args, **kwargs) -> None:
        """Store the ROI geometry; builds no TemplatePoint."""
        reference_image = args[0] if args else kwargs.get("reference_image")
        if reference_image is None:
            raise ValueError("teach() requires a reference image")
        center = args[1] if len(args) > 1 else kwargs.get("center")
        size = args[2] if len(args) > 2 else kwargs.get("size")
        angle_deg = args[3] if len(args) > 3 else kwargs.get("angle_deg", 0.0)
        if center is None or size is None:
            raise ValueError("FixedRoiAlignment.teach() requires center and size")

        self._reference_image = np.asarray(reference_image).copy()
        self._box_center = (float(center[0]), float(center[1]))
        self._box_size = (float(size[0]), float(size[1]))
        self._box_angle_deg = float(angle_deg)
        self._preprocessor = kwargs.get("preprocessor")
        self._template_point = None

        # The straightened reference ROI doubles as the patch frame of record.
        self._template_image, _ = crop_and_straighten(
            self._reference_image, self._box_center, self._box_size,
            self.crop_angle(0.0),
        )
        self._template_size = int(max(self._box_size))

    def align(
        self,
        inspection_image: np.ndarray,
        matched_row: float,
        matched_col: float,
        rotation_deg: float,
        box_size: Optional[Tuple[float, float]] = None,
    ) -> AlignResult:
        """Crop the fixed ROI.

        ``matched_*`` default back to the taught centre when the engine has no
        stage-1 result to offer, which keeps this strategy usable whether or not
        a caller happens to pass a pose.
        """
        if matched_row is None or matched_col is None:
            matched_row, matched_col = self._box_center
        if rotation_deg is None:
            rotation_deg = 0.0
        target_angle = self.crop_angle(rotation_deg)
        patch, M_inv_3x3 = crop_and_straighten(
            inspection_image,
            (matched_row, matched_col),
            self._box_size,
            target_angle,
        )
        return AlignResult(patch=patch, M_inv=M_inv_3x3[:2, :])

    @classmethod
    def from_roi_state(cls, data, **kwargs) -> "FixedRoiAlignment":
        return cls()


# =============================================================================
# SingleBoxAlignment
# =============================================================================


class SingleBoxAlignment(AlignmentStrategy):
    """Rigid (rotation + translation) alignment via a single rotated box.

    This is the existing behaviour: :func:`crop_and_straighten` with the
    box geometry and the detected target rotation.
    """

    mode_name = "single_box"

    def align(
        self,
        inspection_image: np.ndarray,
        matched_row: float,
        matched_col: float,
        rotation_deg: float,
        box_size: Optional[Tuple[float, float]] = None,
    ) -> AlignResult:
        target_angle = self.crop_angle(rotation_deg)
        patch, M_inv_3x3 = crop_and_straighten(
            inspection_image,
            (matched_row, matched_col),
            self._box_size,
            target_angle,
        )
        return AlignResult(patch=patch, M_inv=M_inv_3x3[:2, :])

    @classmethod
    def from_roi_state(
        cls, data: Dict[str, Any], **kwargs
    ) -> "SingleBoxAlignment":
        return cls()


# ControlPoint — one rectangular control region
# =============================================================================

#: Spaces of the two frames a control region crosses.  Distinct objects (not a
#: shared ``Space("engine", "px")``) so a mapping that is accidentally used in the
#: wrong direction cannot look valid: ``prepare_support``-style code checks the
#: declared spaces of the mapping it is handed.
_CONTROL_REFERENCE_SPACE = Space("control_reference", "px")
_CONTROL_SUPPORT_SPACE = Space("control_support", "px")

#: Smallest control-region side accepted, in pixels.  Below this the correlation
#: is dominated by interpolation error and the peak is meaningless.
MIN_CONTROL_SIDE_PX = 8.0

#: A control region whose mask keeps less than this fraction of its pixels has no
#: usable support left; rejecting it beats correlating against noise.
MIN_MASKED_FRACTION = 0.02


def encode_region_mask(mask: np.ndarray) -> Dict[str, Any]:
    """Encode a boolean support mask for JSON persistence.

    A mask is one bit per support pixel, so it is packed (``np.packbits``) and
    base64-encoded with its shape.  A raw list of booleans would multiply a
    model's manifest size by the region area for no benefit.

    Args:
        mask: Boolean array of shape ``(height, width)`` in support coordinates.

    Returns:
        ``{"shape": [h, w], "bits": "<base64>"}`` ready for ``json.dumps``.
    """
    array = np.asarray(mask, dtype=bool)
    packed = np.packbits(array.reshape(-1))
    return {
        "shape": [int(array.shape[0]), int(array.shape[1])],
        "bits": base64.b64encode(packed.tobytes()).decode("ascii"),
    }


def decode_region_mask(payload: Dict[str, Any]) -> Optional[np.ndarray]:
    """Decode a mask written by :func:`encode_region_mask`.

    Args:
        payload: The stored mapping, or ``None``.

    Returns:
        The boolean mask, or ``None`` when nothing was stored.

    Raises:
        ValueError: On a malformed payload.
    """
    if not payload:
        return None
    try:
        height, width = (int(v) for v in payload["shape"])
        packed = np.frombuffer(base64.b64decode(payload["bits"]), dtype=np.uint8)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed mask payload: {exc}") from exc
    if height <= 0 or width <= 0:
        raise ValueError("malformed mask payload: non-positive shape")
    bits = np.unpackbits(packed)[: height * width]
    if bits.size != height * width:
        raise ValueError("malformed mask payload: truncated bits")
    return bits.reshape(height, width).astype(bool)


@dataclass
class ControlPoint:
    """A rectangular control region with its own template matcher.

    The region is expressed in **straightened-template (patch) coordinates**, not
    in reference-image coordinates.  The patch is the frame every control region
    is taught and matched in, so storing reference coordinates would silently
    mis-place every region as soon as the taught box is rotated or its centre is
    far from the patch origin — the defect that made the earlier point-based
    control points unusable.  Convert with :func:`reference_box_to_patch`.

    Unlike the earlier point + fixed 40 px square, the region has independent
    width and height and its own orientation, so a long thin feature (an edge, a
    slot, a printed line) can be covered instead of being forced into a square
    that includes mostly background.

    Attributes:
        label: Unique identifier, e.g. ``"cp_0"``.
        center_row: Region centre row in patch coordinates.
        center_col: Region centre column in patch coordinates.
        height: Region height in pixels (patch axes, before rotation).
        width: Region width in pixels.
        angle_deg: Region orientation in degrees, **visually counter-clockwise
            positive** — the same convention as the taught ROI box and the
            manifest's ``box_angle_deg``.  Converted to ``RotatedBox``'s maths
            convention inside the matcher.
        preprocessor_data: Serialised preprocessor dict, as written by
            ``measure.measure_template._PREPROCESSOR_REGISTRY`` classes.
        match_score_threshold: Minimum NCC score for a valid match.
        angle_range: ``(min, max)`` search range in degrees, relative to the
            region's own orientation.  ``(0, 0)`` disables the angle search.
        angle_step: Angle grid step in degrees.
        search_radius_px: Local search window margin around the expected
            position.  ``0`` searches the whole patch.  A positive value stops
            the matcher from locking onto a repeated feature elsewhere.
        use_subpixel: Refine the correlation peak to sub-pixel accuracy.
        algorithm: ``"ncc"`` or ``"shape"``; usually inherited from the parent
            template so a model does not mix matchers.
        metric: Halcon-style polarity policy.
        min_verify_level: Pyramid level that must still verify a candidate.
        matcher: Built at teach time by :meth:`build_matcher`; not serialised.
    """

    label: str
    center_row: float
    center_col: float
    height: float = 40.0
    width: float = 40.0
    angle_deg: float = 0.0
    preprocessor_data: Dict[str, Any] = field(
        default_factory=lambda: {"type": "raw"}
    )
    match_score_threshold: float = 0.5
    angle_range: Tuple[float, float] = (-10.0, 10.0)
    angle_step: float = 1.0
    search_radius_px: float = 0.0
    use_subpixel: bool = True
    algorithm: str = "ncc"
    metric: str = "use_polarity"
    min_verify_level: int = 0

    #: Optional inclusion mask in support coordinates ``(height, width)``: ``True``
    #: keeps a pixel, ``False`` removes it from the correlation.  It is how glare,
    #: background texture or a label inside the region is excluded without hunting
    #: for a cleaner rectangle — the "ignore" brush in OV20i's aligner.
    mask: Optional[np.ndarray] = field(
        default=None, repr=False, compare=False
    )

    # Set at teach time — not serialised directly
    matcher: Optional["_ControlRegionMatcher"] = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.center_row = float(self.center_row)
        self.center_col = float(self.center_col)
        self.height = float(self.height)
        self.width = float(self.width)
        self.angle_deg = float(self.angle_deg)
        self.match_score_threshold = float(self.match_score_threshold)
        self.angle_step = float(self.angle_step)
        self.search_radius_px = float(self.search_radius_px)
        self.min_verify_level = max(0, int(self.min_verify_level))
        low, high = (float(self.angle_range[0]), float(self.angle_range[1]))
        self.angle_range = (low, high)

        if not (math.isfinite(self.center_row) and math.isfinite(self.center_col)):
            raise ValueError(f"{self.label}: centre must be finite")
        if self.height < MIN_CONTROL_SIDE_PX or self.width < MIN_CONTROL_SIDE_PX:
            raise ValueError(
                f"{self.label}: control region {self.height:.1f}x{self.width:.1f} px "
                f"is smaller than the {MIN_CONTROL_SIDE_PX:.0f} px minimum"
            )
        if low > high:
            raise ValueError(
                f"{self.label}: angle_range must be ordered, got {self.angle_range}"
            )
        if self.angle_step <= 0.0:
            raise ValueError(f"{self.label}: angle_step must be positive")
        if not (-1.0 <= self.match_score_threshold <= 1.0):
            raise ValueError(
                f"{self.label}: match_score_threshold must be in [-1, 1]"
            )
        if self.search_radius_px < 0.0:
            raise ValueError(f"{self.label}: search_radius_px must be >= 0")
        if self.mask is not None:
            mask = np.asarray(self.mask, dtype=bool)
            expected = (int(self.height), int(self.width))
            if mask.shape != expected:
                raise ValueError(
                    f"{self.label}: mask shape {mask.shape} does not match the "
                    f"region support {expected}"
                )
            if mask.mean() < MIN_MASKED_FRACTION:
                raise ValueError(
                    f"{self.label}: mask keeps only {100.0 * mask.mean():.1f}% of "
                    f"the region; nothing left to correlate"
                )
            self.mask = np.array(mask, copy=True)

    # -- geometry -------------------------------------------------------------

    @property
    def template_size(self) -> float:
        """Longest side, for readers that only understand one size.

        Kept because ``ProjectManager``/old assets and the pre-rectangle model
        format speak ``template_size``; new code must use height/width.
        """
        return max(self.height, self.width)

    @property
    def center(self) -> Tuple[float, float]:
        """Centre as ``(row, col)``."""
        return (self.center_row, self.center_col)

    # -- teaching -------------------------------------------------------------

    def build_matcher(self, template_image: np.ndarray) -> "_ControlRegionMatcher":
        """Pin the support from the straightened template and build the matcher.

        Args:
            template_image: The straightened template (output of
                :func:`measure.rectify.crop_and_straighten`) the region was
                placed on.

        Returns:
            The matcher, also stored on ``self.matcher``.

        Raises:
            ValueError: When the region is not fully inside the template, or
                carries no texture to correlate.
        """
        self.matcher = _ControlRegionMatcher(template_image, self)
        return self.matcher

    # -- inspection -----------------------------------------------------------

    def match(self, patch: np.ndarray) -> Dict[str, Any]:
        """Locate this control region in a rigidly aligned patch.

        Args:
            patch: The straightened patch being aligned.

        Returns:
            ``{"matched_row", "matched_col", "match_score", "valid",
            "best_rotation_deg", "reason"}``; ``valid`` is false when the
            matcher is missing, the score is below the threshold, or the search
            window cannot contain the region.
        """
        if self.matcher is None:
            return {
                "matched_row": self.center_row,
                "matched_col": self.center_col,
                "match_score": -1.0,
                "valid": False,
                "best_rotation_deg": 0.0,
                "reason": "no_matcher",
            }
        return self.matcher.match(patch)

    # -- serialization --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise, writing the legacy ``template_size`` spelling as well.

        Old readers (``ProjectManager._control_points`` and third-party scripts)
        only know ``ref_row``/``ref_col``/``template_size``; dropping those keys
        would make a saved multi-point model unreadable to them.  ``height``/
        ``width`` are authoritative for new readers.
        """
        return {
            "label": self.label,
            "ref_row": self.center_row,
            "ref_col": self.center_col,
            "template_size": int(round(self.template_size)),
            "center_row": self.center_row,
            "center_col": self.center_col,
            "height": self.height,
            "width": self.width,
            "angle_deg": self.angle_deg,
            "preprocessor_data": self.preprocessor_data,
            "match_score_threshold": self.match_score_threshold,
            "angle_range": list(self.angle_range),
            "angle_step": self.angle_step,
            "search_radius_px": self.search_radius_px,
            "use_subpixel": self.use_subpixel,
            "algorithm": self.algorithm,
            "metric": self.metric,
            "min_verify_level": self.min_verify_level,
            "mask": encode_region_mask(self.mask) if self.mask is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ControlPoint":
        """Restore a control region, accepting the pre-rectangle spelling.

        An asset written before control regions became rectangles stores only a
        point and a square side.  It is restored as a square region centred on
        that point with zero rotation, which is exactly what the old engine
        searched — so reopening an old model changes nothing.
        """
        if "height" in data or "width" in data:
            height = float(data.get("height", data.get("width", 40.0)))
            width = float(data.get("width", data.get("height", 40.0)))
            row = float(data.get("center_row", data.get("ref_row", 0.0)))
            col = float(data.get("center_col", data.get("ref_col", 0.0)))
        else:
            side = float(data.get("template_size", 40))
            height = width = side
            row = float(data.get("ref_row", data.get("center_row", 0.0)))
            col = float(data.get("ref_col", data.get("center_col", 0.0)))
        return cls(
            label=str(data.get("label", "cp")),
            center_row=row,
            center_col=col,
            height=height,
            width=width,
            angle_deg=float(data.get("angle_deg", 0.0)),
            preprocessor_data=dict(data.get("preprocessor_data", {"type": "raw"})),
            match_score_threshold=float(data.get("match_score_threshold", 0.5)),
            angle_range=tuple(data.get("angle_range", (-10.0, 10.0))),
            angle_step=float(data.get("angle_step", 1.0)),
            search_radius_px=float(data.get("search_radius_px", 0.0)),
            use_subpixel=bool(data.get("use_subpixel", True)),
            algorithm=str(data.get("algorithm", "ncc")),
            metric=str(data.get("metric", "use_polarity")),
            min_verify_level=int(data.get("min_verify_level", 0)),
            mask=decode_region_mask(data.get("mask")),
        )


class _ControlRegionMatcher:
    """Match one rectangular control region through the shared search kernel.

    Why not :class:`~measure.measure_template.TemplatePoint`: that class crops an
    axis-aligned *square* around a click point, so an arbitrary rectangle (and
    any rotation) cannot be expressed without changing every template user, and
    its acceptance helpers assume ``template_size / 2`` on all four sides.
    Control regions are a private concept of this strategy, so they get their own
    thin adapter over ``search_support`` — the same kernel stage 1 uses, which is
    also why the two cannot drift.

    The one non-obvious invariant: **the pose grid must be centred on the region's
    own angle**, because the support is a straightened crop of an already-rotated
    area.  Measured on a 60x24 region: with a 0 degree grid a region tilted 20
    degrees matched 80 px away at score 0.95 (a plausible-looking false peak);
    centred on 20 degrees it lands within 1 px at 0.97.
    """

    def __init__(self, patch: np.ndarray, cp: ControlPoint):
        self.label = cp.label
        self._spec = preprocessing_spec_from_dict(cp.preprocessor_data)
        self._size_wh = (float(cp.width), float(cp.height))
        # ``RotatedBox`` angles are maths CCW on (x, y) = (col, row); the stored
        # box angle is visually CCW, hence the negation (same rule as
        # ``_crop_angle``).
        self._angle_rad = -math.radians(float(cp.angle_deg))
        self._center_xy = (float(cp.center_col), float(cp.center_row))
        self._radius = float(cp.search_radius_px)
        self._score_threshold = float(cp.match_score_threshold)
        self._use_subpixel = bool(cp.use_subpixel)
        self._window_shape = tuple(int(v) for v in np.asarray(patch).shape[:2])
        self._mask = None if cp.mask is None else np.asarray(cp.mask, dtype=bool).copy()
        if self._mask is not None:
            expected = (int(cp.height), int(cp.width))
            if self._mask.shape != expected:
                raise ValueError(
                    f"{cp.label}: mask shape {self._mask.shape} does not match the "
                    f"support {expected}"
                )
        self._support = self._build_support(patch)
        self._options = self._build_options(cp)

    # -- teaching -------------------------------------------------------------

    def _build_support(self, patch: np.ndarray) -> PreparedSupport:
        """Preprocess the patch, crop the region and pin it as a support."""
        processed = self._preprocess(patch)
        box = RotatedBox(self._center_xy, self._size_wh, self._angle_rad)
        try:
            crop = crop_region(
                processed, box,
                source=_CONTROL_REFERENCE_SPACE,
                destination=_CONTROL_SUPPORT_SPACE,
            )
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise ValueError(
                f"{self.label}: control region "
                f"{self._size_wh[1]:.1f}x{self._size_wh[0]:.1f} px at "
                f"({self._center_xy[1]:.1f}, {self._center_xy[0]:.1f}) cannot be "
                f"cropped from the {self._window_shape[0]}x{self._window_shape[1]} "
                f"template: {exc}"
            ) from exc

        valid = np.asarray(crop.valid_mask, dtype=bool)
        if valid.size == 0 or valid.mean() < 0.999:
            raise ValueError(
                f"{self.label}: control region is not fully inside the "
                f"{self._window_shape[0]}x{self._window_shape[1]} template "
                f"({100.0 * (1.0 - valid.mean()):.1f}% falls outside). "
                f"Shrink or move the region."
            )

        pixels = np.ascontiguousarray(crop.pixels, dtype=np.float32)
        mask = self._mask
        if mask is not None:
            # Excluded pixels are zeroed rather than interpolated away: a masked
            # glare blob must not contribute *any* correlation energy, and a zero
            # inside the footprint would otherwise look like real dark pixels.
            valid = valid & mask
            pixels[~valid] = 0.0
        if int(valid.sum()) < 4 or float(pixels[valid].std()) <= 1e-6:
            raise ValueError(
                f"{self.label}: control region has no usable texture "
                f"(constant pixels, or the mask removed almost everything); "
                f"NCC cannot locate it. Pick an area with visible structure."
            )
        if self._radius > 0.0:
            window = self._window_for(self._window_shape)
            rows = window[1] - window[0]
            cols = window[3] - window[2]
            need_h, need_w = pixels.shape[:2]
            if rows < need_h or cols < need_w:
                raise ValueError(
                    f"{self.label}: search window {rows}x{cols} px cannot hold the "
                    f"{need_h}x{need_w} px control region; lower search_radius_px "
                    f"or enlarge the region"
                )

        return PreparedSupport(
            pixels=pixels,
            valid_mask=valid,
            anchor_support=(pixels.shape[1] / 2.0, pixels.shape[0] / 2.0),
            support_to_reference=crop.mapping,
            reference_space=_CONTROL_REFERENCE_SPACE,
            support_space=_CONTROL_SUPPORT_SPACE,
            mask=mask,
        )

    def _preprocess(self, patch: np.ndarray) -> np.ndarray:
        """Apply the region's preprocessing to a patch.

        ``preprocess_pixels`` only accepts 8-bit input, and the patch handed in by
        :meth:`MultiPointAlignment.align` is ``uint8`` by construction; the clip
        keeps the contract explicit for a caller that passes a float patch.
        """
        image = np.asarray(patch)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return preprocess_pixels(image, self._spec)

    def _build_options(self, cp: ControlPoint) -> SearchOptions:
        """Build the pose grid centred on the region's own orientation."""
        half_low = math.radians(float(cp.angle_range[0]))
        half_high = math.radians(float(cp.angle_range[1]))
        return SearchOptions(
            score_threshold=self._score_threshold,
            max_matches=1,
            max_overlap=0.0,
            subpixel=self._use_subpixel,
            # The region is small and the grid is short; a coarse stage can only
            # move the peak to the wrong neighbourhood, so scan at full
            # resolution directly.
            coarse_fine=False,
            angle_min_rad=self._angle_rad + half_low,
            angle_max_rad=self._angle_rad + half_high,
            angle_step_rad=math.radians(float(cp.angle_step)),
            scale_min=1.0,
            scale_max=1.0,
            scale_step=1.0,
            algorithm=str(cp.algorithm),
            metric=str(cp.metric),
            min_verify_level=int(cp.min_verify_level),
            decimate_exponent=0,
            coarse_template_side=128,
            fine_search_radius_px=max(16.0, min(float(cp.width), 64.0)),
        )

    # -- inspection -----------------------------------------------------------

    def _rotated_half_extent(self) -> Tuple[float, float]:
        """Half width/height of the region's axis-aligned bounding box."""
        cos_a = abs(math.cos(self._angle_rad))
        sin_a = abs(math.sin(self._angle_rad))
        width, height = self._size_wh
        half_w = 0.5 * (width * cos_a + height * sin_a)
        half_h = 0.5 * (width * sin_a + height * cos_a)
        return half_w, half_h

    def _window_for(self, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Search window ``(r1, r2, c1, c2)`` in patch coordinates."""
        height, width = shape
        if self._radius <= 0.0:
            return (0, height, 0, width)
        half_w, half_h = self._rotated_half_extent()
        cy, cx = self._center_xy[1], self._center_xy[0]
        pad = self._radius
        r1 = max(0, int(math.floor(cy - half_h - pad)))
        r2 = min(height, int(math.ceil(cy + half_h + pad)) + 1)
        c1 = max(0, int(math.floor(cx - half_w - pad)))
        c2 = min(width, int(math.ceil(cx + half_w + pad)) + 1)
        return (r1, r2, c1, c2)

    def match(self, patch: np.ndarray) -> Dict[str, Any]:
        """Locate the region in a patch and report its centre in patch coords."""
        processed = self._preprocess(patch)
        r1, r2, c1, c2 = self._window_for(processed.shape[:2])
        window = processed[r1:r2, c1:c2]
        if window.size == 0:
            return self._invalid("empty_search_window")

        found = search_support(
            window, self._support, self._options,
            image_space=_CONTROL_REFERENCE_SPACE,
        )
        if not found.valid or found.value is None or not found.value.matches:
            reason = "no_match"
            if found.diagnostics:
                reason = str(found.diagnostics.get("reason", reason))
            return self._invalid(reason)

        best = found.value.matches[0]
        return {
            "matched_row": float(r1 + best.center[1]),
            "matched_col": float(c1 + best.center[0]),
            "match_score": float(best.score),
            "valid": bool(best.score >= self._score_threshold),
            "best_rotation_deg": float(-math.degrees(best.angle_rad)),
            "reason": "",
        }

    def _invalid(self, reason: str) -> Dict[str, Any]:
        return {
            "matched_row": float(self._center_xy[1]),
            "matched_col": float(self._center_xy[0]),
            "match_score": -1.0,
            "valid": False,
            "best_rotation_deg": 0.0,
            "reason": reason,
        }


def reference_box_to_patch(
    box: Tuple[float, float, float, float, float],
    *,
    center: Tuple[float, float],
    size: Tuple[float, float],
    angle_deg: float,
) -> Tuple[float, float, float]:
    """Map a reference-image control box into straightened-patch coordinates.

    The user draws control regions on the reference image, but
    :class:`ControlPoint` lives in patch coordinates.  Three quantities cross the
    frame boundary and each has its own trap:

    * centre — mapped through ``crop_and_straighten``'s matrix, which is
      **reference -> patch** (the matrix handed to ``cv2.warpAffine``).  Its
      docstring claims the opposite direction; measured on a taught box, applying
      it to reference coordinates is what lands on the patch.
    * size — unchanged, because straightening is a rotation plus a translation.
      Rescaling here would silently enlarge the support of a rotated box.
    * angle — the crop already removes the taught box angle, so a feature that is
      ``a`` degrees from the reference axis is ``a - taught`` degrees from the
      patch axis.  Getting the sign wrong mirrors every region about the box
      centre, which still lands on the feature for a 0 degree teaching, so only a
      rotated test catches it.

    Args:
        box: ``(center_row, center_col, height, width, angle_deg)`` in the
            reference image, using the manifest's visually-CCW angle convention.
        center: Taught box centre, ``(row, col)``.
        size: Taught box size, ``(height, width)``.
        angle_deg: Taught box angle in the same convention.

    Returns:
        ``(center_row, center_col, angle_deg)`` in patch coordinates.
    """
    center_row, center_col, _height, _width, box_angle = box
    matrix = build_inverse_transform(
        (float(center[0]), float(center[1])),
        (float(size[0]), float(size[1])),
        _crop_angle(float(angle_deg)),
    )
    x = float(center_col) * matrix[0, 0] + float(center_row) * matrix[0, 1] + matrix[0, 2]
    y = float(center_col) * matrix[1, 0] + float(center_row) * matrix[1, 1] + matrix[1, 2]
    return (float(y), float(x), float(box_angle) - float(angle_deg))


# =============================================================================
# MultiPointAlignment
# =============================================================================


class MultiPointAlignment(AlignmentStrategy):
    """Control-region refined alignment (rotation + scale + translation).

    **Teaching phase:**
      1. User draws a rotated box ROI on the reference image (same as
         :class:`SingleBoxAlignment`).
      2. ``crop_and_straighten`` creates the straightened template.
      3. User draws >= 3 rectangular control regions **on the straightened
         template** (the GUI converts what was drawn on the reference image).
      4. Each region becomes a small matcher (:class:`ControlPoint`).

    **Inspection phase** (single-target only):
      1. Parent template match -> coarse (row, col, rotation).
      2. Rigid crop via ``crop_and_straighten``.
      3. Match each control region on the rigid-cropped patch.
      4. Estimate a similarity from (reference centre -> matched centre) with
         ``correct_alignment``.
      5. Rewarp the inspection image with the corrected matrix.
      6. Return the refined patch + M_inv.

    .. note::
       The solver is a **similarity** (rotation + uniform scale + translation),
       not a general affine, even though the mode is labelled "multiple point
       affine": a genuine shear is outside the model and is rejected as
       outliers, which falls back to the rigid patch.  ``AlignResult`` reports
       that fallback instead of hiding it.

    .. note::
       This strategy is **only applicable to single-target scenarios**.
       With multiple targets, region matches cannot be reliably grouped per
       instance (matching ambiguity).
    """

    mode_name = "multi_point"

    def __init__(self):
        super().__init__()
        self._control_points: List[ControlPoint] = []

    # -- control region management --------------------------------------------

    @property
    def control_points(self) -> List[ControlPoint]:
        return self._control_points

    def add_control_point(
        self,
        label: str,
        ref_row: float,
        ref_col: float,
        *,
        height: Optional[float] = None,
        width: Optional[float] = None,
        template_size: Optional[float] = None,
        angle_deg: float = 0.0,
        preprocessor_data: Optional[Dict[str, Any]] = None,
        match_score_threshold: float = 0.5,
        angle_range: Tuple[float, float] = (-10.0, 10.0),
        angle_step: float = 1.0,
        search_radius_px: float = 0.0,
        use_subpixel: bool = True,
        algorithm: str = "ncc",
        metric: str = "use_polarity",
        min_verify_level: int = 0,
        mask: Optional[np.ndarray] = None,
    ) -> ControlPoint:
        """Add a rectangular control region in straightened-template coordinates.

        ``template_size`` is the pre-rectangle spelling: it sets both sides, so
        an existing caller that only knows one side keeps working.
        """
        if height is None or width is None:
            side = float(template_size) if template_size is not None else 40.0
            height = side if height is None else height
            width = side if width is None else width

        cp = ControlPoint(
            label=label,
            center_row=float(ref_row),
            center_col=float(ref_col),
            height=float(height),
            width=float(width),
            angle_deg=angle_deg,
            preprocessor_data=preprocessor_data or {"type": "raw"},
            match_score_threshold=match_score_threshold,
            angle_range=angle_range,
            angle_step=angle_step,
            search_radius_px=search_radius_px,
            use_subpixel=use_subpixel,
            algorithm=algorithm,
            metric=metric,
            min_verify_level=min_verify_level,
            mask=mask,
        )
        if self._template_image is not None:
            cp.build_matcher(self._template_image)
        self._control_points.append(cp)
        return cp

    def remove_control_point(self, label: str) -> bool:
        """Remove a control region by label. Returns True if found."""
        for i, cp in enumerate(self._control_points):
            if cp.label == label:
                self._control_points.pop(i)
                return True
        return False

    def clear_control_points(self):
        self._control_points.clear()

    # -- teaching -------------------------------------------------------------

    def build_all_control_matchers(self):
        """(Re-)build matchers for every control region.

        Call after :meth:`teach` when ``_template_image`` is available, and after
        loading an asset: a restored ``ControlPoint`` carries geometry only, and
        without a matcher :meth:`align` silently degrades to rigid alignment.
        """
        if self._template_image is None:
            return
        for cp in self._control_points:
            cp.build_matcher(self._template_image)

    # -- inspection -----------------------------------------------------------

    def align(
        self,
        inspection_image: np.ndarray,
        matched_row: float,
        matched_col: float,
        rotation_deg: float,
        box_size: Optional[Tuple[float, float]] = None,
    ) -> AlignResult:
        """Align using a coarse parent match plus control-region refinement.

        Falls back to rigid alignment when fewer than three regions match.
        """
        # Stage 1: rigid crop (same as SingleBoxAlignment)
        target_angle = self.crop_angle(rotation_deg)
        rigid_patch, M_rigid_3x3 = crop_and_straighten(
            inspection_image,
            (matched_row, matched_col),
            self._box_size,
            target_angle,
        )
        M_rigid_2x3 = M_rigid_3x3[:2, :]

        if not self._control_points:
            return AlignResult(patch=rigid_patch, M_inv=M_rigid_2x3)

        src_pts = []  # reference centres in straightened template
        dst_pts = []  # matched centres in the rigid patch
        control_matches: List[Optional[Tuple[float, float]]] = []
        fallback_reason = ""

        for cp in self._control_points:
            result = cp.match(rigid_patch)
            if result.get("valid", False):
                mr = float(result["matched_row"])
                mc = float(result["matched_col"])
                src_pts.append([cp.center_col, cp.center_row])  # OpenCV (x, y)
                dst_pts.append([mc, mr])
                control_matches.append((mr, mc))
            else:
                control_matches.append(None)
                if not fallback_reason:
                    fallback_reason = f"{cp.label}: {result.get('reason') or 'below_threshold'}"

        # Stage 2: region correction through the shared estimator.
        # ``src_pts`` live in the reference patch, ``dst_pts`` in the rigid
        # patch, so the estimated Q maps reference -> observed.  The correction
        # back to the reference patch is therefore ``Q^-1 @ M_rigid``; the
        # historical ``Q @ M_rigid`` applied the estimate in the wrong direction.
        MIN_CONTROL_POINTS = 3
        if len(src_pts) >= MIN_CONTROL_POINTS:
            engine = Space("engine", "px")
            initial = make_mapping(
                np.vstack([M_rigid_2x3, [0.0, 0.0, 1.0]]),
                source=engine, destination=engine, kind="similarity",
            )
            matched_ids = tuple(
                cp.label for cp, match in zip(self._control_points, control_matches)
                if match is not None
            )
            corrected = correct_alignment(
                initial,
                np.asarray(src_pts, dtype=np.float64),
                np.asarray(dst_pts, dtype=np.float64),
                reference_patch=engine,
                control_ids=matched_ids,
                options=AlignmentOptions(
                    solver=SimilarityOptions(method="ransac", ransac_threshold=3.0,
                                             max_residual=3.0,
                                             minimum_inliers=MIN_CONTROL_POINTS),
                    minimum_controls=MIN_CONTROL_POINTS,
                    failure_policy="rigid_fallback",
                ),
            )
            if corrected.valid and not corrected.diagnostics.get("fallback_used", False):
                M_final = np.asarray(corrected.value.matrix, dtype=np.float64)[:2, :]
                h, w = int(self._box_size[0]), int(self._box_size[1])
                refined_patch = cv2.warpAffine(
                    inspection_image,
                    M_final,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                return AlignResult(
                    patch=refined_patch,
                    M_inv=M_final,
                    control_matches=control_matches,
                    alignment_refined=True,
                )
            fallback_reason = str(
                corrected.diagnostics.get("fallback_reason")
                or "insufficient_inliers"
            )
        else:
            fallback_reason = (
                fallback_reason
                or f"only {len(src_pts)}/{len(self._control_points)} control regions matched"
            )

        # Fallback: use rigid result
        return AlignResult(
            patch=rigid_patch,
            M_inv=M_rigid_2x3,
            control_matches=control_matches,
            alignment_refined=False,
            alignment_fallback_reason=fallback_reason,
        )

    # -- serialization --------------------------------------------------------

    def get_roi_state(self) -> Dict[str, Any]:
        state = super().get_roi_state()
        state["control_points"] = [
            cp.to_dict() for cp in self._control_points
        ]
        return state

    @classmethod
    def from_roi_state(
        cls, data: Dict[str, Any], **kwargs
    ) -> "MultiPointAlignment":
        strategy = cls()
        for cp_data in data.get("control_points", []):
            strategy._control_points.append(
                ControlPoint.from_dict(cp_data)
            )
        return strategy

# =============================================================================
# Alignment helper: compose two 2x3 affine matrices
# =============================================================================


def _compose_affine_2x3(
    M1: np.ndarray, M2: np.ndarray
) -> np.ndarray:
    """Compose two 2x3 affine matrices: ``result = M1 @ M2``.

    Both matrices map **original → warped**, i.e. they are inverse
    transforms (like the M returned by ``cv2.invertAffineTransform``).
    The composition ``M1 @ M2`` means: first apply M2, then M1.

    Args:
        M1: 2x3 affine matrix.
        M2: 2x3 affine matrix.

    Returns:
        2x3 composed affine matrix.
    """
    M1_3x3 = np.eye(3, dtype=np.float64)
    M1_3x3[:2, :] = M1
    M2_3x3 = np.eye(3, dtype=np.float64)
    M2_3x3[:2, :] = M2
    result_3x3 = M1_3x3 @ M2_3x3
    return result_3x3[:2, :].astype(np.float64)


# =============================================================================
# ObbAlignment — stage 1 by learned oriented-box detection
# =============================================================================


class ObbAlignment(AlignmentStrategy):
    """Locate targets with an OBB detector instead of a template search.

    Where template matching sweeps a discrete angle grid over a taught patch, a
    detector reports a box per instance: continuous orientation, no ROI to draw,
    no search cost.  The measurement stage is untouched — each detected box is
    cropped and straightened by the same :func:`crop_and_straighten` used
    everywhere else, so tools, composed objects and coordinate mapping behave
    identically.

    Patch size is fixed, not per-instance
    ------------------------------------
    Detection boxes vary in size, but a measurement tool's parameters are defined
    once, in patch coordinates — ``FitCircle(radius=320)`` means nothing unless
    the patch has a stable scale.  So the model records a *nominal* box size at
    teaching time and every instance is resampled into it.  The alternative
    (cropping each instance at its own detected size) would quietly change what
    every tool measures whenever the detector boxes the part slightly differently.

    The nominal size is derived from the detection on the reference image unless
    the caller supplies one, and it is stored in the manifest so a reloaded model
    reproduces the same patch frame.
    """

    mode_name = "obb"

    def __init__(self):
        super().__init__()
        self._source: Optional[Any] = None          # ObbSource; kept untyped to
        self._anchor_cls: Optional[int] = None      # avoid importing its module here
        self._anchor_observation: Optional[Any] = None
        self._model_ref: Dict[str, Any] = {}
        self._nominal_size: Optional[Tuple[float, float]] = None
        self._min_score: Optional[float] = None
        self._max_targets: int = 0

    # -- properties -----------------------------------------------------------

    @property
    def source(self) -> Optional[Any]:
        """The injected detector, if any."""
        return self._source

    @property
    def nominal_size(self) -> Optional[Tuple[float, float]]:
        """``(height, width)`` every instance is resampled into."""
        return self._nominal_size

    @property
    def model_ref(self) -> Dict[str, Any]:
        """Identity of the model behind this strategy (path, digest, thresholds)."""
        return dict(self._model_ref)

    @property
    def anchor_class_id(self) -> Optional[int]:
        """Class index treated as the part to locate."""
        return self._anchor_cls

    # -- teaching -------------------------------------------------------------

    def teach(
        self,
        reference_image: np.ndarray,
        *,
        source: Any = None,
        anchor_class_id: Optional[int] = None,
        anchor_observation: Optional[Any] = None,
        nominal_size: Optional[Tuple[float, float]] = None,
        min_score: Optional[float] = None,
        max_targets: int = 0,
        model_ref: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Attach a detector and fix the patch frame.

        Deliberately narrow compared with the template-based ``teach``: there is
        no ROI to draw and no matching parameters to tune, so accepting that
        signature here would mean silently ignoring most of it.  A caller that
        passes the wrong thing gets a TypeError rather than a model that looks
        configured but is not.

        Args:
            reference_image: Teaching image; also the detection that derives the
                nominal box size when one is not supplied.
            source: An ``ObbSource``.  Stored as given, so the engine never needs
                to import a detector implementation.
            anchor_class_id: Keep only this detector class.  ``None`` keeps all.
            anchor_observation: A specific detection to use as the teaching
                reference.  A class alone is ambiguous when the image holds many
                instances of it — 166 ships on one sample — and the anchor decides
                both the patch frame and the recorded pose, so a caller that let
                the user point at a box must be able to pin that box.  When None
                the highest-scoring detection is used.
            nominal_size: ``(height, width)`` for the patch frame.  When omitted
                it is taken from the anchor detection.
            min_score: Drop detections below this confidence.
            max_targets: Cap the number of instances; ``0`` means no cap.
            model_ref: Model identity to record (path, sha256, thresholds).

        Raises:
            ValueError: If no source is given, the reference image is unusable, or
                the anchor class cannot be detected on it.
        """
        if source is None:
            raise ValueError(
                "ObbAlignment.teach() requires a detection source; pass the "
                "ObbSource that will localise targets at inspection time."
            )
        if reference_image is None:
            raise ValueError("ObbAlignment.teach() requires a reference image")

        image = np.asarray(reference_image)
        self._reference_image = image.copy()
        self._source = source
        self._anchor_cls = anchor_class_id
        self._anchor_observation = anchor_observation
        self._min_score = min_score
        self._max_targets = int(max_targets)
        self._model_ref = dict(model_ref or {})
        # No template: this mode exists precisely to avoid building one.
        self._template_point = None
        self._template_image = image

        # Teach-time detection.  Failing here is better than shipping a model
        # that will report nothing at inspection time for reasons the user cannot
        # see; the anchor is required to be findable on its own reference image.
        observations = self._select(self._source.detect(image))
        if not observations:
            raise ValueError(
                "The detector found no target on the reference image"
                + (f" for class {anchor_class_id}" if anchor_class_id is not None
                   else "")
                + ". Teach against an image that contains the part, or widen the "
                  "class/score filters."
            )

        # The anchor box: an explicitly chosen detection when given, otherwise the
        # highest-scoring one.  This fixes the patch frame and the recorded pose, so
        # it must be the box the user pointed at, not merely a class.
        primary = self._resolve_anchor(observations, anchor_observation)

        if nominal_size is not None:
            height, width = float(nominal_size[0]), float(nominal_size[1])
            if height <= 0 or width <= 0:
                raise ValueError(
                    f"nominal_size must be positive (height, width), got {nominal_size}"
                )
            self._nominal_size = (height, width)
        else:
            self._nominal_size = (float(primary.height), float(primary.width))

        # Record the reference box centre so visualisation and the search-free
        # code paths have a meaningful box, and so the GUI can draw the frame.
        self._box_center = (float(primary.row), float(primary.col))
        self._box_size = self._nominal_size
        self._box_angle_deg = float(primary.angle_deg)
        self._template_size = int(max(self._nominal_size))

    @staticmethod
    def _resolve_anchor(observations, requested):
        """Pick the teaching anchor, honouring an explicit request.

        The requested observation must be one of the current detections.  Matching
        by identity would be fragile — detections are re-produced on every teach —
        so the comparison is geometric, to within a pixel.  A mismatch is an error
        rather than a silent fallback: quietly anchoring on a different box would
        change the patch frame the tools were taught against.
        """
        if requested is None:
            return observations[0]
        for candidate in observations:
            if (abs(candidate.row - requested.row) < 1.0
                    and abs(candidate.col - requested.col) < 1.0):
                return candidate
        raise ValueError(
            f"anchor_observation at ({requested.row:.1f}, {requested.col:.1f}) is "
            f"not among the {len(observations)} detections on this image; it may "
            f"have been filtered out by the class or score settings."
        )

    @property
    def anchor_observation(self):
        """The detection that fixed the patch frame, if one was recorded."""
        return self._anchor_observation

    # -- inspection -----------------------------------------------------------

    def observations_for(self, image: np.ndarray) -> List[Any]:
        """Return the selected observations for ``image`` without teaching.

        Used when reopening a project: the geometry is already stored, so this only
        re-runs detection to repopulate the anchor list.  Teaching would re-derive
        the nominal size from today's detections, moving the frame the tools were
        taught in.
        """
        if self._source is None:
            raise RuntimeError(
                "ObbAlignment has no detection source. Attach one before detecting."
            )
        return self._select(self._source.detect(image))

    def absolute_rotation(self, reported_rotation_deg: float) -> float:
        """Undo the sign flip :meth:`detect` applies to a detector's angle.

        ``detect`` stores ``taught - instance`` so the field keeps the
        template matcher's "rotation from the taught pose" meaning, hence the
        inverse here is a subtraction.  Using the base implementation's addition
        would mirror every instance away from the anchor.
        """
        return float(self._box_angle_deg) - float(reported_rotation_deg)

    def detect(self, inspection_image: np.ndarray) -> List[Dict[str, Any]]:
        """Localise targets, returning match dicts in the engine's usual shape.

        Returning the same keys as the template matcher keeps
        ``_measure_one_target`` on a single path.  ``box_size`` is included
        because unlike a template, each instance carries its own extent and the
        crop needs it.
        """
        if self._source is None:
            raise RuntimeError(
                "ObbAlignment has no detection source. Call teach() first."
            )
        observations = self._select(self._source.detect(inspection_image))
        matches: List[Dict[str, Any]] = []
        for obs in observations:
            matches.append({
                "matched_row": float(obs.row),
                "matched_col": float(obs.col),
                # Detector confidence, not an NCC score; None stays None so a
                # source without scores is not mistaken for a perfect match.
                "match_score": obs.score,
                # Deliberately the *negated* delta: ``taught - instance``.  The
                # field is shared with the template matcher, which reports
                # ``absolute - taught`` (positive), so a detector feeding its
                # absolute angle straight through would later be decoded with the
                # wrong sign — that is what produced `2*anchor - instance`, an
                # error of exactly twice the offset from the anchor and zero for
                # the anchor itself, which is why self-matching looked correct.
                # `absolute_rotation()` is the single inverse of this choice.
                "best_rotation_deg": float(self._box_angle_deg - obs.angle_deg),
                "best_scale": 1.0,
                "valid": True,
                "box_size": obs.size,
                "corners": None if obs.corners is None else obs.corners.tolist(),
                "class_id": obs.class_id,
            })
        return matches

    def align(
        self,
        inspection_image: np.ndarray,
        matched_row: float,
        matched_col: float,
        rotation_deg: float,
        box_size: Optional[Tuple[float, float]] = None,
    ) -> AlignResult:
        """Crop the detected box into the fixed nominal patch frame.

        ``box_size`` (the instance's own extent) is accepted but deliberately not
        used for the output shape: the patch frame is the model's, not the
        instance's, so tools defined at teaching time keep their meaning.  It is
        taken as an argument so the signature stays uniform across strategies.
        """
        if self._nominal_size is None:
            raise RuntimeError(
                "ObbAlignment has no nominal patch size. Call teach() first."
            )
        target_angle = self.crop_angle(rotation_deg)
        patch, M_inv_3x3 = crop_and_straighten(
            inspection_image,
            (matched_row, matched_col),
            self._nominal_size,
            target_angle,
        )
        return AlignResult(patch=patch, M_inv=M_inv_3x3[:2, :])

    # -- helpers --------------------------------------------------------------

    def _select(self, observations: Sequence[Any]) -> List[Any]:
        """Apply the stored selection policy (class, score, cap)."""
        return select_observations(
            observations,
            class_id=self._anchor_cls,
            min_score=self._min_score,
            max_targets=self._max_targets,
        )

    # -- serialization --------------------------------------------------------

    def get_roi_state(self) -> Dict[str, Any]:
        """Serialise the geometry the manifest needs to rebuild this strategy."""
        return {
            "alignment_mode": self.mode_name,
            "box_center": list(self._box_center),
            "box_size": list(self._box_size),
            "box_angle_deg": self._box_angle_deg,
            "anchor_class_id": self._anchor_cls,
            "nominal_size": (None if self._nominal_size is None
                             else list(self._nominal_size)),
            "min_score": self._min_score,
            "max_targets": self._max_targets,
            "model_ref": dict(self._model_ref),
        }

    @classmethod
    def from_roi_state(cls, data: Dict[str, Any], **kwargs) -> "ObbAlignment":
        """Rebuild the stored geometry; the source is re-attached by the loader.

        The detector itself is never serialised: it is an injected capability, so
        a caller must supply it again (which is what keeps torch out of the model
        asset and lets the same model run against a different backend).
        """
        strategy = cls()
        nominal = data.get("nominal_size")
        strategy._nominal_size = None if nominal is None else tuple(nominal)
        strategy._anchor_cls = data.get("anchor_class_id")
        strategy._min_score = data.get("min_score")
        strategy._max_targets = int(data.get("max_targets", 0) or 0)
        strategy._model_ref = dict(data.get("model_ref") or {})
        strategy._box_center = tuple(data.get("box_center", (0.0, 0.0)))
        strategy._box_size = tuple(data.get("box_size", (0.0, 0.0)))
        strategy._box_angle_deg = float(data.get("box_angle_deg", 0.0))
        if strategy._nominal_size is not None:
            strategy._template_size = int(max(strategy._nominal_size))
        return strategy


# =============================================================================
# Registry — maps mode_name → AlignmentStrategy subclass
# =============================================================================

_ALIGNMENT_STRATEGY_REGISTRY: Dict[str, type] = {
    "none": NoneAlignment,
    "fixed_roi": FixedRoiAlignment,
    "obb": ObbAlignment,
    "single_box": SingleBoxAlignment,
    "multi_point": MultiPointAlignment,
}


def strategy_from_roi_state(
    data: Dict[str, Any],
    reference_image: np.ndarray,
) -> AlignmentStrategy:
    """Restore an AlignmentStrategy from a serialised ROI state dict.

    Args:
        data: Dict from ``AlignmentStrategy.get_roi_state()``.
        reference_image: The reference image (needed for ``teach()``).

    Returns:
        A new strategy instance.  The caller must call ``teach()``
        afterwards with the full parameter set.
    """
    mode = data.get("alignment_mode", "single_box")
    cls_type = _ALIGNMENT_STRATEGY_REGISTRY.get(mode)
    if cls_type is None:
        raise ValueError(
            f"Unknown alignment mode: '{mode}'. "
            f"Known modes: {list(_ALIGNMENT_STRATEGY_REGISTRY.keys())}"
        )
    return cls_type.from_roi_state(data)


# ===========================================================================
# Shared similarity estimation and control-point correction
# ===========================================================================
#
# These entry points are the single implementation behind ``SimilarityTransform``
# (v1 objects), ``MultiPointAlignment`` (GUI/v1 strategies) and the v2 alignment
# family.  They own no request state, never touch global RNG state and always
# return typed observations.


@dataclass(frozen=True)
class SimilarityOptions:
    """Declared estimator policy for a source-to-destination similarity.

    Attributes:
        method: ``least_squares``, ``ransac`` (this engine's private sampler)
            or ``opencv_ransac`` (OpenCV's hypothesis search, kept for the
            callers whose robust answers are pinned to it).
        estimate_scale: Solve for scale; when false the correspondence is
            treated as rigid (scale fixed to one).
        allow_single_translation: Permit an explicitly declared one-point
            translation (scale one, angle zero).
        minimum_inliers: Minimum accepted correspondences after residual checks.
        ransac_threshold: Inlier distance in destination units for RANSAC.
        max_residual: Optional final residual ceiling; ``None`` skips the check.
        max_iterations: RANSAC sampling budget.
        confidence: Desired RANSAC confidence, used to stop early.
        random_seed: Seed of the private sampler; global RNG is never used.
    """

    method: str = "least_squares"
    estimate_scale: bool = True
    allow_single_translation: bool = False
    minimum_inliers: int = 2
    ransac_threshold: float = 3.0
    max_residual: Optional[float] = 3.0
    max_iterations: int = 2000
    confidence: float = 0.99
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.method not in ("least_squares", "ransac", "opencv_ransac"):
            raise contract_error("contract.invalid_parameter",
                                 f"unknown similarity method {self.method!r}", "options.method")
        if self.minimum_inliers < 1:
            raise contract_error("contract.invalid_parameter", "minimum_inliers must be >= 1",
                                 "options.minimum_inliers")
        if not math.isfinite(self.ransac_threshold) or self.ransac_threshold <= 0.0:
            raise contract_error("contract.invalid_parameter", "ransac_threshold must be > 0",
                                 "options.ransac_threshold")
        if self.max_residual is not None and (
            not math.isfinite(self.max_residual) or self.max_residual <= 0.0
        ):
            raise contract_error("contract.invalid_parameter", "max_residual must be > 0 or None",
                                 "options.max_residual")
        if self.max_iterations <= 0:
            raise contract_error("contract.invalid_parameter", "max_iterations must be > 0",
                                 "options.max_iterations")
        if not (0.0 < self.confidence < 1.0):
            raise contract_error("contract.invalid_parameter", "confidence must be in (0, 1)",
                                 "options.confidence")


@dataclass(frozen=True)
class SimilarityValue:
    """A solved similarity with every input residual and its inlier mask."""

    mapping: Mapping2D
    scale: float
    angle_rad: float
    residuals: Array
    inliers: Array
    rms_residual: float

    def validate(self) -> None:
        """Re-check finiteness of the solved quantities."""
        require_finite(self.scale, "similarity.scale")
        require_finite(self.angle_rad, "similarity.angle_rad")
        require_finite(self.residuals, "similarity.residuals")
        require_finite(self.rms_residual, "similarity.rms_residual")


@dataclass(frozen=True)
class AlignmentOptions:
    """Business-level control-correction policy.

    Attributes:
        solver: Estimator policy for the control transform.
        minimum_controls: Minimum accepted control pairs (business rule, kept
            separate from the solver's own minimum).
        failure_policy: ``fail`` or ``rigid_fallback``.
    """

    solver: SimilarityOptions = field(default_factory=SimilarityOptions)
    minimum_controls: int = 3
    failure_policy: str = "fail"

    def __post_init__(self) -> None:
        if self.failure_policy not in ("fail", "rigid_fallback"):
            raise contract_error("contract.invalid_parameter",
                                 f"unknown failure policy {self.failure_policy!r}",
                                 "options.failure_policy")
        if self.minimum_controls < 1:
            raise contract_error("contract.invalid_parameter", "minimum_controls must be >= 1",
                                 "options.minimum_controls")


def _require_pairs(source_points: Array, destination_points: Array) -> Tuple[Array, Array]:
    """Validate paired correspondence arrays.

    Args:
        source_points: Finite ``(N, 2)`` source points.
        destination_points: Finite ``(N, 2)`` destination points.

    Returns:
        Both arrays as ``float64`` copies.

    Raises:
        ComputationContractError: On shape mismatch or non-finite values.
    """
    source = require_xy_array(source_points, "source_points_xy")
    destination = require_xy_array(destination_points, "destination_points_xy")
    if len(source) != len(destination):
        raise contract_error("contract.invalid_shape",
                             "source and destination point counts must match",
                             "destination_points_xy")
    return source, destination


def _solve_similarity(source: Array, destination: Array, estimate_scale: bool
                      ) -> Tuple[Array, float, float]:
    """Solve the proper similarity that maps source onto destination.

    Args:
        source: ``(N, 2)`` source points with ``N >= 2``.
        destination: ``(N, 2)`` destination points.
        estimate_scale: Solve scale when true, otherwise fix it to one.

    Returns:
        ``(matrix, scale, angle_rad)`` of the source-to-destination transform.

    Raises:
        ValueError: ``degenerate_correspondences`` when the source collapses.
    """
    source_center = source.mean(axis=0)
    destination_center = destination.mean(axis=0)
    source_centered = source - source_center
    destination_centered = destination - destination_center
    variance = float(np.mean(np.sum(source_centered ** 2, axis=1)))
    if variance <= 1e-24:
        raise ValueError("degenerate_correspondences")
    covariance = destination_centered.T @ source_centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    orientation = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    rotation = u @ np.diag([1.0, orientation]) @ vt
    scale = 1.0
    if estimate_scale:
        scale = float(np.sum(singular) / variance)
    if not math.isfinite(scale) or scale <= 1e-12:
        raise ValueError("degenerate_correspondences")
    translation = destination_center - scale * (rotation @ source_center)
    matrix = np.array([
        [scale * rotation[0, 0], scale * rotation[0, 1], translation[0]],
        [scale * rotation[1, 0], scale * rotation[1, 1], translation[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    angle = math.atan2(rotation[1, 0], rotation[0, 0])
    return matrix, scale, angle


def _apply_matrix(matrix: Array, points: Array) -> Array:
    """Apply a 3x3 homogeneous matrix to ``(N, 2)`` points."""
    homogeneous = np.column_stack([points, np.ones(len(points))])
    mapped = homogeneous @ matrix.T
    return mapped[:, :2] / mapped[:, 2:3]


def _residuals(matrix: Array, source: Array, destination: Array) -> Array:
    """Return per-correspondence Euclidean residuals in destination units."""
    return np.linalg.norm(_apply_matrix(matrix, source) - destination, axis=1)


def _invalid_similarity(
    space: Space, reason: str, diagnostics: Optional[dict] = None,
) -> Observation[SimilarityValue]:
    """Build the invalid observation used by every estimator failure."""
    return invalid(space, reason, diagnostics or {})


def estimate_similarity(
    source_points_xy: Array,
    destination_points_xy: Array,
    *,
    source: Space,
    destination: Space,
    options: Optional[SimilarityOptions] = None,
) -> Observation[SimilarityValue]:
    """Estimate the proper similarity mapping source points onto destination points.

    Args:
        source_points_xy: Finite ``(N, 2)`` points in ``source``.
        destination_points_xy: Finite ``(N, 2)`` points in ``destination``.
        source: Space of the source correspondences.
        destination: Space of the destination correspondences.
        options: Estimator policy; defaults to least squares with a 3-unit
            residual ceiling.

    Returns:
        A valid observation carrying the mapping, scale, angle, every input
        residual and the inlier mask, or an invalid observation whose reason is
        one of ``degenerate_correspondences``, ``insufficient_correspondences``,
        ``insufficient_inliers`` or ``excessive_residual``.
    """
    options = options or SimilarityOptions()
    points_source, points_destination = _require_pairs(source_points_xy,
                                                       destination_points_xy)
    count = len(points_source)
    if count == 0:
        return _invalid_similarity(destination, "degenerate_correspondences")
    if count == 1:
        if not (options.allow_single_translation and options.minimum_inliers <= 1):
            return _invalid_similarity(destination, "insufficient_correspondences")
        delta = points_destination[0] - points_source[0]
        matrix = np.array([[1.0, 0.0, delta[0]], [0.0, 1.0, delta[1]], [0.0, 0.0, 1.0]])
        mapping = make_mapping(matrix, source=source, destination=destination,
                               kind="similarity")
        value = SimilarityValue(mapping=mapping, scale=1.0, angle_rad=0.0,
                                residuals=np.zeros(1, dtype=np.float64),
                                inliers=np.ones(1, dtype=bool), rms_residual=0.0)
        return observed(destination, value, {"control_count": 1})
    if count < options.minimum_inliers:
        return _invalid_similarity(destination, "insufficient_inliers")

    if options.method == "opencv_ransac":
        matrix, mask, diagnostics = _opencv_ransac_similarity(
            points_source, points_destination, options,
        )
        if matrix is None:
            return _invalid_similarity(destination, "insufficient_inliers",
                                       {**diagnostics, "stage": "ransac"})
    elif options.method == "ransac":
        matrix, mask, diagnostics = _ransac_similarity(
            points_source, points_destination, options,
        )
        if matrix is None:
            return _invalid_similarity(destination, "insufficient_inliers",
                                       {**diagnostics, "stage": "ransac"})
    else:
        try:
            matrix, _, _ = _solve_similarity(points_source, points_destination,
                                             options.estimate_scale)
        except ValueError as error:
            return _invalid_similarity(destination, str(error))
        residuals_all = _residuals(matrix, points_source, points_destination)
        if options.max_residual is not None and bool(
            (residuals_all > options.max_residual).any()
        ):
            return _invalid_similarity(
                destination, "excessive_residual",
                {"residuals": residuals_all,
                 "inliers": residuals_all <= options.max_residual,
                 "stage": "residual"},
            )
        mask = np.ones(count, dtype=bool)

    residuals = _residuals(matrix, points_source, points_destination)
    if options.max_residual is not None:
        mask = np.asarray(mask, dtype=bool) & (residuals <= options.max_residual)
    if int(mask.sum()) < options.minimum_inliers:
        return _invalid_similarity(destination, "insufficient_inliers",
                                   {"residuals": residuals, "inliers": mask,
                                    "stage": "residual"})
    scale = float(math.hypot(matrix[0, 0], matrix[1, 0]))
    angle = math.atan2(matrix[1, 0], matrix[0, 0])
    mapping = make_mapping(matrix, source=source, destination=destination, kind="similarity")
    rms = float(np.sqrt(np.mean(residuals[mask] ** 2)))
    value = SimilarityValue(mapping=mapping, scale=scale, angle_rad=angle,
                            residuals=residuals, inliers=mask, rms_residual=rms)
    diagnostics = {"residuals": residuals, "inliers": mask, "rms_residual": rms}
    return observed(destination, value, diagnostics)


def _opencv_ransac_similarity(
    source: Array, destination: Array, options: SimilarityOptions,
) -> Tuple[Optional[Array], Optional[Array], dict]:
    """Take OpenCV's robust hypotheses, then refit with this engine's solver.

    Args:
        source: ``(N, 2)`` source points.
        destination: ``(N, 2)`` destination points.
        options: RANSAC policy.

    Returns:
        ``(matrix, inlier_mask, diagnostics)``; ``(None, None, diagnostics)``
        when OpenCV found no model or too few inliers.
    """
    affine, mask = cv2.estimateAffinePartial2D(
        np.asarray(source, dtype=np.float32), np.asarray(destination, dtype=np.float32),
        method=cv2.RANSAC, ransacReprojThreshold=float(options.ransac_threshold),
        maxIters=int(options.max_iterations), confidence=float(options.confidence),
    )
    if affine is None or mask is None:
        return None, None, {"ransac_inliers": 0}
    inliers = np.asarray(mask).reshape(-1).astype(bool)
    diagnostics = {"ransac_inliers": int(inliers.sum())}
    if int(inliers.sum()) < options.minimum_inliers:
        return None, None, diagnostics
    matrix, _, _ = _solve_similarity(source[inliers], destination[inliers],
                                     options.estimate_scale)
    return matrix, inliers, diagnostics


def _ransac_similarity(
    source: Array, destination: Array, options: SimilarityOptions,
) -> Tuple[Optional[Array], Optional[Array], dict]:
    """Sample minimal pairs with a private RNG and refit on the best inliers.

    Args:
        source: ``(N, 2)`` source points.
        destination: ``(N, 2)`` destination points.
        options: RANSAC policy.

    Returns:
        ``(matrix, inlier_mask, diagnostics)``; ``(None, None, diagnostics)``
        when no sample produced a usable model.
    """
    generator = np.random.RandomState(options.random_seed % (2 ** 32))
    count = len(source)
    best_mask = None
    best_error = float("inf")
    best_matrix = None
    iterations = 0
    for _ in range(options.max_iterations):
        iterations += 1
        sample = generator.choice(count, size=2, replace=False)
        try:
            matrix, _, _ = _solve_similarity(source[sample], destination[sample],
                                             options.estimate_scale)
        except ValueError:
            continue
        residuals = _residuals(matrix, source, destination)
        mask = residuals <= options.ransac_threshold
        if int(mask.sum()) < 2:
            continue
        error = float(np.mean(residuals[mask] ** 2))
        if error < best_error:
            best_error = error
            best_mask = mask
            best_matrix = matrix
            inlier_ratio = float(mask.mean())
            if inlier_ratio >= 1.0:
                break
            required = math.log(1.0 - options.confidence) / max(
                math.log(1.0 - inlier_ratio ** 2), -1e18)
            if iterations >= required:
                break
    diagnostics = {"ransac_iterations": iterations}
    if best_matrix is None or best_mask is None:
        return None, None, diagnostics
    refined_matrix, _, _ = _solve_similarity(source[best_mask], destination[best_mask],
                                             options.estimate_scale)
    return refined_matrix, best_mask, diagnostics


def correct_alignment(
    initial_source_to_patch: Mapping2D,
    reference_controls_xy: Array,
    observed_controls_xy: Array,
    *,
    reference_patch: Space,
    control_ids: Tuple[str, ...],
    options: Optional[AlignmentOptions] = None,
) -> Observation[Mapping2D]:
    """Correct a nominal crop with matched control points.

    The control transform ``Q`` maps reference-patch points to the observed
    patch; the correction is therefore ``Q.inverse @ P`` (source image to
    reference patch), which fixes the historical ``Q @ P`` direction error.

    Args:
        initial_source_to_patch: Nominal mapping ``P`` from source to observed patch.
        reference_controls_xy: Finite ``(N, 2)`` controls in ``reference_patch``.
        observed_controls_xy: Finite ``(N, 2)`` controls in ``P.destination``.
        reference_patch: Space of the reference patch.
        control_ids: Non-empty unique identities of the matched controls.
        options: Business policy; defaults to three controls and ``fail``.

    Returns:
        A valid mapping from ``P.source`` to ``reference_patch``, or an invalid
        observation.  With ``rigid_fallback`` the nominal ``P`` matrix is
        returned unchanged but retargeted to ``reference_patch`` and flagged in
        diagnostics.
    """
    options = options or AlignmentOptions()
    reference_points = require_xy_array(reference_controls_xy, "reference_controls_xy")
    observed_points = require_xy_array(observed_controls_xy, "observed_controls_xy")
    if len(reference_points) != len(observed_points):
        raise contract_error("contract.invalid_shape",
                             "control point counts must match", "observed_controls_xy")
    if len(control_ids) != len(reference_points):
        raise contract_error("contract.invalid_shape",
                             "control_ids must describe every control pair",
                             "control_ids")
    if len(set(control_ids)) != len(control_ids) or any(not item for item in control_ids):
        raise contract_error("contract.invalid_parameter",
                             "control_ids must be non-empty and unique", "control_ids")

    diagnostics: dict = {"initial_mapping": initial_source_to_patch,
                         "controls": len(reference_points)}
    if len(reference_points) < options.minimum_controls:
        return _alignment_failure(initial_source_to_patch, reference_patch, options,
                                  "insufficient_controls", diagnostics)

    estimate = estimate_similarity(
        reference_points, observed_points,
        source=reference_patch, destination=initial_source_to_patch.destination,
        options=options.solver,
    )
    if not estimate.valid:
        diagnostics.update(estimate.diagnostics)
        return _alignment_failure(initial_source_to_patch, reference_patch, options,
                                  estimate.reason or "control_estimate_failed", diagnostics)

    control_mapping = estimate.value.mapping
    matrix = control_mapping.inverse_matrix @ initial_source_to_patch.matrix
    corrected = make_mapping(matrix, source=initial_source_to_patch.source,
                             destination=reference_patch, kind="similarity")
    diagnostics.update({"control_mapping": control_mapping,
                        "control_residuals": estimate.value.residuals})
    return observed(reference_patch, corrected, diagnostics)


def _alignment_failure(
    initial: Mapping2D, reference_patch: Space, options: AlignmentOptions,
    reason: str, diagnostics: dict,
) -> Observation[Mapping2D]:
    """Apply the declared failure policy to a control-correction failure."""
    if options.failure_policy == "rigid_fallback":
        fallback = make_mapping(initial.matrix, source=initial.source,
                                destination=reference_patch, kind="similarity")
        diagnostics = dict(diagnostics)
        diagnostics.update({"fallback_used": True, "fallback_reason": reason})
        return observed(reference_patch, fallback, diagnostics)
    diagnostics = dict(diagnostics)
    diagnostics["fallback_used"] = False
    return invalid(reference_patch, reason, diagnostics)


def patch_box_to_reference(
    box: Tuple[float, float, float, float, float],
    *,
    center: Tuple[float, float],
    size: Tuple[float, float],
    angle_deg: float,
) -> Tuple[float, float, float]:
    """Inverse of :func:`reference_box_to_patch`; used to redraw a saved model.

    Args:
        box: ``(center_row, center_col, height, width, angle_deg)`` in patch
            coordinates.
        center: Taught box centre, ``(row, col)``.
        size: Taught box size, ``(height, width)``.
        angle_deg: Taught box angle.

    Returns:
        ``(center_row, center_col, angle_deg)`` in reference-image coordinates.
    """
    from measure.rectify import build_forward_transform

    center_row, center_col, _height, _width, box_angle = box
    matrix = build_forward_transform(
        (float(center[0]), float(center[1])),
        (float(size[0]), float(size[1])),
        _crop_angle(float(angle_deg)),
    )
    x = float(center_col) * matrix[0, 0] + float(center_row) * matrix[0, 1] + matrix[0, 2]
    y = float(center_col) * matrix[1, 0] + float(center_row) * matrix[1, 1] + matrix[1, 2]
    return (float(y), float(x), float(box_angle) + float(angle_deg))
