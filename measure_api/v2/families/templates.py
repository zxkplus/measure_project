"""Portable template teaching and stateless pixel localization."""

from __future__ import annotations

import io
import json
import os
import threading
import zipfile
from collections import OrderedDict
from typing import Any, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
from pydantic import Field, model_validator

from measure.computation_types import (
    Space, invert_matrix, make_mapping, validate_mapping_matrix,
)
from measure.geometry_mapping import similarity_scale
from measure.rectify import ResampleOptions, patch_source_corners, warp_mapped
from measure.template_search import (
    PreparedSupport, SearchOptions, has_texture, new_variant_cache,
    search_support,
)
from measure_api.v2.errors import ServiceError
from measure_api.v2.files import ArtifactWriter
from measure_api.v2.models import (
    CalculationRequest, CoordinateMapping, FileDescriptor, FileReference,
    OutputSpec, Point, StrictModel,
)
from measure_api.v2.preprocessing import (
    Preprocessing, RawPreprocessing, apply_preprocessing, display_preview,
)
from measure_api.v2.registry import CalculationContext, Operation
from measure_api.v2.timing import counter, timed
from measure_api.v2.families.images import RotatedROI, encode_png, roi_to_patch_matrix


#: Bounded process-local cache of already validated template pixels.
#:
#: Worker processes are reused for many operations and every localization call
#: reloads the identical portable asset: unzip, ``np.load``, ``np.isfinite`` over
#: up to 6 Mpx and a rigid-mapping check.  Entry identity is
#: ``(path, modification time, size)``; a rewritten asset changes both, and
#: ``MEASURE_V2_TEMPLATE_CACHE=0`` disables the cache entirely.
_TEMPLATE_CACHE: "OrderedDict[Tuple[str, int, int], Tuple[np.ndarray, Any, Any]]" = (
    OrderedDict())
_TEMPLATE_CACHE_BYTES = 512 * 1024 * 1024
_TEMPLATE_CACHE_LOCK = threading.Lock()
_TEMPLATE_CACHE_STATE = {"bytes": 0}


class TemplateMetadata(StrictModel):
    """Versioned support and provenance of already processed numeric pixels."""

    schema_version: Literal["1.0"] = "1.0"
    format: Literal["measure-template"] = "measure-template"
    support_mode: Literal["tight_roi", "square_context"]
    support: RotatedROI
    anchor: Point
    preprocessing: Preprocessing
    source: FileReference
    source_to_support: CoordinateMapping
    dtype: Literal["float32", "uint8"]
    channels: Literal[1, 3]


class TemplateBuildRequest(CalculationRequest):
    """Teach a support rectangle and arbitrary reference-image anchor."""

    image: FileReference
    roi: RotatedROI
    anchor: Optional[Point] = None
    support_mode: Literal["tight_roi", "square_context"] = "tight_roi"
    preprocessing: Preprocessing = Field(default_factory=RawPreprocessing)
    output: OutputSpec


class TemplateBuildResult(StrictModel):
    """Portable numeric template and independent display preview."""

    metadata: TemplateMetadata
    template: FileReference
    artifacts: List[FileDescriptor]
    manifest: FileDescriptor


def coordinate_mapping(
    matrix: np.ndarray, source: str, destination: str,
) -> CoordinateMapping:
    """Declare forward and inverse similarity mappings in pixel-center frames.

    Args:
        matrix: Finite 3-by-3 forward transform in homogeneous xy coordinates.
        source: Coordinate-frame name in which the forward mapping receives its input.
        destination: Coordinate-frame name assigned to the transformed image or patch.

    Returns:
        Forward and inverse pixel-center similarity transforms with frame names.
    """
    return CoordinateMapping(source_frame=source, destination_frame=destination,
                             type="similarity", matrix=matrix.tolist(),
                             inverse_matrix=invert_matrix(matrix).tolist())


def _has_texture(pixels: np.ndarray) -> bool:
    return has_texture(pixels)


@timed("template_build")
def build_template(
    request: TemplateBuildRequest, context: CalculationContext,
) -> TemplateBuildResult:
    """Rectify support and atomically publish numeric pixels and metadata.

    Args:
        request: Supplied teaching image, support, preprocessing and output location.
        context: Verified shared-file boundaries and isolated operation identity.

    Returns:
        Portable template reference, metadata and committed artifact descriptors.
    """
    image, source = context.files.read_image(request.image)
    roi = request.roi
    if request.support_mode == "square_context":
        size = max(roi.width, roi.height)
        roi = roi.model_copy(update={"width": size, "height": size, "angle_degrees": 0})
    if roi.width * roi.height > context.settings.max_image_pixels:
        raise ServiceError("template.too_large", "Template support exceeds pixel limit")
    matrix = roi_to_patch_matrix(roi)
    placed = make_mapping(matrix, source=Space("source", "px"),
                          destination=Space("support", "px"), kind="affine")
    positions = patch_source_corners(placed, (roi.width, roi.height))
    if (positions[:, 0].min() < -1e-6 or positions[:, 1].min() < -1e-6
            or positions[:, 0].max() > image.shape[1] - 1 + 1e-6
            or positions[:, 1].max() > image.shape[0] - 1 + 1e-6):
        raise ServiceError("template.roi_outside", "Support must lie inside source image")
    processed = apply_preprocessing(image, request.preprocessing)
    pixels = warp_mapped(processed, placed, (roi.width, roi.height),
                         options=ResampleOptions(compute_valid_mask=False)).pixels
    if not _has_texture(pixels):
        raise ServiceError("template.uninformative", "Constant templates cannot localize targets")
    metadata = TemplateMetadata(
        support_mode=request.support_mode, support=roi,
        anchor=request.anchor or roi.center, preprocessing=request.preprocessing,
        source=source, source_to_support=coordinate_mapping(matrix, "reference", "support"),
        dtype=str(pixels.dtype), channels=1 if pixels.ndim == 2 else pixels.shape[2],
    )
    payload = io.BytesIO()
    np.savez_compressed(payload, pixels=pixels,
                        metadata=np.array(metadata.model_dump_json()))
    writer = ArtifactWriter(context.files, request.output, context.operation_id)
    artifacts, manifest = writer.commit([
        ("template.npz", "template", "npz", payload.getvalue()),
        ("preview.png", "preview", "png", encode_png(display_preview(pixels))),
    ])
    return TemplateBuildResult(
        metadata=metadata, template=artifacts[0].file, artifacts=artifacts, manifest=manifest,
    )


class TemplateInspectionRequest(CalculationRequest):
    """Inspect a supplied portable asset without engine registration."""

    template: FileReference


class TemplateInspectionResult(StrictModel):
    """Validated actual template metadata and file identity."""

    metadata: TemplateMetadata
    template: FileReference


def _template_cache_enabled() -> bool:
    """Report whether validated template pixels may be reused in this process.

    Returns:
        ``False`` when ``MEASURE_V2_TEMPLATE_CACHE`` names a disabled value.
    """
    value = os.getenv("MEASURE_V2_TEMPLATE_CACHE", "1").strip().lower()
    return value not in {"0", "false", "off", "no"}


def _template_cache_key(reference: FileReference, context: CalculationContext):
    """Return the cache identity of one template file, or ``None`` when unreadable."""
    try:
        path = context.files.resolve(reference)
        status = path.stat()
    except (OSError, ServiceError):
        return None
    return (str(path), int(status.st_mtime_ns), int(status.st_size))


def _template_cache_get(key):
    """Return cached ``(pixels, metadata, verified)`` for ``key``, refreshing its age."""
    with _TEMPLATE_CACHE_LOCK:
        entry = _TEMPLATE_CACHE.get(key)
        if entry is not None:
            _TEMPLATE_CACHE.move_to_end(key)
        return entry


def _template_cache_drop(key) -> None:
    """Forget one entry, keeping the byte budget accurate."""
    with _TEMPLATE_CACHE_LOCK:
        entry = _TEMPLATE_CACHE.pop(key, None)
        if entry is not None:
            _TEMPLATE_CACHE_STATE["bytes"] -= int(entry[0].nbytes)


def _template_cache_put(key, pixels: np.ndarray, metadata: TemplateMetadata,
                        verified: FileReference) -> None:
    """Publish one validated template while staying inside the byte budget."""
    size = int(pixels.nbytes)
    if size > _TEMPLATE_CACHE_BYTES:
        return
    with _TEMPLATE_CACHE_LOCK:
        previous = _TEMPLATE_CACHE.pop(key, None)
        if previous is not None:
            _TEMPLATE_CACHE_STATE["bytes"] -= int(previous[0].nbytes)
        while _TEMPLATE_CACHE and (
            _TEMPLATE_CACHE_STATE["bytes"] + size > _TEMPLATE_CACHE_BYTES
        ):
            _, evicted = _TEMPLATE_CACHE.popitem(last=False)
            _TEMPLATE_CACHE_STATE["bytes"] -= int(evicted[0].nbytes)
        _TEMPLATE_CACHE[key] = (pixels, metadata, verified)
        _TEMPLATE_CACHE_STATE["bytes"] += size


@timed("template_load")
def load_template(
    reference: FileReference, context: CalculationContext,
) -> Tuple[np.ndarray, TemplateMetadata, FileReference]:
    """Validate safe non-pickle payloads and actual bounded pixels.

    A template already validated in this worker process for the same file
    identity is returned without re-reading, re-hashing, decompressing or
    re-scanning several million pixels.

    Args:
        reference: Upstream-owned portable asset file reference.
        context: Verified shared-file access and deployment size limits.

    Returns:
        Processed pixels, validated metadata and verified content identity.
    """
    key = _template_cache_key(reference, context) if _template_cache_enabled() else None
    if key is not None:
        cached = _template_cache_get(key)
        if cached is not None:
            pixels, metadata, verified = cached
            expected = reference.sha256
            if expected is None or expected.lower() == str(verified.sha256).lower():
                counter("template_cache_hit")
                return pixels, metadata, verified
            _template_cache_drop(key)
    if key is not None:
        counter("template_cache_miss")
    data, verified = context.files.read_bytes(reference)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if set(archive.namelist()) != {"pixels.npy", "metadata.npy"}:
                raise ValueError("Unexpected members")
            expanded_size = sum(item.file_size for item in archive.infolist())
            if expanded_size > context.settings.max_input_bytes:
                raise ValueError("Uncompressed template exceeds configured limit")
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            metadata = TemplateMetadata.model_validate_json(str(archive["metadata"].item()))
            pixels = archive["pixels"].copy()
        height, width = pixels.shape[:2]
        channels = 1 if pixels.ndim == 2 else pixels.shape[2] if pixels.ndim == 3 else 0
        if (width != metadata.support.width or height != metadata.support.height
                or channels != metadata.channels or str(pixels.dtype) != metadata.dtype
                or width * height > context.settings.max_image_pixels
                or not np.isfinite(pixels).all() or not _has_texture(pixels)):
            raise ValueError("Invalid template pixels")
        matrix = np.array(metadata.source_to_support.matrix)
        inverse = np.array(metadata.source_to_support.inverse_matrix)
        if inverse.shape != (3, 3) or not np.allclose(matrix @ inverse, np.eye(3), atol=1e-6):
            raise ValueError("Invalid template mapping")
        # The support mapping must be a rigid (unit-scale) rectification.
        validate_mapping_matrix(matrix, "similarity")
        if abs(float(similarity_scale(matrix)) - 1.0) > 1e-6:
            raise ValueError("Template support mapping must be a rigid rectification")
    except (ValueError, TypeError, KeyError, IndexError, OSError, zipfile.BadZipFile) as error:
        raise ServiceError("template.invalid", "Invalid or incompatible template asset") from error
    # Cached pixels are shared by reference: never allow a downstream stage to mutate them.
    pixels.setflags(write=False)
    if key is not None:
        _template_cache_put(key, pixels, metadata, verified)
    return pixels, metadata, verified


def inspect_template(
    request: TemplateInspectionRequest, context: CalculationContext,
) -> TemplateInspectionResult:
    """Inspect actual portable metadata and pixels.

    Args:
        request: Typed inspect a supplied portable asset without engine registration.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Validated actual template metadata and file identity.
    """
    _, metadata, verified = load_template(request.template, context)
    return TemplateInspectionResult(metadata=metadata, template=verified)


def default_fine_policy() -> str:
    """Return the deployment default for pyramid fine-search locality.

    Returns:
        ``MEASURE_V2_TEMPLATE_FINE_POLICY`` when it names a known policy, otherwise
        ``"neighborhood"``. Set it to ``"whole"`` to restore the pre-change
        full-search-area rescans for every request that omits the field.
    """
    value = os.getenv("MEASURE_V2_TEMPLATE_FINE_POLICY", "").strip().lower()
    return value if value in {"neighborhood", "whole"} else "neighborhood"


def default_fine_candidates() -> Optional[int]:
    """Return the deployment default for how many neighborhoods a fine search refines.

    The coarse stage keeps every peak (``max_matches=0``) so a true target is
    never dropped by a global top-five cut, and the fine stage then rescans all
    of them at full resolution.  Bounding that set is a substantial saving on a
    symmetric part searched over 360 degrees, but it is a cost/accuracy
    trade-off that must be validated per model: equal-looking coarse peaks can
    rank within a hundredth of each other, and a cut can then report a
    different valid rotation than the full rescan (observed on the imported
    GUI-template acceptance case, where a 180 degree pose flipped -145 to
    -140).

    Returns:
        ``MEASURE_V2_TEMPLATE_FINE_CANDIDATES`` when it names a positive bound,
        otherwise ``None`` (refine every neighborhood, the historical behaviour).
    """
    value = os.getenv("MEASURE_V2_TEMPLATE_FINE_CANDIDATES", "").strip().lower()
    if value.isdigit() and int(value) > 0:
        return int(value)
    return None


#: Pose-grid concurrency used when the operator configures nothing.
DEFAULT_SEARCH_THREADS = 16
#: Hard ceiling on pose-grid concurrency, however configured.
MAX_SEARCH_THREADS = 16


def search_threads() -> int:
    """Return how many pose variants one operation may evaluate concurrently.

    Pose variants share the search window and differ only by support rotation,
    so splitting them across threads is a pure speed-up: recorded values are
    identical at any thread count, which is what the pose-grid determinism test
    pins. The unconfigured default is parallel because the alternative was
    leaving most of the machine idle - single-threaded workers gain ~4.8x at
    16 pose threads on a rotation search.

    Returns:
        ``MEASURE_V2_SEARCH_THREADS`` when it parses, bounded to
        ``1..MAX_SEARCH_THREADS``. Unset or unparseable falls back to
        ``DEFAULT_SEARCH_THREADS``, lowered to the machine's CPU count when that
        is smaller, and never below ``1``. Each compute worker gets this many
        pose threads, so keep ``max_workers * search_threads()`` inside the
        physical core count.
    """
    configured = os.getenv("MEASURE_V2_SEARCH_THREADS", "").strip()
    if configured:
        try:
            return max(1, min(int(configured), MAX_SEARCH_THREADS))
        except ValueError:
            pass  # An unusable value is treated as unconfigured.
    machines = os.cpu_count() or MAX_SEARCH_THREADS
    return max(1, min(DEFAULT_SEARCH_THREADS, machines))


class SearchRegion(StrictModel):
    """Axis-aligned inspection search window, in full image pixels."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class SearchExpect(StrictModel):
    """Predicted target centre the server derives a search window around.

    The prediction is advisory: it is only consulted when the request omits an
    explicit ``region``. The derived window is the template's bounding box grown
    by ``2 * margin_px`` and centred on this point, then clamped into the image.
    """

    x: float
    y: float
    margin_px: int = Field(default=60, ge=0, le=2048)


class TemplateSearch(StrictModel):
    """NCC localization controls, angles clockwise and scales dimensionless."""

    score_threshold: float = Field(default=0.7, ge=0, le=1)
    max_matches: int = Field(default=1, ge=0, le=1000)
    overlap: float = Field(default=0.3, ge=0, lt=1)
    region: Optional[SearchRegion] = None
    #: Server-derived alternative to ``region``: an expected centre and a margin.
    #: Explicit ``region`` always wins over this prediction.
    expect: Optional[SearchExpect] = None
    #: Guardrail for a located centre that sits within the template's half extent
    #: of the applied window edge: reject the result (default) or keep it and
    #: report ``region_clipped`` in the diagnostics.
    on_clipped: Literal["reject", "flag"] = "reject"
    subpixel: bool = True
    angle_min: float = Field(default=0, ge=-360, le=360)
    angle_max: float = Field(default=0, ge=-360, le=360)
    angle_step: float = Field(default=1, gt=0, le=360)
    scale_min: float = Field(default=1, gt=0, le=10)
    scale_max: float = Field(default=1, gt=0, le=10)
    scale_step: float = Field(default=0.02, gt=0, le=10)
    coarse_fine: bool = False
    coarse_score_threshold: float = Field(default=0.3, ge=0, le=1)
    coarse_angle_step: float = Field(default=5, gt=0, le=360)
    coarse_scale_step: float = Field(default=0.1, gt=0, le=10)
    # Public field names are part of the v2 request contract and stay as they
    # were published; the engine calls the same quantities decimate_exponent and
    # coarse_template_side. The mapping happens here and nowhere else.
    pyramid_levels: int = Field(default=0, ge=0, le=8)
    pyramid_max_template_size: int = Field(default=128, ge=8, le=32768)
    # Halcon's second NumLevels value: the coarsest level at which a match is
    # still verified. 0 (default) verifies at full resolution, preserving the
    # published behaviour. Setting it equal to pyramid_levels keeps verification
    # at the coarse resolution, which for a single-pose search lets the engine
    # take the coarse peak straight to full resolution without a second scan.
    pyramid_verify_levels: int = Field(default=0, ge=0, le=8)
    # None resolves to MEASURE_V2_TEMPLATE_FINE_POLICY (default "neighborhood").
    fine_search_policy: Optional[Literal["neighborhood", "whole"]] = None
    # Translation freedom, in pixels, on *each* side of the refinement window:
    # the engine sizes that window from the rotated variant's bounding box plus
    # twice this value, so it is exactly how far the coarse centre may be wrong.
    fine_search_expand_px: int = Field(default=24, ge=0, le=4096)
    # None refines every coarse neighborhood (the pre-change cost); a positive
    # bound is a cost/accuracy trade-off validated per model.
    fine_candidates: Optional[int] = Field(default=None, ge=1, le=1000)
    # "dense" keeps the request's angle grid; "hierarchical" samples the same
    # window coarsely and refines only around its best pose.
    fine_angle_policy: Literal["dense", "hierarchical"] = "dense"
    # Halcon's Metric: "use_polarity" requires the part to keep its contrast,
    # "ignore_global_polarity" also accepts a globally inverted one.
    metric: Literal["use_polarity", "ignore_global_polarity"] = "use_polarity"
    # Which matcher runs. "ncc" correlates preprocessed intensity; "shape"
    # correlates edge gradient directions, which is much cheaper when the
    # support nearly fills the frame. The two report scores on different scales,
    # so a threshold calibrated for one does not transfer to the other.
    algorithm: Literal["ncc", "shape"] = "ncc"
    # Shape-only: gradient magnitude below which a pixel is not an edge point.
    # 0 derives the floor from the support's own magnitude distribution.
    min_contrast: float = Field(default=0.0, ge=0, le=255)

    def resolved_fine_policy(self) -> str:
        """Return the effective fine-search policy for this request.

        Returns:
            ``"neighborhood"`` (bounded local rescans) or ``"whole"`` (legacy
            full-search-area rescans).
        """
        return self.fine_search_policy or default_fine_policy()

    def resolved_fine_candidates(self) -> Optional[int]:
        """Return how many coarse neighborhoods the fine stage may refine.

        Every coarse neighborhood was previously rescanned at full resolution
        even when ``max_matches`` asked for one target: a symmetric part under a
        360 degree search produced six windows and 126 full-resolution
        correlations for a single result.

        Returns:
            An upper bound on refined neighborhoods, or ``None`` to refine all.
        """
        if self.max_matches == 0:
            return None
        if self.fine_candidates is not None:
            return self.fine_candidates
        return default_fine_candidates()

    @model_validator(mode="after")
    def validate_search(self) -> TemplateSearch:
        """Reject reversed or unbounded pose grids before execution.

        Returns:
            This search definition after bounding its angle/scale pose grid.
        """
        if self.angle_min > self.angle_max or self.scale_min > self.scale_max:
            raise ValueError("Pose search ranges must be increasing")
        count = ((self.angle_max - self.angle_min) / self.angle_step + 2) * (
            (self.scale_max - self.scale_min) / self.scale_step + 2
        )
        if count > 20000:
            raise ValueError("Pose grid exceeds 20000 variants")
        if self.coarse_fine and (self.coarse_angle_step < self.angle_step
                                 or self.coarse_scale_step < self.scale_step):
            raise ValueError("Coarse steps must be at least fine steps")
        return self


#: Margin used by the advisory ``suggested_region``: the template's bounding box
#: plus this many pixels on every side. Matches the documented recommendation so
#: a client can feed the suggestion straight back as ``expect``.
SUGGESTED_REGION_MARGIN_PX = 60

#: Historical spelling of ``template.region_outside``. The service emits the new,
#: self-describing code; this alias lets clients that still key on the old token
#: translate it without breaking.
REGION_OUTSIDE_LEGACY_CODE = "template.search_outside"

#: Detail keys published by each region-contract error, in payload order.
#:
#: The API reference generator derives its error catalogue from this mapping, so
#: a new detail key cannot ship without the generated documentation noticing it.
REGION_ERROR_DETAIL_KEYS: Dict[str, Tuple[str, ...]] = {
    "template.region_too_small": ("template", "region", "minimum"),
    "template.region_outside": ("image", "region", "maximum", "legacy_code"),
    "template.region_clipped": ("center", "region", "half_extent"),
}


def _advised_region(center_x: float, center_y: float, margin_px: int,
                    image_width: int, image_height: int,
                    template_width: int, template_height: int) -> SearchRegion:
    """Derive a clamped window from a predicted centre and a per-side margin.

    The window is ``template + 2 * margin`` in each axis, capped to the image so
    that an oversized suggestion still names a real window, then clamped inside
    the image.

    Args:
        center_x: Predicted target centre column, in full image pixels.
        center_y: Predicted target centre row, in full image pixels.
        margin_px: Free space wanted on each side of the template bounding box.
        image_width: Inspection image width in pixels.
        image_height: Inspection image height in pixels.
        template_width: Support (template) width in pixels.
        template_height: Support (template) height in pixels.

    Returns:
        The derived, image-clamped search window.
    """
    width = min(image_width, template_width + 2 * margin_px)
    height = min(image_height, template_height + 2 * margin_px)
    x = int(min(max(center_x - width / 2.0, 0.0), max(image_width - width, 0)))
    y = int(min(max(center_y - height / 2.0, 0.0), max(image_height - height, 0)))
    return SearchRegion(x=x, y=y, width=width, height=height)


def _resolve_region(options: TemplateSearch, image_width: int, image_height: int,
                    template_width: int, template_height: int,
                    ) -> Tuple[SearchRegion, str]:
    """Resolve the search window with ``request > expect > full image`` priority.

    Args:
        options: Request search controls carrying an optional region or expectation.
        image_width: Inspection image width in pixels.
        image_height: Inspection image height in pixels.
        template_width: Support (template) width in pixels.
        template_height: Support (template) height in pixels.

    Returns:
        The effective window and its source, ``"request"``, ``"derived"`` or
        ``"full"``.
    """
    if options.region is not None:
        return options.region, "request"
    if options.expect is not None:
        return _advised_region(
            options.expect.x, options.expect.y, options.expect.margin_px,
            image_width, image_height, template_width, template_height,
        ), "derived"
    return SearchRegion(x=0, y=0, width=image_width, height=image_height), "full"


def _validate_region(region: SearchRegion, image_width: int, image_height: int,
                     template_width: int, template_height: int) -> None:
    """Reject windows that leave the image or cannot hold the template.

    Args:
        region: Effective search window, in full image pixels.
        image_width: Inspection image width in pixels.
        image_height: Inspection image height in pixels.
        template_width: Support (template) width in pixels.
        template_height: Support (template) height in pixels.

    Raises:
        ServiceError: ``template.region_outside`` with the maximum window that
            still fits at the requested position, or ``template.region_too_small``
            with the template size as the minimum.
    """
    if region.x + region.width > image_width or region.y + region.height > image_height:
        raise ServiceError(
            "template.region_outside", "Search region lies outside image", 422,
            details={
                "image": [image_width, image_height],
                "region": [region.x, region.y, region.width, region.height],
                # The maximum window that still fits at this origin, clamped to
                # zero: an origin already beyond the image has no positive room,
                # and a negative "maximum" would read as a usable window.
                "maximum": [max(0, image_width - region.x),
                            max(0, image_height - region.y)],
                # Compatibility alias: clients written against the old spelling
                # can still recognize the same condition without guessing. The
                # service deliberately emits only the new code (no dual codes).
                "legacy_code": REGION_OUTSIDE_LEGACY_CODE,
            },
        )
    if region.width < template_width or region.height < template_height:
        raise ServiceError(
            "template.region_too_small",
            "Search region is smaller than the template", 422,
            details={
                "template": [template_width, template_height],
                "region": [region.width, region.height],
                "minimum": [template_width, template_height],
            },
        )


def _projected_half_extents(matrix: np.ndarray, width: int, height: int,
                            ) -> Tuple[float, float]:
    """Return the support's window-axis half extents at one located pose.

    The support is a ``width`` by ``height`` rectangle, so the half extents of its
    axis-aligned bounding box after the pose transform are exact: a rotated
    support is covered conservatively without rejecting one that lies fully
    inside the window. At zero rotation and unit scale these reduce to
    ``width / 2`` and ``height / 2``.

    Args:
        matrix: Support-to-window affine transform for the located match.
        width: Support width in pixels.
        height: Support height in pixels.

    Returns:
        ``(half_width, half_height)`` of the transformed support bounding box.
    """
    linear = matrix[:2, :2]
    return (float((abs(linear[0, 0]) * width + abs(linear[0, 1]) * height) / 2.0),
            float((abs(linear[1, 0]) * width + abs(linear[1, 1]) * height) / 2.0))


def _window_clipped(center_x: float, center_y: float, region: SearchRegion,
                    half_width: float, half_height: float) -> bool:
    """Report whether a located centre sits too close to the window edge.

    The criterion is deterministic: the projected support bounding box must stay
    more than 2 px away from every window edge. The half extents come from the
    located pose, so a rotated support is covered conservatively while a support
    that is genuinely fully inside the window is not rejected. The published
    ``half_extent`` is the larger of the two, matching the documented
    ``max(template width, template height) / 2`` bound at zero rotation.

    Args:
        center_x: Located template centre column, in full image pixels.
        center_y: Located template centre row, in full image pixels.
        region: Applied search window, in full image pixels.
        half_width: Projected support half width in window pixels.
        half_height: Projected support half height in window pixels.

    Returns:
        ``True`` when the support may have been cut by the window.
    """
    left = center_x - region.x
    right = region.width - left
    top = center_y - region.y
    bottom = region.height - top
    return (min(left, right) <= half_width + 2
            or min(top, bottom) <= half_height + 2)


class TemplateMatchRequest(TemplateInspectionRequest):
    """Find independent target poses in one committed inspection image."""

    image: FileReference
    search: TemplateSearch = Field(default_factory=TemplateSearch)


class TemplateMatch(StrictModel):
    """A target pose with reference-to-inspection and support-to-inspection maps."""

    target_id: str
    center: Point
    anchor: Point
    angle_degrees: float
    scale: float
    score: float
    mapping: CoordinateMapping
    support_mapping: CoordinateMapping


class TemplateMatchResult(StrictModel):
    """Fresh match observations; failed localization contains no stale geometry."""

    valid: bool
    reason: Optional[str] = None
    image: FileReference
    template: FileReference
    matches: List[TemplateMatch]
    diagnostics: dict = Field(default_factory=dict)


_SHARED_VARIANT_CACHE = None


def shared_variant_cache():
    """Return the process-wide rendered-variant cache, creating it once.

    Returns:
        A budgeted cache shared by every request in this process, or ``None``
        when ``MEASURE_TEMPLATE_VARIANT_CACHE_BYTES`` disables it.
    """
    global _SHARED_VARIANT_CACHE
    if _SHARED_VARIANT_CACHE is None:
        _SHARED_VARIANT_CACHE = new_variant_cache()
    return _SHARED_VARIANT_CACHE


def _engine_support(pixels: np.ndarray, metadata: TemplateMetadata,
                    identity: str = "") -> PreparedSupport:
    """Express a loaded portable template as the engine's immutable support.

    A template asset already holds the processed support pixels and the
    reference-to-support mapping, so the engine takes that support directly
    instead of re-cropping a reference image. The anchor has to move into support
    coordinates: the asset stores it where it was taught (the reference frame),
    while every reported pose is relative to the support.

    Matching runs on one intensity plane, so a colour support is reduced to luma
    here exactly as the engine reduces the inspection image.

    Args:
        pixels: Processed support pixels from the asset.
        metadata: Support provenance, anchor and preprocessing description.

    Returns:
        A prepared support in pixel-centre coordinates.
    """
    support = pixels if pixels.ndim == 2 else cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    height, width = support.shape[:2]
    matrix = np.array(metadata.source_to_support.matrix, dtype=np.float64)
    anchor = matrix @ np.array([metadata.anchor.x, metadata.anchor.y, 1.0])
    return PreparedSupport(
        pixels=np.ascontiguousarray(support, dtype=np.float32),
        valid_mask=np.ones((height, width), dtype=bool),
        anchor_support=(float(anchor[0]), float(anchor[1])),
        support_to_reference=None,
        reference_space=None,
        support_space=Space("support", "px"),
        mask=None,
        origin="pixel_center",
        # A process-wide cache keyed by (support identity, pose): rendered
        # variants are pure functions of the support and the pose, so a frame
        # sequence of one template reuses them across calls. The budget
        # (MEASURE_TEMPLATE_VARIANT_CACHE_BYTES, 0 disables) bounds memory.
        # Shared across calls only when the support carries a stable identity;
        # callers that build a support without a digest keep the per-request
        # cache so two different supports of the same shape cannot collide.
        variant_cache=shared_variant_cache() if identity else new_variant_cache(),
        identity=identity,
    )


def _engine_options(options: TemplateSearch, *, algorithm: str,
                    radius_px: float, budget_bytes: int = 0) -> SearchOptions:
    """Translate the published search controls into the engine's policy object.

    This is the only place the two vocabularies meet: degrees to radians,
    ``pyramid_levels`` to ``decimate_exponent``, ``overlap`` to ``max_overlap``.
    Both matchers share it, so no control can apply to one algorithm and not the
    other.

    Args:
        options: Request search controls, in degrees.
        algorithm: ``"ncc"`` or ``"shape"``.
        radius_px: Half-side of a full-resolution refinement window. A value as
            large as the search area expresses the legacy "whole" policy.
        budget_bytes: Worker memory limit the pose grid may occupy; zero keeps
            the engine's uncapped behaviour.

    Returns:
        The engine policy for this request.
    """
    return SearchOptions(
        score_threshold=float(options.score_threshold),
        max_matches=int(options.max_matches),
        max_overlap=float(options.overlap),
        subpixel=bool(options.subpixel),
        coarse_fine=bool(options.coarse_fine),
        coarse_score_threshold=float(options.coarse_score_threshold),
        coarse_angle_step_rad=float(np.deg2rad(options.coarse_angle_step)),
        coarse_scale_step=float(options.coarse_scale_step),
        angle_min_rad=float(np.deg2rad(options.angle_min)),
        angle_max_rad=float(np.deg2rad(options.angle_max)),
        angle_step_rad=float(np.deg2rad(options.angle_step)),
        scale_min=float(options.scale_min),
        scale_max=float(options.scale_max),
        scale_step=float(options.scale_step),
        decimate_exponent=int(options.pyramid_levels),
        coarse_template_side=int(options.pyramid_max_template_size),
        min_verify_level=int(options.pyramid_verify_levels),
        fine_search_radius_px=float(radius_px),
        fine_candidates=options.resolved_fine_candidates(),
        algorithm=algorithm,
        min_contrast=float(options.min_contrast),
        metric=str(options.metric),
        search_threads=search_threads(),
        memory_budget_bytes=int(budget_bytes),
    )


def locate_support(pixels: np.ndarray, metadata: TemplateMetadata,
                   search: np.ndarray, options: TemplateSearch, *,
                   budget_bytes: int = 0, identity: str = ""):
    """Run the shared search for either matcher and report what it planned.

    Args:
        pixels: Rectified support pixels.
        metadata: Support provenance, anchor and preprocessing description.
        search: Preprocessed search area (the request's region crop).
        options: Request search controls.
        budget_bytes: Worker memory limit the pose grid may occupy; zero keeps
            the engine's uncapped behaviour.

    Returns:
        ``(observation, policy, ignored_fields)`` where ``policy`` is the
        effective fine-search policy and ``ignored_fields`` lists the request
        controls the shared orchestration cannot honour.
    """
    algorithm = "shape" if options.algorithm == "shape" else "ncc"
    policy = options.resolved_fine_policy()
    # The refinement window must still hold the support whole, so "whole" is a
    # radius as large as the search area. The engine then reports the window it
    # really used rather than one this layer only assumed.
    radius = (float(max(search.shape)) if policy == "whole"
              else float(options.fine_search_expand_px))
    found = search_support(
        np.ascontiguousarray(search), _engine_support(pixels, metadata, identity),
        _engine_options(options, algorithm=algorithm, radius_px=radius,
                        budget_bytes=budget_bytes),
        image_space=Space("inspection", "px"))
    counter("ncc_evaluations",
            float(found.diagnostics.get("ncc_evaluations", 0) or 0))
    counter("fine_neighborhoods",
            float(found.diagnostics.get("fine_neighborhoods_available", 0) or 0))
    ignored: List[str] = []
    if policy != "neighborhood":
        ignored.append("fine_search_policy")
    if options.fine_angle_policy != "dense":
        ignored.append("fine_angle_policy")
    return found, policy, ignored


def _engine_diagnostics(found, options: TemplateSearch, *, algorithm: str,
                        factor: float, policy: str, ignored: List[str],
                        preprocessing: str, region: SearchRegion,
                        region_source: str, region_clipped: bool,
                        suggested_region: Optional[SearchRegion]) -> dict:
    """Publish the shared orchestration's own account of the search.

    The plan is translated, never re-derived: every count and every window here
    was reported by the stage that did the work, so a diagnostic cannot claim a
    scan that did not happen.

    Args:
        found: The engine's observation carrying its diagnostics.
        options: Request search controls.
        algorithm: ``"ncc"`` or ``"shape"``.
        factor: Decimation factor implied by the pyramid controls.
        policy: Effective fine-search policy.
        ignored: Request controls the shared orchestration could not honour.
        preprocessing: Preprocessing preset name from the template asset.
        region: Window that was actually searched, in full image pixels.
        region_source: ``"request"``, ``"derived"`` or ``"full"``.
        region_clipped: Guardrail conclusion for this search.
        suggested_region: Advisory next-frame window, or ``None`` without a match.

    Returns:
        The response diagnostics for this match.
    """
    report = dict(found.diagnostics)
    decimated = factor < 1.0 - 1e-12
    if algorithm == "shape":
        resample = "shape"
    else:
        resample = "blur" if decimated else "none"
    fine_positions = int(report.get("fine_positions", 0) or 0)
    radius = report.get("fine_search_radius")
    plan = {
        "resample": resample,
        "search_strategy": str(report.get("search_strategy", "two_stage")),
        "coarse_poses": int(report.get("coarse_poses", 0) or 0),
        "fine_poses_per_neighborhood": int(
            report.get("fine_poses_per_neighborhood", 0) or 0),
        "neighborhoods_available": int(
            report.get("fine_neighborhoods_available", fine_positions) or 0),
        "neighborhoods_refined": int(
            report.get("fine_neighborhoods", fine_positions) or 0),
        "fine_candidates": options.fine_candidates,
        "fine_angle_policy": options.fine_angle_policy,
        # The edge-direction search evaluates poses sequentially, so reporting
        # the configured pose-thread count there would claim parallelism that
        # does not happen. For NCC the engine's own report says how many threads
        # it actually ran: the configured count can be lowered by the memory
        # budget, and reporting the configuration would hide that.
        "threads": (1 if algorithm == "shape" else int(
            report.get("pose_threads_effective", search_threads()) or 1)),
        # Region diagnostics describe the window that was really searched, not
        # the request: a derived window is clamped and the source says why.
        "region_source": region_source,
        "region_applied": {
            "x": region.x, "y": region.y,
            "width": region.width, "height": region.height,
        },
        "region_clipped": bool(region_clipped),
        "suggested_region": None if suggested_region is None else {
            "x": suggested_region.x, "y": suggested_region.y,
            "width": suggested_region.width, "height": suggested_region.height,
        },
        "ignored_fields": list(ignored),
    }
    diagnostics = {
        "pyramid_scale": float(factor),
        "preprocessing": preprocessing,
        "metric_frame": "inspection",
        "normalization_recovers_size": True,
        "algorithm": algorithm,
        "search_plan": plan,
        "fine_search": {
            "policy": policy,
            # The "whole" policy has no neighbourhood extent to report: its
            # radius is simply "as wide as the search area", and the windows
            # below already say how far that reached.
            "neighborhood_radius": (
                None if policy == "whole" or radius is None else float(radius)),
            "expand_px": options.fine_search_expand_px,
            "windows": list(report.get("fine_windows", ()) or ()),
            "skipped_poses": [],
            "bounded_outside": bool(report.get("bounded_outside", False)),
        },
        "verify_level": int(report.get("verify_level", 0) or 0),
        "pose_workspace_bytes": int(report.get("pose_workspace_bytes", 0) or 0),
        "pose_memory_estimate_bytes": int(
            report.get("pose_memory_estimate_bytes", 0) or 0),
        "pose_memory_budget_bytes": int(report.get("pose_memory_budget_bytes", 0) or 0),
        "unavailable_variant_count": int(
            report.get("unavailable_variant_count", 0) or 0),
        "ambiguous": bool(report.get("ambiguous", False)),
    }
    for key in ("rival_count", "runner_up_score", "runner_up_distance_px",
                "shape_scale_fallback", "shape_support_too_large"):
        if key in report:
            diagnostics[key] = report[key]
    return diagnostics



#: Process-wide cache of decoded-plus-preprocessed inspection images. The same
#: capture is scanned by several calls (frame sequences, localization repeats),
#: and re-running CLAHE on a 12-20 MP frame cost more than the correlation
#: itself. Keys carry the asset sha256, so a re-captured frame never reuses a
#: stale entry. Set MEASURE_V2_PREPROCESSED_CACHE_BYTES=0 to disable it.
_PREPROCESSED_CACHE: "OrderedDict[Tuple[str, str, str, str], np.ndarray]" = OrderedDict()
_PREPROCESSED_LOCK = threading.Lock()
_PREPROCESSED_USED = 0


def _preprocessed_bytes() -> int:
    """Return the byte budget of the preprocessed-image cache.

    Returns:
        Non-negative budget; ``0`` disables caching.
    """
    configured = os.getenv("MEASURE_V2_PREPROCESSED_CACHE_BYTES", "").strip()
    if configured:
        try:
            return max(0, int(configured))
        except ValueError:
            pass
    return 512 * 1024 * 1024


def _preprocessed_image(image: np.ndarray, image_ref, preprocessing) -> np.ndarray:
    """Return the preprocessed inspection image, reusing a cached copy when possible.

    Args:
        image: Decoded source pixels.
        image_ref: Verified reference carrying the asset identity.
        preprocessing: Typed preset applied to the image.

    Returns:
        Processed pixels; the cached array is read-only by convention.
    """
    budget = _preprocessed_bytes()
    if budget <= 0:
        return apply_preprocessing(image, preprocessing)
    spec = json.dumps(preprocessing.model_dump(mode="json"), sort_keys=True, default=str)
    key = (str(image_ref.root), str(image_ref.path), image_ref.sha256 or "", spec)
    with _PREPROCESSED_LOCK:
        cached = _PREPROCESSED_CACHE.get(key)
        if cached is not None:
            _PREPROCESSED_CACHE.move_to_end(key)
            return cached
    processed = np.ascontiguousarray(apply_preprocessing(image, preprocessing))
    size = int(processed.nbytes)
    global _PREPROCESSED_USED
    with _PREPROCESSED_LOCK:
        if size <= budget:
            while _PREPROCESSED_USED + size > budget and _PREPROCESSED_CACHE:
                _, evicted = _PREPROCESSED_CACHE.popitem(last=False)
                _PREPROCESSED_USED -= int(evicted.nbytes)
            _PREPROCESSED_CACHE[key] = processed
            _PREPROCESSED_USED += size
    return processed


def match_template(
    request: TemplateMatchRequest, context: CalculationContext,
) -> TemplateMatchResult:
    """Locate the support with the engine's shared orchestration.

    Both matchers and both fine-search policies go through the same call, so the
    pose grid, the pyramid, the neighbourhood refinement and the suppression
    policy have one implementation and cannot drift between algorithms.

    Args:
        request: Supplied template/image and explicit pose/search controls.
        context: Verified shared-file boundaries for this calculation.

    Returns:
        Fresh matches with anchors, scores and invertible frame mappings.
    """
    pixels, metadata, template = load_template(request.template, context)
    image, image_ref = context.files.read_image(request.image)
    processed = _preprocessed_image(image, image_ref, metadata.preprocessing)
    options = request.search
    height, width = pixels.shape[:2]
    image_height, image_width = image.shape[:2]
    region, region_source = _resolve_region(
        options, image_width, image_height, width, height)
    # "Unwindowed" is a property of the applied coordinates, not of where the
    # window came from. The legacy path (both region and expect omitted) and an
    # explicit whole-image region are bit-for-bit equivalent (§3.6), so both are
    # exempt from the size checks and both go to the engine: a support larger
    # than the image then yields HTTP 200 / valid=false /
    # reason="support_exceeds_search_area", exactly as before the region
    # contract. The same predicate drives the clipping guard below.
    is_full_window = (region.x, region.y, region.width, region.height) == (
        0, 0, image_width, image_height)
    if not is_full_window:
        _validate_region(region, image_width, image_height, width, height)
    search = processed[region.y:region.y + region.height, region.x:region.x + region.width]
    if options.algorithm != "shape":
        # One contiguous float copy for the whole call: the correlation stage used
        # to repeat this conversion for every variant.
        search = np.ascontiguousarray(search, dtype=np.float32)
    if search.ndim != pixels.ndim or (search.ndim == 3 and search.shape[2] != pixels.shape[2]):
        raise ServiceError("template.channels_mismatch", "Template and image channels must agree")
    found, policy, ignored = locate_support(
        pixels, metadata, search, options,
        budget_bytes=int(context.settings.max_worker_memory_bytes),
        identity=str(request.template.sha256 or ""))
    if found.reason == "search.memory_budget":
        # The pose grid cannot fit the worker's memory limit. Fail before any
        # correlation with a retryable 429 instead of letting the resident-memory
        # guard stop the operation mid-flight, which used to turn into a silent
        # downstream failure (a template point here, a dependent measurement next).
        raise ServiceError(
            "operation.memory_limit", "Search pose grid exceeds the worker memory budget",
            429, details={key: found.diagnostics[key] for key in (
                "pose_threads_requested", "pose_workspace_bytes",
                "pose_memory_estimate_bytes", "pose_memory_budget_bytes",
            ) if key in found.diagnostics}, retryable=True)
    raw_matches = [] if found.value is None else list(found.value.matches)
    # Guardrail: a located support whose projected bounding box reaches the
    # applied window edge may have been cut by the crop, which the engine reports
    # as a plausible-looking but wrong pose. The check runs on the window
    # coordinates, before any result is assembled, so a rejected search cannot
    # leak a match. A window equal to the whole image is the whole pixel domain,
    # not a server-narrowed crop, so it keeps the historical behaviour; the same
    # coordinate predicate also decides the size-check exemption above.
    guarded = not is_full_window
    region_clipped = False
    for match in raw_matches:
        matrix = np.array(match.support_to_image.matrix, dtype=np.float64)
        half_width, half_height = _projected_half_extents(matrix, width, height)
        center = matrix @ [(width - 1) / 2, (height - 1) / 2, 1.0]
        center_x, center_y = float(center[0]) + region.x, float(center[1]) + region.y
        if not guarded or not _window_clipped(
                center_x, center_y, region, half_width, half_height):
            continue
        region_clipped = True
        if options.on_clipped == "reject":
            raise ServiceError(
                "template.region_clipped",
                "Located support touches the search region edge; widen the region "
                "or set on_clipped='flag' to keep the result",
                422, details={
                    "center": {"x": center_x, "y": center_y},
                    "region": {"x": region.x, "y": region.y,
                               "width": region.width, "height": region.height},
                    # The larger projected half extent: the documented bound for
                    # an axis-aligned support, conservative under rotation.
                    "half_extent": max(half_width, half_height),
                },
            )
        break
    # The decimation factor is published from the engine's own report rather than
    # recomputed here: two formulas for one quantity is exactly the drift this
    # layer is meant to remove. No decimation means exactly 1.0.
    factor = float(found.diagnostics.get("pyramid_factor", 1.0) or 1.0)
    matches: List[TemplateMatch] = []
    for index, match in enumerate(raw_matches):
        matrix = np.array(match.support_to_image.matrix, dtype=np.float64)
        matrix[:2, 2] += [region.x, region.y]
        full = matrix @ np.array(metadata.source_to_support.matrix, dtype=np.float64)
        anchor = full @ [metadata.anchor.x, metadata.anchor.y, 1.0]
        center = matrix @ [(width - 1) / 2, (height - 1) / 2, 1.0]
        matches.append(TemplateMatch(
            target_id=str(index),
            center=Point(x=float(center[0]), y=float(center[1])),
            anchor=Point(x=float(anchor[0]), y=float(anchor[1])),
            angle_degrees=float(np.rad2deg(match.angle_rad)),
            scale=float(match.scale), score=float(match.score),
            mapping=coordinate_mapping(full, "reference", "inspection"),
            support_mapping=coordinate_mapping(matrix, "support", "inspection"),
        ))
    # A client can reuse the advisory window on the next frame in the same
    # station: the located centre plus the template bounding box plus a fixed
    # margin, clamped into the image.
    suggested_region = None
    if matches:
        suggested_region = _advised_region(
            matches[0].center.x, matches[0].center.y, SUGGESTED_REGION_MARGIN_PX,
            image_width, image_height, width, height)
    diagnostics = _engine_diagnostics(
        found, options, algorithm=("shape" if options.algorithm == "shape" else "ncc"),
        factor=factor, policy=policy, ignored=ignored,
        preprocessing=metadata.preprocessing.type, region=region,
        region_source=region_source, region_clipped=region_clipped,
        suggested_region=suggested_region)
    return TemplateMatchResult(
        valid=bool(matches), reason=None if matches else (found.reason or "no_match"),
        image=image_ref, template=template, matches=matches, diagnostics=diagnostics)


class TemplatePointRequest(TemplateMatchRequest):
    """Locate the taught anchor as one local measurement feature."""

    frame: str = Field(default="source", min_length=1)

    @model_validator(mode="after")
    def single_point(self) -> TemplatePointRequest:
        """Reject ambiguous multi-target point measurements.

        Returns:
            This point request after requiring one unambiguous template match.
        """
        if self.search.max_matches != 1:
            raise ValueError("Template point measurement requires max_matches=1")
        return self


class TemplateFeaturePoint(StrictModel):
    """Point port uses the same observation shape as atomic geometry ports."""

    valid: bool
    reason: Optional[str] = None
    frame: str = "source"
    unit: str = "px"
    point: Optional[Point] = None


class TemplatePointLocalizationDiagnostics(StrictModel):
    """Preserve the original localization pose in the measurement sampling frame."""

    score: float
    angle_degrees: float
    scale: float = Field(gt=0)
    sampling_frame: str = Field(min_length=1)
    match: TemplateMatch


class TemplatePointResult(StrictModel):
    """Typed local point result for atomic measurement and dependency ports."""

    valid: bool
    reason: Optional[str] = None
    point: TemplateFeaturePoint
    score: Optional[float] = None
    frame: str = "source"
    unit: str = Field(default="px", min_length=1)
    match: Optional[TemplateMatch] = None
    localization_diagnostics: Optional[TemplatePointLocalizationDiagnostics] = None


def measure_template_point(
    request: TemplatePointRequest, context: CalculationContext,
) -> TemplatePointResult:
    """Measure the anchor using exactly the same stateless localization pipeline.

    Args:
        request: Typed locate the taught anchor as one local measurement feature.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Typed local point result for atomic measurement and dependency ports.
    """
    result = match_template(request, context)
    if not result.valid:
        return TemplatePointResult(
            valid=False, reason=result.reason, frame=request.frame,
            point=TemplateFeaturePoint(valid=False, reason=result.reason, frame=request.frame),
        )
    match = result.matches[0]
    return TemplatePointResult(
        valid=True, frame=request.frame,
        point=TemplateFeaturePoint(valid=True, point=match.anchor, frame=request.frame),
        score=match.score, match=match,
    )


OPERATIONS = [
    Operation("/template-builds", TemplateBuildRequest, TemplateBuildResult, build_template,
              "Teach a portable template", "templates", {"template": "template_asset"}),
    Operation("/template-inspections", TemplateInspectionRequest, TemplateInspectionResult,
              inspect_template, "Inspect a portable template", "templates",
              {"metadata": "template_metadata"}),
    Operation("/template-matches", TemplateMatchRequest, TemplateMatchResult, match_template,
              "Locate target instances", "templates", {"matches": "target_poses"}),
]

OPERATIONS.append(Operation(
    "/measurements/template-points", TemplatePointRequest, TemplatePointResult,
    measure_template_point, "Measure a local template anchor", "templates", {"point": "point"},
))
