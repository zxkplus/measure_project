"""Geometry composition over typed observations.

Every entry point takes :class:`~measure.computation_types.Observation` values,
checks frames and units **before** validity, and returns a new observation in
the same coordinate space (angles use ``rad``).  An invalid input never
produces a numeric zero: it propagates as ``invalid_input`` so a downstream
consumer cannot mistake "not measured" for "measured as zero".

This module owns the single implementation of the distance/angle formulas that
used to be duplicated in ``measure_workflow``, ``multi_target_workflow`` and the
v2 geometry family.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from measure.computation_types import (
    Array,
    CircleValue,
    LineValue,
    Observation,
    Space,
    XY,
    invalid,
    observed,
    require_space_match,
    require_xy_array,
)
from measure.constants import EPS

RADIAN_UNIT = "rad"

#: Tilt above which an average segment distance carries a parallelity warning.
#: The value stays valid: a slightly rotated part is the normal case this
#: measurement exists for.
SEGMENT_TILT_WARNING_DEG = 5.0
#: Tilt beyond which "average distance" stops describing a distance between the
#: two segments and the result is refused instead of reported.
SEGMENT_TILT_LIMIT_DEG = 45.0
#: Relative forward/reverse disagreement above which picking the longer segment
#: as the reference measurably changes the answer.
SEGMENT_ASYMMETRY_WARNING_RATIO = 0.02
#: Relative length difference below which the "longer segment is the datum" rule
#: is a near tie, so a small change in the measured extents could flip it.
SEGMENT_DATUM_TIE_RATIO = 0.10


def _require_common_space(*observations: Observation) -> Space:
    """Return the shared space, rejecting mixed frames before checking validity.

    Args:
        observations: Observations that must share frame and unit.

    Returns:
        The first observation's space.

    Raises:
        ComputationContractError: If any observation uses a different frame or unit.
    """
    first = observations[0].space
    for index, observation in enumerate(observations[1:], start=1):
        require_space_match(first, observation.space, f"observation[{index}].space")
    return first


def circle_center(circle: Observation[CircleValue]) -> Observation[XY]:
    """Convert a circle observation into its centre point.

    Args:
        circle: Circle observation in any supported space.

    Returns:
        A valid point observation in the same space, or the circle's original
        failure reason when the input is invalid.
    """
    if not circle.valid:
        return invalid(circle.space, circle.reason or "invalid_input", dict(circle.diagnostics))
    value = circle.value
    return observed(circle.space, (float(value.center[0]), float(value.center[1])),
                    dict(circle.diagnostics))


def vector_angle_rad(dx: float, dy: float) -> float:
    """Return the polar angle of one xy direction.

    Args:
        dx: Column component.
        dy: Row component.

    Returns:
        The clockwise-positive angle from the x axis, in radians.
    """
    return float(math.atan2(float(dy), float(dx)))


def line_through_points(
    point_a: Observation[XY], point_b: Observation[XY],
) -> Observation[LineValue]:
    """Build the exact line through two points, keeping the real endpoints.

    Args:
        point_a: First point observation.
        point_b: Second point observation.

    Returns:
        A line whose coefficients are canonical xy and whose endpoints are the
        supplied points ordered along ``d = (-b, a)``, or ``coincident_points``.
    """
    space = _require_common_space(point_a, point_b)
    if not (point_a.valid and point_b.valid):
        return invalid(space, "invalid_input")
    ax, ay = point_a.value
    bx, by = point_b.value
    dx, dy = bx - ax, by - ay
    norm = math.hypot(dx, dy)
    if norm <= 0.0:
        return invalid(space, "coincident_points")
    a, b = -dy / norm, dx / norm
    c = -(a * ax + b * ay)
    if a < 0.0 or (a == 0.0 and b < 0.0):
        a, b, c = -a, -b, -c
    direction_x, direction_y = -b, a
    projection_a = ax * direction_x + ay * direction_y
    projection_b = bx * direction_x + by * direction_y
    if projection_a <= projection_b:
        start, end = (float(ax), float(ay)), (float(bx), float(by))
    else:
        start, end = (float(bx), float(by)), (float(ax), float(ay))
    value = LineValue(coefficients=(a, b, c), start=start, end=end)
    return observed(space, value)


def point_distance(
    point_a: Observation[XY], point_b: Observation[XY],
) -> Observation[float]:
    """Measure the Euclidean distance between two points in one space.

    Args:
        point_a: First point observation.
        point_b: Second point observation.

    Returns:
        Distance observation in the shared length unit, or ``invalid_input``.
    """
    space = _require_common_space(point_a, point_b)
    if not (point_a.valid and point_b.valid):
        return invalid(space, "invalid_input")
    ax, ay = point_a.value
    bx, by = point_b.value
    return observed(space, math.hypot(bx - ax, by - ay))


def point_line_distance(
    point: Observation[XY], line: Observation[LineValue],
) -> Observation[float]:
    """Measure the perpendicular distance from a point to an infinite line.

    Args:
        point: Point observation.
        line: Line observation in the same space.

    Returns:
        Non-negative distance in the shared length unit, or ``invalid_input``.
    """
    space = _require_common_space(point, line)
    if not (point.valid and line.valid):
        return invalid(space, "invalid_input")
    x, y = point.value
    a, b, c = line.value.coefficients
    return observed(space, abs(a * x + b * y + c))


def line_angle(
    line_a: Observation[LineValue], line_b: Observation[LineValue],
) -> Observation[float]:
    """Measure the smaller unsigned angle between two infinite lines.

    Args:
        line_a: First line observation.
        line_b: Second line observation in the same frame.

    Returns:
        Angle in ``[0, pi/2]`` with unit ``rad``, or ``invalid_input``.
    """
    space = _require_common_space(line_a, line_b)
    if not (line_a.valid and line_b.valid):
        return invalid(Space(space.frame, RADIAN_UNIT), "invalid_input")
    a1, b1 = line_a.value.coefficients[:2]
    a2, b2 = line_b.value.coefficients[:2]
    cosine = min(1.0, max(0.0, abs(a1 * a2 + b1 * b2)))
    return observed(Space(space.frame, RADIAN_UNIT), math.acos(cosine))


def point_circle_distance(
    point: Observation[XY], circle: Observation[CircleValue],
) -> Observation[float]:
    """Measure the shortest distance from a point to a circle's circumference.

    Args:
        point: Point observation.
        circle: Circle observation in the same space.

    Returns:
        Non-negative distance to the circumference (not to the centre), or
        ``invalid_input``.
    """
    space = _require_common_space(point, circle)
    if not (point.valid and circle.valid):
        return invalid(space, "invalid_input")
    x, y = point.value
    cx, cy = circle.value.center
    return observed(space, abs(math.hypot(x - cx, y - cy) - circle.value.radius))


def sampled_diameter_spread(
    circle: Observation[CircleValue], samples: Observation[Array],
) -> Observation[float]:
    """Compute ``2 * (max sampled radius - min sampled radius)``.

    This is a sampled radial spread, not an ellipse axis or a standard
    roundness metric, and it must not be reported when fewer than two samples
    exist.

    Args:
        circle: Circle observation providing centre and radius.
        samples: Observation whose payload is a finite ``(N, 2)`` sample array.

    Returns:
        Spread observation in the shared length unit, or an invalid observation
        with ``insufficient_samples`` / ``invalid_input``.
    """
    space = _require_common_space(circle, samples)
    if not (circle.valid and samples.valid):
        return invalid(space, "invalid_input")
    points = require_xy_array(samples.value, "samples.value")
    if len(points) < 2:
        return invalid(space, "insufficient_samples")
    cx, cy = circle.value.center
    radii = np.linalg.norm(points - np.array([cx, cy], dtype=np.float64), axis=1)
    return observed(space, float(2.0 * (radii.max() - radii.min())))


def _segment_endpoints(segment: Observation[LineValue]):
    """Return a segment's two endpoints, or None when it carries no extent.

    Args:
        segment: A line observation that may or may not define a segment.

    Returns:
        ``(start_xy, end_xy)``, or ``None`` when the payload is an infinite line.
    """
    value = segment.value
    if value.start is None or value.end is None:
        return None
    return value.start, value.end


def _signed_distances(
    coefficients: Tuple[float, float, float], points: Sequence[XY],
) -> list:
    """Signed perpendicular distances from ``points`` to one normalized line.

    ``LineValue`` guarantees ``hypot(a, b) == 1``, so the raw plane equation is
    already the signed distance and no division is needed.

    Args:
        coefficients: Normalized ``(a, b, c)``.
        points: Finite ``(x, y)`` pairs in the line's space.

    Returns:
        One signed distance per point, in the input order.
    """
    a, b, c = coefficients
    return [a * x + b * y + c for x, y in points]


def _segment_length(endpoints) -> float:
    """Return the Euclidean length of one segment."""
    (ax, ay), (bx, by) = endpoints
    return math.hypot(bx - ax, by - ay)


def _tangential_overlap(reference, other) -> float:
    """Fraction of the other segment lying inside the reference's extent.

    Args:
        reference: Endpoints ``(start, end)`` of the longer segment.
        other: Endpoints ``(start, end)`` of the segment being projected.

    Returns:
        Overlap length divided by the other segment's **projected** extent, in
        ``[0, 1]``.  ``0.0`` means the two segments do not overlap along the
        reference axis.  The projected extent is the denominator so that a tilt
        alone cannot masquerade as missing overlap: a fully covered segment
        reports ``1.0`` at any tilt angle.
    """
    (rx0, ry0), (rx1, ry1) = reference
    length_reference = math.hypot(rx1 - rx0, ry1 - ry0)
    ux, uy = (rx1 - rx0) / length_reference, (ry1 - ry0) / length_reference
    projections = [ux * (x - rx0) + uy * (y - ry0) for x, y in other]
    low, high = min(projections), max(projections)
    span = high - low
    if span <= EPS:
        return 0.0
    overlap = max(0.0, min(high, length_reference) - max(low, 0.0))
    ratio = overlap / span
    # Snap the degenerate ends so a fully covered segment cannot be reported as
    # "99.9999999 % covered" (which would raise a partial-overlap warning on every
    # exactly aligned pair).
    if ratio >= 1.0 - 1e-9:
        return 1.0
    if ratio <= 1.0e-9:
        return 0.0
    return ratio


def measured_segment_endpoints(
    start: XY, end: XY,
    measured_start: Optional[XY] = None,
    measured_end: Optional[XY] = None,
) -> Tuple[XY, XY]:
    """Choose the endpoint pair that describes the segment's real support.

    A fitted segment reports display endpoints inflated by 10% of the sample span
    at each end, so the drawing does not stop exactly on the outermost probe.  Any
    quantity that reasons about the segment itself — its length, which of two
    segments is the datum, how far its endpoints spread along a reference — must
    use the measured pair instead.  Results that never recorded one (a two-point
    segment, an older asset) carry the measured extent in the display fields
    already, so the fallback is exact rather than approximate.

    This is the single definition of that rule: ``LineResult.segment_endpoints``
    and the v2 ``Line`` adapter both call it, so the engine and the API cannot
    drift into choosing different endpoints for the same segment.

    Args:
        start: Display start point ``(x, y)``.
        end: Display end point ``(x, y)``.
        measured_start: Measured start point, when the source recorded one.
        measured_end: Measured end point, when the source recorded one.

    Returns:
        ``(start, end)`` as float tuples, in the source's own coordinate space and
        unit.  A half-recorded measured pair is ignored: an unmeasured end would
        otherwise be silently replaced by the inflated one.
    """
    if measured_start is None or measured_end is None:
        return ((float(start[0]), float(start[1])),
                (float(end[0]), float(end[1])))
    return ((float(measured_start[0]), float(measured_start[1])),
            (float(measured_end[0]), float(measured_end[1])))


def segment_distance(
    segment_a: Observation[LineValue], segment_b: Observation[LineValue],
) -> Observation[float]:
    """Measure the average distance between two line segments.

    The segments are **not** required to be parallel.  The value is the mean
    signed perpendicular distance from the shorter segment's endpoints to the
    longer segment's line, reported as a magnitude.  Because a signed distance is
    affine along a straight segment, that mean is exactly the distance from the
    shorter segment's midpoint to the longer segment's line: the result is
    independent of how the segment would be sampled, and it reduces to the
    familiar constant line-to-line distance when the two are parallel.

    Two properties make this a defensible approximation for a nominally parallel
    pair whose measured lines are not exactly parallel:

    * rotating the measured segment about its own midpoint does not change the
      value at all -- the tilt shows up as the reported ``wedge`` (the difference
      between the two endpoint distances) instead of as a bias in the distance;
    * choosing the reference by length makes the result independent of the order
      in which the two segments are supplied, except on an exact length tie.

    The approximation has known limits, so they are reported rather than hidden:
    an average is optimistic for a one-sided tolerance (``wedge`` and the
    endpoint distances give the extreme), it ignores whether the segments overlap
    at all along the reference axis (``tangential_overlap``), and beyond
    :data:`SEGMENT_TILT_LIMIT_DEG` the quantity stops describing a distance
    between the two segments, which is then refused.

    ``distance_reverse`` is what the same question answers with the other segment
    as the datum.  It is *not* a second opinion: the reverse term mixes the tilt
    with the tangential offset of the two midpoints, so a pair of offset,
    nearly-equal-length segments can disagree appreciably while both figures are
    correct for their own datum.  ``swap_delta`` therefore measures how much the
    answer depends on which segment is longer, and ``datum_choice_matters`` warns
    when that choice is also close to a tie.

    Args:
        segment_a: First segment observation (a ``LineValue`` with endpoints).
        segment_b: Second segment observation in the same space.

    Returns:
        Non-negative average distance in the shared length unit, or an invalid
        observation with ``invalid_input`` / ``missing_endpoints`` /
        ``degenerate_segment`` / ``not_parallel``.  A mismatched frame or unit
        raises :class:`~measure.computation_types.ComputationContractError`
        before validity is inspected.
    """
    space = _require_common_space(segment_a, segment_b)
    if not (segment_a.valid and segment_b.valid):
        return invalid(space, "invalid_input")

    endpoints_a = _segment_endpoints(segment_a)
    endpoints_b = _segment_endpoints(segment_b)
    if endpoints_a is None or endpoints_b is None:
        return invalid(space, "missing_endpoints")

    length_a = _segment_length(endpoints_a)
    length_b = _segment_length(endpoints_b)
    if length_a <= EPS or length_b <= EPS:
        return invalid(space, "degenerate_segment",
                       {"length_a": length_a, "length_b": length_b})

    if length_a >= length_b:
        reference, other = segment_a, segment_b
        reference_label, reference_endpoints, other_endpoints = (
            "line_a", endpoints_a, endpoints_b,
        )
        reference_length, other_length = length_a, length_b
    else:
        reference, other = segment_b, segment_a
        reference_label, reference_endpoints, other_endpoints = (
            "line_b", endpoints_b, endpoints_a,
        )
        reference_length, other_length = length_b, length_a

    reference_coefficients = tuple(float(item) for item in reference.value.coefficients)
    other_coefficients = tuple(float(item) for item in other.value.coefficients)

    endpoint_distances = _signed_distances(reference_coefficients, other_endpoints)
    reverse_distances = _signed_distances(other_coefficients, reference_endpoints)

    distance_forward = abs(sum(endpoint_distances) / 2.0)
    distance_reverse = abs(sum(reverse_distances) / 2.0)
    mean_absolute_distance = sum(abs(d) for d in endpoint_distances) / 2.0
    wedge = abs(endpoint_distances[1] - endpoint_distances[0])
    swap_delta = abs(distance_forward - distance_reverse)

    tilt = line_angle(segment_a, segment_b)
    tilt_deg = math.degrees(tilt.value) if tilt.valid else 0.0

    diagnostics = {
        "reference": reference_label,
        "reference_length": reference_length,
        "other_length": other_length,
        "distance_forward": distance_forward,
        "distance_reverse": distance_reverse,
        "swap_delta": swap_delta,
        "mean_absolute_distance": mean_absolute_distance,
        "endpoint_signed_distances": [float(d) for d in endpoint_distances],
        "wedge": wedge,
        "tilt_deg": tilt_deg,
        "tangential_overlap": _tangential_overlap(reference_endpoints, other_endpoints),
    }

    if tilt_deg > SEGMENT_TILT_LIMIT_DEG:
        return invalid(space, "not_parallel", diagnostics)

    warnings = []
    if tilt_deg > SEGMENT_TILT_WARNING_DEG:
        warnings.append("tilt_exceeds_tolerance")
    if endpoint_distances[0] * endpoint_distances[1] < 0.0:
        warnings.append("segments_cross")
    if diagnostics["tangential_overlap"] <= 0.0:
        warnings.append("no_tangential_overlap")
    elif diagnostics["tangential_overlap"] < 1.0:
        warnings.append("partial_overlap")
    datum_is_near_tie = (
        abs(reference_length - other_length)
        <= SEGMENT_DATUM_TIE_RATIO * reference_length
    )
    if (datum_is_near_tie
            and swap_delta > SEGMENT_ASYMMETRY_WARNING_RATIO * max(distance_forward, EPS)):
        warnings.append("datum_choice_matters")
    diagnostics["warnings"] = warnings

    return observed(space, float(distance_forward), diagnostics)
