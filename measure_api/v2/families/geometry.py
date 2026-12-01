"""Frame-safe atomic geometry composition and supplied-point fits."""

import math
from typing import List, Optional

from measure_api.v2.timing import timed

import numpy as np
from pydantic import Field

from measure.computation_types import (
    CircleValue,
    ComputationContractError,
    LineValue,
    Space,
    observed,
)
from measure.geometric_fits import fit_circle_points, fit_line_points
from measure.geometry_ops import (
    line_angle as shared_line_angle,
    line_through_points as shared_line_through_points,
    measured_segment_endpoints as shared_measured_segment_endpoints,
    point_circle_distance as shared_point_circle_distance,
    point_distance as shared_point_distance,
    point_line_distance as shared_point_line_distance,
    sampled_diameter_spread as shared_sampled_diameter_spread,
    segment_distance as shared_segment_distance,
)
from measure_api.v2.atomic_types import (
    Circle, FitDiagnostics, Line, Observation, PositionedPoint, Scalar,
)
from measure_api.v2.errors import ServiceError
from measure_api.v2.models import CalculationRequest, Point
from measure_api.v2.registry import CalculationContext, Operation


class PointFitRequest(CalculationRequest):
    points: List[Point] = Field(max_length=100000)
    frame: str = Field(default='source', min_length=1)
    unit: str = Field(default='px', min_length=1)


class LineFitResult(Observation):
    line: Line
    samples: List[Point] = Field(default_factory=list)
    diagnostics: FitDiagnostics


class CircleFitResult(Observation):
    circle: Circle
    samples: List[Point] = Field(default_factory=list)
    diagnostics: FitDiagnostics
    sampled_diameter_spread: Optional[float] = None


def fit_diagnostics(data: dict, requested: int = 0, successful: int = 0) -> FitDiagnostics:
    """Report directly computed residual metrics, never an inferred RMS.

    Args:
        data: Numeric-core fit result with measured residual and probe-quality fields.
        requested: Number of probes requested before filtering unsuccessful measurements.
        successful: Number of probes that produced a selected usable observation.

    Returns:
        Measured residual quality, fit status and requested/successful probe counts.
    """
    return FitDiagnostics(
        sample_count=data['num_points'], requested_probe_count=requested,
        successful_probe_count=successful, residuals=data['residuals'],
        mean_absolute_error=data['mean_error'], max_absolute_error=data['max_error'],
        rms_error=data['rms_error'],
    )


@timed("line_fit")
def fit_line(request: PointFitRequest, context: CalculationContext) -> LineFitResult:
    """Fit distinct supplied xy points; degeneracy is an invalid observation.

    Args:
        request: Typed ordered xy samples with their coordinate frame and length unit.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed normalized line, selected samples and independently computed residual
        quality.
    """
    try:
        data = fit_line_points([(p.x, p.y) for p in request.points])
    except ValueError as exc:
        reason = str(exc)
        return LineFitResult(
            valid=False, reason=reason, frame=request.frame, unit=request.unit,
            line=Line(valid=False, reason=reason, frame=request.frame, unit=request.unit),
            samples=request.points, diagnostics=FitDiagnostics(sample_count=len(request.points)),
        )
    a, b, c = data['params']
    return LineFitResult(
        valid=True, frame=request.frame, unit=request.unit, samples=request.points,
        line=Line(valid=True, a=a, b=b, c=c, frame=request.frame, unit=request.unit,
                  start=Point(x=data['start'][1], y=data['start'][0]),
                  end=Point(x=data['end'][1], y=data['end'][0]),
                  start_measured=Point(x=data['measured_start'][1],
                                       y=data['measured_start'][0]),
                  end_measured=Point(x=data['measured_end'][1],
                                     y=data['measured_end'][0])),
        diagnostics=fit_diagnostics(data),
    )


@timed("circle_fit")
def fit_circle(request: PointFitRequest, context: CalculationContext) -> CircleFitResult:
    """Fit a circle, rejecting collinear points and nonpositive radii.

    Args:
        request: Typed ordered xy samples with their coordinate frame and length unit.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed center/radius, selected samples and independently computed fit quality.
    """
    try:
        data = fit_circle_points([(p.x, p.y) for p in request.points])
    except ValueError as exc:
        reason = str(exc)
        return CircleFitResult(
            valid=False, reason=reason, frame=request.frame, unit=request.unit,
            circle=Circle(valid=False, reason=reason, frame=request.frame, unit=request.unit),
            samples=request.points, diagnostics=FitDiagnostics(sample_count=len(request.points)),
        )
    return CircleFitResult(
        valid=True, frame=request.frame, unit=request.unit, samples=request.points,
        circle=Circle(valid=True, center=Point(x=data['center'][1], y=data['center'][0]),
                      radius=data['radius'], frame=request.frame, unit=request.unit),
        sampled_diameter_spread=data['ellipticity'], diagnostics=fit_diagnostics(data),
    )


def compatible(*values: Observation) -> bool:
    """Require matching frame and units even for supplied invalid observations.

    Args:
        values: Observations whose coordinate frames and units must agree.

    Returns:
        True when all observations are valid; incompatible frames or units raise an error.
    """
    if len({v.frame for v in values}) > 1 or len({v.unit for v in values}) > 1:
        raise ServiceError('geometry.frame_mismatch', 'Geometry frames and units must match')
    return all(v.valid for v in values)


class PointLineRequest(CalculationRequest):
    point: PositionedPoint
    line: Line


def point_line_distance(request: PointLineRequest, context: CalculationContext) -> Scalar:
    """Measure perpendicular distance using the public xy line convention.

    Args:
        request: Typed observed point and normalized line with compatible frame and units.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed scalar with validity, frame, length/angle unit and an invalid-observation
        reason.
    """
    valid = compatible(request.point, request.line) and request.point.point is not None
    point, line = request.point.point, request.line
    value = None
    if valid:
        space = Space(line.frame, line.unit)
        measured = shared_point_line_distance(
            observed(space, (point.x, point.y)),
            observed(space, LineValue((line.a, line.b, line.c))))
        value = float(measured.value) if measured.valid else None
        valid = measured.valid
    return Scalar(valid=valid, reason=None if valid else 'invalid_input',
                  frame=line.frame, unit=line.unit, value=value)


OPERATIONS = [
    Operation('/geometry/lines:fit', PointFitRequest, LineFitResult, fit_line,
              'Fit an infinite line from supplied xy points', 'geometry', {'line': 'line'}),
    Operation('/geometry/circles:fit', PointFitRequest, CircleFitResult, fit_circle,
              'Fit a circle from supplied xy points', 'geometry', {'circle': 'circle'}),
    Operation('/geometry/point-line-distances', PointLineRequest, Scalar, point_line_distance,
              'Measure perpendicular point-to-line distance', 'geometry', {'value': 'number'}),
]


class TwoPointRequest(CalculationRequest):
    point_a: PositionedPoint
    point_b: PositionedPoint


def two_point_line(request: TwoPointRequest, context: CalculationContext) -> LineFitResult:
    """Construct the exact normalized xy line through two compatible observed points.

    The two points *are* the segment, so its endpoints are the points themselves.
    A fitted line instead reports a display segment extended by 10% of the sample
    span at each end, because its probes overshoot the drawn line; copying that
    convention here would invent extent the caller never supplied and would make a
    downstream comparison of segment lengths wrong.

    Args:
        request: Typed two observed points with compatible coordinate frames and units.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed normalized line whose endpoints are the supplied points in the
        canonical ``d = (-b, a)`` order, or an invalid observation carrying
        ``coincident_points`` / ``invalid_input``.
    """
    first, second = request.point_a, request.point_b
    valid = compatible(first, second) and first.point is not None and second.point is not None
    if not valid:
        line = Line(valid=False, reason='invalid_input', frame=first.frame, unit=first.unit)
        return LineFitResult(valid=False, reason='invalid_input', frame=first.frame,
                             unit=first.unit, line=line, diagnostics=FitDiagnostics(sample_count=0))
    space = Space(first.frame, first.unit)
    built = shared_line_through_points(
        observed(space, (first.point.x, first.point.y)),
        observed(space, (second.point.x, second.point.y)))
    if not built.valid:
        reason = built.reason or 'invalid_input'
        return LineFitResult(
            valid=False, reason=reason, frame=first.frame, unit=first.unit,
            line=Line(valid=False, reason=reason, frame=first.frame, unit=first.unit),
            samples=[first.point, second.point],
            diagnostics=FitDiagnostics(sample_count=2),
        )
    a, b, c = built.value.coefficients
    (start_x, start_y), (end_x, end_y) = built.value.start, built.value.end
    return LineFitResult(
        valid=True, frame=first.frame, unit=first.unit,
        line=Line(valid=True, a=a, b=b, c=c, frame=first.frame, unit=first.unit,
                  start=Point(x=start_x, y=start_y), end=Point(x=end_x, y=end_y)),
        samples=[first.point, second.point],
        diagnostics=FitDiagnostics(sample_count=2, residuals=[0.0, 0.0],
                                   mean_absolute_error=0.0, max_absolute_error=0.0,
                                   rms_error=0.0),
    )


def point_distance(request: TwoPointRequest, context: CalculationContext) -> Scalar:
    """Measure the Euclidean distance between two compatible observed points.

    Args:
        request: Typed two observed points with compatible coordinate frames and units.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed scalar with validity, frame, length/angle unit and an invalid-observation
        reason.
    """
    first, second = request.point_a, request.point_b
    valid = compatible(first, second) and first.point is not None and second.point is not None
    value = None
    if valid:
        space = Space(first.frame, first.unit)
        measured = shared_point_distance(
            observed(space, (first.point.x, first.point.y)),
            observed(space, (second.point.x, second.point.y)))
        value = float(measured.value) if measured.valid else None
        valid = measured.valid
    return Scalar(valid=valid, reason=None if valid else 'invalid_input',
                  frame=first.frame, unit=first.unit, value=value)


class LineAngleRequest(CalculationRequest):
    line_a: Line
    line_b: Line


def line_angle(request: LineAngleRequest, context: CalculationContext) -> Scalar:
    """Return the smaller unsigned angle between infinite lines in degrees.

    Args:
        request: Typed two observed lines whose smaller unsigned angle is requested.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed scalar with validity, frame, length/angle unit and an invalid-observation
        reason.
    """
    first, second = request.line_a, request.line_b
    valid = compatible(first, second)
    value = None
    if valid:
        space = Space(first.frame, first.unit)
        measured = shared_line_angle(
            observed(space, LineValue((first.a, first.b, first.c))),
            observed(space, LineValue((second.a, second.b, second.c))))
        value = math.degrees(float(measured.value)) if measured.valid else None
        valid = measured.valid
    return Scalar(valid=valid, reason=None if valid else 'invalid_input',
                  frame=first.frame, unit='deg', value=value)


class PointCircleRequest(CalculationRequest):
    point: PositionedPoint
    circle: Circle


def point_circle_distance(request: PointCircleRequest, context: CalculationContext) -> Scalar:
    """Measure the shortest distance to the circumference, including inside points.

    Args:
        request: Typed observed point and circle for shortest circumference distance.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed scalar with validity, frame, length/angle unit and an invalid-observation
        reason.
    """
    point, circle = request.point, request.circle
    valid = compatible(point, circle) and point.point is not None
    value = None
    if valid:
        space = Space(circle.frame, circle.unit)
        measured = shared_point_circle_distance(
            observed(space, (point.point.x, point.point.y)),
            observed(space, CircleValue((circle.center.x, circle.center.y), circle.radius)))
        value = float(measured.value) if measured.valid else None
        valid = measured.valid
    return Scalar(valid=valid, reason=None if valid else 'invalid_input',
                  frame=circle.frame, unit=circle.unit, value=value)


class CircleDimensionsRequest(CalculationRequest):
    circle: Circle
    samples: List[PositionedPoint] = Field(default_factory=list, max_length=100000)


class CircleDimensionsResult(Observation):
    radius: Scalar
    diameter: Scalar
    sampled_diameter_spread: Scalar


def circle_dimensions(
    request: CircleDimensionsRequest, context: CalculationContext,
) -> CircleDimensionsResult:
    """Report 2*(max sampled radius - min sampled radius), not ellipse roundness.

    Args:
        request: Typed observed circle and sampled radii for diameter and radial variation.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Circle diameter and observed radial variation with matching frame and unit.
    """
    circle = request.circle
    valid = compatible(circle, *request.samples)
    common = {'frame': circle.frame, 'unit': circle.unit}
    spread_value = None
    enough = False
    if valid:
        samples = np.asarray([[p.point.x, p.point.y] for p in request.samples
                              if p.point is not None], dtype=np.float64).reshape(-1, 2)
        space = Space(circle.frame, circle.unit)
        measured = shared_sampled_diameter_spread(
            observed(space, CircleValue((circle.center.x, circle.center.y), circle.radius)),
            observed(space, samples))
        enough = measured.valid
        spread_value = float(measured.value) if measured.valid else None
    radius = Scalar(valid=circle.valid, value=circle.radius, **common)
    diameter = Scalar(valid=circle.valid, value=2 * circle.radius if circle.valid else None,
                      **common)
    spread = Scalar(valid=enough, value=spread_value,
                    reason=None if enough else 'insufficient_valid_samples', **common)
    return CircleDimensionsResult(valid=circle.valid, radius=radius, diameter=diameter,
                                  sampled_diameter_spread=spread, **common)


class SegmentDistanceRequest(CalculationRequest):
    line_a: Line
    line_b: Line


class SegmentDistanceResult(Observation):
    """Average distance between two segments, plus the diagnostics that qualify it.

    ``value`` is the number a recipe binds; the remaining fields explain why it can
    be trusted: the datum the pair implied, its two opposite answers, the spread of
    the shorter segment's endpoints along the reference and how much the segments
    overlap tangentially.  A nominally parallel pair whose measured lines are not
    exactly parallel gets a defined value here instead of an infinite-line distance
    that would blow up with the tilt.
    """

    #: Same number as ``distance_forward``; duplicated because the ``value`` port
    #: must be a plain number while the diagnostics stay named scalars.
    value: Optional[float] = None
    reference: Optional[str] = None
    distance_forward: Optional[Scalar] = None
    distance_reverse: Optional[Scalar] = None
    swap_delta: Optional[Scalar] = None
    wedge: Optional[Scalar] = None
    tilt: Optional[Scalar] = None
    tangential_overlap: Optional[Scalar] = None
    warnings: List[str] = Field(default_factory=list)


def _segment_value(line: Line) -> LineValue:
    """Build a typed segment from an observed line, preferring its measured extent.

    Only adapts: which endpoint pair represents the segment is decided by
    :func:`measure.geometry_ops.measured_segment_endpoints`, the same rule the
    engine's ``LineResult.segment_endpoints`` uses.

    Args:
        line: Observable line whose ``a``/``b``/``c`` are already validated.

    Returns:
        A ``LineValue`` carrying the measured endpoints, the display endpoints when
        no measured pair was recorded, or no endpoints at all for an infinite line.

    Raises:
        ComputationContractError: When the coefficients or endpoints are unusable.
    """
    coefficients = (line.a, line.b, line.c)
    if line.start is None or line.end is None:
        return LineValue(coefficients)
    start, end = shared_measured_segment_endpoints(
        (line.start.x, line.start.y), (line.end.x, line.end.y),
        None if line.start_measured is None else
        (line.start_measured.x, line.start_measured.y),
        None if line.end_measured is None else
        (line.end_measured.x, line.end_measured.y),
    )
    return LineValue(coefficients, start=start, end=end)


def segment_distances(request: SegmentDistanceRequest,
                      context: CalculationContext) -> SegmentDistanceResult:
    """Measure the average distance between two observed segments.

    The value is the mean perpendicular distance from the shorter segment's
    endpoints to the longer segment's line, reported as a magnitude.  Because a
    signed distance is affine along a straight segment, that mean is the distance
    from the shorter segment's midpoint to the longer line: rotating a segment about
    its own midpoint shows up as ``wedge`` instead of biasing the value.  Which
    segment is the datum follows the measured lengths, never the displayed ones, and
    beyond the shared tilt limit the quantity stops describing a distance between
    the two segments and is refused.

    Args:
        request: Typed two observed segments with compatible coordinate frames and units.
        context: Isolated operation identity, resource limits and verified shared-file
            access.

    Returns:
        Observed distance with the datum, the reverse answer and the parallelity
        diagnostics; an invalid observation still reports the diagnostics it managed
        to measure, with ``missing_endpoints`` / ``degenerate_segment`` /
        ``not_parallel`` as the reason.
    """
    first, second = request.line_a, request.line_b
    common = {'frame': first.frame, 'unit': first.unit}
    if not (compatible(first, second) and first.valid and second.valid):
        return SegmentDistanceResult(valid=False, reason='invalid_input', **common)
    space = Space(first.frame, first.unit)
    try:
        measured = shared_segment_distance(
            observed(space, _segment_value(first)),
            observed(space, _segment_value(second)))
    except ComputationContractError as error:
        return SegmentDistanceResult(valid=False, reason=error.code.split('.', 1)[-1],
                                     **common)
    diagnostics = dict(measured.diagnostics or {})

    def scalar(key: str, unit: str = first.unit) -> Optional[Scalar]:
        """Wrap one measured diagnostic as an observation in the request's space."""
        value = diagnostics.get(key)
        if value is None:
            return None
        return Scalar(valid=True, value=float(value), frame=first.frame, unit=unit)

    return SegmentDistanceResult(
        valid=measured.valid,
        reason=None if measured.valid else measured.reason,
        value=float(measured.value) if measured.valid else None,
        reference=diagnostics.get('reference'),
        distance_forward=scalar('distance_forward'),
        distance_reverse=scalar('distance_reverse'),
        swap_delta=scalar('swap_delta'),
        wedge=scalar('wedge'),
        tilt=scalar('tilt_deg', unit='deg'),
        tangential_overlap=scalar('tangential_overlap', unit='fraction'),
        warnings=list(diagnostics.get('warnings', ())),
        **common,
    )


OPERATIONS.extend([
    Operation('/geometry/two-point-lines', TwoPointRequest, LineFitResult, two_point_line,
              'Construct a line through two points', 'geometry',
              {'line': 'line'}),
    Operation('/geometry/point-distances', TwoPointRequest, Scalar, point_distance,
              'Measure two-point distance', 'geometry', {'value': 'number'}),
    Operation('/geometry/segment-distances', SegmentDistanceRequest, SegmentDistanceResult,
              segment_distances, 'Measure the average distance between two segments',
              'geometry', {'value': 'number', 'wedge': 'scalar', 'tilt': 'scalar',
                           'tangential_overlap': 'scalar', 'distance_reverse': 'scalar'}),
    Operation('/geometry/line-angles', LineAngleRequest, Scalar, line_angle,
              'Measure smaller unsigned line angle', 'geometry', {'value': 'number'}),
    Operation('/geometry/point-circle-distances', PointCircleRequest, Scalar, point_circle_distance,
              'Measure shortest point-to-circumference distance', 'geometry', {'value': 'number'}),
    Operation('/geometry/circle-dimensions', CircleDimensionsRequest, CircleDimensionsResult,
              circle_dimensions, 'Calculate radius, diameter and sampled radial spread', 'geometry',
              {'radius': 'scalar', 'diameter': 'scalar', 'sampled_diameter_spread': 'scalar'}),
])
