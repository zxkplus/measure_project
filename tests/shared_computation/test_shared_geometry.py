"""Known geometric truths constrain fits and composition, including D01 and D10."""

import numpy as np
import pytest


def test_d01_fitted_horizontal_line_is_three_pixels_from_point(api, space, observed):
    line = api("geometric_fits", "fit_line_observation")(
        np.array([[0.0, 10.0], [20.0, 10.0]]), space=space(),
    )
    result = api("geometry_ops", "point_line_distance")(observed((5.0, 13.0)), line)
    assert result.valid and result.value == pytest.approx(3.0)


def test_two_point_line_uses_xy_coefficients_and_true_endpoints(api, observed):
    result = api("geometry_ops", "line_through_points")(
        observed((2.0, 10.0)), observed((8.0, 10.0)),
    )
    assert result.valid
    assert result.value.coefficients == pytest.approx((0.0, 1.0, -10.0))
    assert {result.value.start, result.value.end} == {(2.0, 10.0), (8.0, 10.0)}


def test_coincident_points_do_not_produce_a_zero_line(api, observed):
    result = api("geometry_ops", "line_through_points")(observed((2.0, 7.0)),
                                                               observed((2.0, 7.0)))
    assert not result.valid and result.value is None and result.reason == "coincident_points"


def test_point_distance_uses_the_three_four_five_triangle(api, observed):
    result = api("geometry_ops", "point_distance")(observed((2.0, 7.0)), observed((5.0, 11.0)))
    assert result.valid and result.value == pytest.approx(5.0)


@pytest.mark.parametrize("other_frame,other_unit", [("other-camera", "px"),
                                                   ("camera:left/source", "mm")])
def test_even_invalid_points_cannot_hide_a_space_mismatch(
    api, observed, other_frame, other_unit,
):
    with pytest.raises(api("computation_types", "ComputationContractError")):
        api("geometry_ops", "point_distance")(
            observed(None, reason="no_edges"),
            observed(None, frame=other_frame, unit=other_unit, reason="no_edges"),
        )


def test_invalid_input_never_becomes_a_measured_zero_distance(api, observed):
    result = api("geometry_ops", "point_distance")(observed((2.0, 7.0)),
                                                     observed(None, reason="no_edges"))
    assert not result.valid and result.value is None and result.reason == "invalid_input"


def test_circle_center_conversion_preserves_the_physical_space(api, observed):
    circle = observed(api("computation_types", "CircleValue")((2.0, 7.0), 5.0), unit="mm")
    result = api("geometry_ops", "circle_center")(circle)
    assert result.valid and result.value == (2.0, 7.0)
    assert result.space == circle.space


def test_circle_center_conversion_preserves_failure_reason(api, observed):
    result = api("geometry_ops", "circle_center")(observed(None, reason="insufficient_samples"))
    assert not result.valid and result.value is None and result.reason == "insufficient_samples"


@pytest.mark.parametrize("point,expected", [((3.0, 4.0), 0.0), ((0.0, 0.0), 5.0),
                                          ((6.0, 8.0), 5.0)])
def test_point_circle_distance_means_distance_to_circumference(api, observed, point, expected):
    circle = observed(api("computation_types", "CircleValue")((0.0, 0.0), 5.0))
    result = api("geometry_ops", "point_circle_distance")(observed(point), circle)
    assert result.valid and result.value == pytest.approx(expected)


@pytest.mark.parametrize("coefficients,expected", [((1.0, 0.0, -2.0), np.pi / 2),
                                                  ((0.0, 1.0, -8.0), 0.0)])
def test_line_angle_is_smaller_unsigned_angle_in_radians(api, observed, coefficients, expected):
    line_type = api("computation_types", "LineValue")
    result = api("geometry_ops", "line_angle")(
        observed(line_type((0.0, 1.0, -10.0))), observed(line_type(coefficients)),
    )
    assert result.valid and result.value == pytest.approx(expected)
    assert result.space.unit == "rad"


def test_d10_sampled_diameter_spread_is_not_an_ellipse_axis(api, observed):
    circle = observed(api("computation_types", "CircleValue")((0.0, 0.0), 5.0))
    result = api("geometry_ops", "sampled_diameter_spread")(
        circle, observed(np.array([[3.0, 0.0], [0.0, 5.0], [-4.0, 0.0]])),
    )
    assert result.valid and result.value == pytest.approx(4.0)


def test_spread_with_one_sample_is_unknown_rather_than_zero(api, observed):
    circle = observed(api("computation_types", "CircleValue")((0.0, 0.0), 5.0))
    result = api("geometry_ops", "sampled_diameter_spread")(
        circle, observed(np.array([[3.0, 0.0]])),
    )
    assert not result.valid and result.value is None


def test_line_fit_exposes_actual_signed_residuals(api, space):
    result = api("geometric_fits", "fit_line_observation")(
        np.array([[0.0, 9.0], [0.0, 11.0], [20.0, 9.0], [20.0, 11.0]]), space=space(),
    )
    fit = result.diagnostics["fit"]
    assert result.valid and result.value.coefficients == pytest.approx((0.0, 1.0, -10.0))
    np.testing.assert_allclose(fit.residuals, [-1.0, 1.0, -1.0, 1.0])
    assert fit.rms_error == pytest.approx(1.0)
    assert fit.requested_probe_count is None and fit.successful_probe_count is None


def test_circle_fit_recovers_known_center_radius_and_zero_residual(api, space):
    result = api("geometric_fits", "fit_circle_observation")(
        np.array([[8.0, 4.0], [3.0, 9.0], [-2.0, 4.0], [3.0, -1.0]]), space=space(),
    )
    assert result.valid
    assert result.value.center == pytest.approx((3.0, 4.0))
    assert result.value.radius == pytest.approx(5.0)
    assert result.diagnostics["fit"].rms_error == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name,points,reason", [
    ("fit_line_observation", [[1.0, 1.0]], "insufficient_samples"),
    ("fit_line_observation", [[1.0, 1.0], [1.0, 1.0]], "coincident_points"),
    ("fit_circle_observation", [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], "collinear_points"),
])
def test_degenerate_sample_sets_are_domain_failures(api, space, name, points, reason):
    result = api("geometric_fits", name)(np.array(points), space=space())
    assert not result.valid and result.value is None and result.reason == reason


def test_nonfinite_fit_samples_are_contract_errors(api, space):
    with pytest.raises(api("computation_types", "ComputationContractError")):
        api("geometric_fits", "fit_line_observation")(
            np.array([[0.0, 1.0], [float("nan"), 2.0]]), space=space(),
        )


# ---------------------------------------------------------------------------
# Segment-to-segment average distance (composed ``TwoLinesDistance``)
# ---------------------------------------------------------------------------

def _segment(api, observed, start, end):
    """Build a segment observation from two endpoints, with consistent coefficients."""
    math = __import__("math")
    dx, dy = end[0] - start[0], end[1] - start[1]
    norm = math.hypot(dx, dy)
    # A collapsed segment has no direction; use +x so the payload stays valid so
    # that the domain check under test (zero length) is the one that fires.
    a, b = (-dy / norm, dx / norm) if norm > 0.0 else (0.0, 1.0)
    c = -(a * start[0] + b * start[1])
    line_value = api("computation_types", "LineValue")((a, b, c), start=start, end=end)
    return observed(line_value)


def _rotated_about_midpoint(start, end, degrees):
    """Rotate a segment about its own midpoint, keeping the midpoint exact."""
    math = __import__("math")
    mx, my = (start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0
    half_x, half_y = (end[0] - start[0]) / 2.0, (end[1] - start[1]) / 2.0
    angle = math.radians(degrees)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotated = (half_x * cos_a - half_y * sin_a, half_x * sin_a + half_y * cos_a)
    return ((mx - rotated[0], my - rotated[1]), (mx + rotated[0], my + rotated[1]))


def test_segment_distance_of_parallel_segments_is_the_line_gap(api, observed):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    other = _segment(api, observed, (20.0, 10.0), (60.0, 10.0))
    result = api("geometry_ops", "segment_distance")(datum, other)
    assert result.valid and result.value == pytest.approx(10.0)
    assert result.diagnostics["tilt_deg"] == pytest.approx(0.0)


@pytest.mark.parametrize("tilt_deg", [1.0, 5.0, 30.0])
def test_segment_distance_ignores_rotation_about_the_measured_midpoint(
    api, observed, tilt_deg,
):
    """The average is unchanged by a tilt about the measured segment's midpoint."""
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    start, end = _rotated_about_midpoint((20.0, 10.0), (60.0, 10.0), tilt_deg)
    result = api("geometry_ops", "segment_distance")(datum, _segment(api, observed,
                                                                     start, end))
    assert result.valid and result.value == pytest.approx(10.0, abs=1e-9)
    assert result.diagnostics["tilt_deg"] == pytest.approx(tilt_deg, abs=1e-9)


def test_segment_distance_reports_tilt_and_wedge(api, observed):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    start, end = _rotated_about_midpoint((20.0, 10.0), (60.0, 10.0), 3.0)
    other = _segment(api, observed, start, end)
    result = api("geometry_ops", "segment_distance")(datum, other)
    diagnostics = result.diagnostics
    assert result.valid
    assert diagnostics["wedge"] == pytest.approx(result.diagnostics["wedge"])
    assert diagnostics["wedge"] == pytest.approx(40.0 * np.sin(np.radians(3.0)), abs=1e-9)
    low, high = diagnostics["endpoint_signed_distances"]
    assert (low + high) / 2.0 == pytest.approx(diagnostics["distance_forward"])
    assert high - low == pytest.approx(diagnostics["wedge"])
    assert diagnostics["mean_absolute_distance"] == pytest.approx(10.0, abs=1e-9)
    angle = api("geometry_ops", "line_angle")(datum, other)
    assert diagnostics["tilt_deg"] == pytest.approx(np.degrees(angle.value))


def test_segment_distance_reports_what_the_swapped_roles_would_say(api, observed):
    """``distance_reverse`` is the other datum's answer, not a second opinion.

    With an offset pair the reverse term mixes the tilt with the tangential
    midpoint offset, so the two figures legitimately disagree; the forward value
    is the perpendicular distance from the measured midpoint and cannot drift.
    """
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    start, end = _rotated_about_midpoint((20.0, 10.0), (60.0, 10.0), 3.0)
    other = _segment(api, observed, start, end)
    forward = api("geometry_ops", "segment_distance")(datum, other)
    # The reversed figure is reported as a diagnostic: a swapped *call* still
    # picks the longer segment as the datum, so it returns the same value.
    sin_b, cos_b = np.sin(np.radians(3.0)), np.cos(np.radians(3.0))
    expected_reverse = abs(-sin_b * 10.0 + cos_b * (-10.0))
    assert forward.diagnostics["distance_reverse"] == pytest.approx(expected_reverse)
    assert forward.diagnostics["swap_delta"] == pytest.approx(
        abs(10.0 - expected_reverse))
    # 100 vs 40 px is not a near tie, so the datum rule itself is not at risk.
    assert forward.diagnostics["warnings"] == []
    assert forward.diagnostics["warnings"] == []


def test_segment_distance_is_order_independent_because_the_longer_segment_is_the_datum(
    api, observed,
):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    other = _segment(api, observed, (20.0, 10.0), (60.0, 10.0))
    forward = api("geometry_ops", "segment_distance")(datum, other)
    reverse = api("geometry_ops", "segment_distance")(other, datum)
    assert forward.value == pytest.approx(reverse.value)
    assert forward.diagnostics["reference"] == "line_a"
    assert reverse.diagnostics["reference"] == "line_b"


def test_segment_distance_on_equal_lengths_uses_the_first_segment_as_the_datum(
    api, observed,
):
    first = _segment(api, observed, (0.0, 0.0), (50.0, 0.0))
    second = _segment(api, observed, (0.0, 4.0), (50.0, 4.0))
    result = api("geometry_ops", "segment_distance")(first, second)
    assert result.valid and result.diagnostics["reference"] == "line_a"
    assert result.value == pytest.approx(4.0)


@pytest.mark.parametrize("tilt_deg", [50.0])
def test_a_tilt_beyond_the_limit_is_refused_rather_than_averaged(api, observed, tilt_deg):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    start, end = _rotated_about_midpoint((20.0, 10.0), (60.0, 10.0), tilt_deg)
    result = api("geometry_ops", "segment_distance")(datum,
                                                     _segment(api, observed, start, end))
    assert not result.valid and result.value is None and result.reason == "not_parallel"
    assert result.diagnostics["tilt_deg"] > 45.0


def test_segment_distance_requires_endpoints(api, observed):
    infinite = observed(api("computation_types", "LineValue")((0.0, 1.0, -10.0)))
    finite = _segment(api, observed, (0.0, 0.0), (10.0, 0.0))
    result = api("geometry_ops", "segment_distance")(infinite, finite)
    assert not result.valid and result.reason == "missing_endpoints"


def test_a_zero_length_segment_is_a_domain_failure_not_a_direction(
    api, observed,
):
    collapsed = _segment(api, observed, (5.0, 0.0), (5.0, 0.0))
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    result = api("geometry_ops", "segment_distance")(datum, collapsed)
    assert not result.valid and result.reason == "degenerate_segment"


def test_even_invalid_segments_cannot_hide_a_space_mismatch(api, observed, space):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    foreign = observed(api("computation_types", "LineValue")((0.0, 1.0, 0.0),
                                                             start=(0.0, 0.0),
                                                             end=(10.0, 0.0)),
                       frame="other-camera")
    with pytest.raises(api("computation_types", "ComputationContractError")):
        api("geometry_ops", "segment_distance")(datum, foreign)


def test_segment_distance_flags_no_tangential_overlap(api, observed):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    beyond = _segment(api, observed, (150.0, 5.0), (170.0, 5.0))
    result = api("geometry_ops", "segment_distance")(datum, beyond)
    assert result.valid and result.value == pytest.approx(5.0)
    assert result.diagnostics["tangential_overlap"] == pytest.approx(0.0)
    assert "no_tangential_overlap" in result.diagnostics["warnings"]


def test_segment_distance_flags_partial_overlap(api, observed):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    straddling = _segment(api, observed, (90.0, 10.0), (110.0, 10.0))
    result = api("geometry_ops", "segment_distance")(datum, straddling)
    assert result.valid and result.value == pytest.approx(10.0)
    assert result.diagnostics["tangential_overlap"] == pytest.approx(0.5)
    assert "partial_overlap" in result.diagnostics["warnings"]


def test_tilting_alone_does_not_look_like_missing_overlap(api, observed):
    """A tilt shortens the projection; that must not be reported as a gap."""
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    start, end = _rotated_about_midpoint((20.0, 10.0), (60.0, 10.0), 10.0)
    result = api("geometry_ops", "segment_distance")(datum,
                                                     _segment(api, observed, start, end))
    assert result.diagnostics["tangential_overlap"] == pytest.approx(1.0)
    assert "partial_overlap" not in result.diagnostics["warnings"]


def test_segment_distance_flags_an_actual_crossing(api, observed):
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    crossing = _segment(api, observed, (40.0, -5.0), (60.0, 5.0))
    result = api("geometry_ops", "segment_distance")(datum, crossing)
    assert result.valid and result.value == pytest.approx(0.0, abs=1e-9)
    assert "segments_cross" in result.diagnostics["warnings"]


def test_segment_distance_warns_when_the_datum_choice_is_a_near_tie(api, observed):
    """Nearly equal lengths + an offset + a tilt: the datum rule is at risk.

    The forward figure is still exactly the perpendicular distance from the
    measured midpoint to the datum's line, but the *other* datum would answer
    several percent differently, and a small change in the measured extents could
    flip which one is longer.  That has to be visible in the result.
    """
    datum = _segment(api, observed, (0.0, 0.0), (100.0, 0.0))
    # 102 px long, so the datum choice is deterministic, but within the near-tie band.
    start, end = _rotated_about_midpoint((4.0, 10.0), (106.0, 10.0), 5.0)
    result = api("geometry_ops", "segment_distance")(datum,
                                                     _segment(api, observed, start, end))
    sin_b, cos_b = np.sin(np.radians(5.0)), np.cos(np.radians(5.0))
    expected = abs(-sin_b * (50.0 - 55.0) + cos_b * (0.0 - 10.0))
    assert result.valid and result.value == pytest.approx(expected)
    assert result.diagnostics["reference"] == "line_b"
    assert result.diagnostics["swap_delta"] > 0.02 * result.value
    assert "datum_choice_matters" in result.diagnostics["warnings"]
