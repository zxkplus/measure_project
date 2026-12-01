"""Display endpoints versus measured extent on line results.

A ``FitLine`` inflates its drawn segment by 10% of the sample span at each end so
the line does not stop exactly on the outermost probe.  The composed segment
distance picks its datum by length and reports both lengths, so that overhang
must never reach the comparison — otherwise a mixed ``FitLine`` /
``TwoPointsLine`` pair can pick the wrong datum and overstate its wedge.

These tests pin the rule (measured preferred, display fallback) and the numbers
it produces, without needing an image.
"""

import math

import numpy as np
import pytest

from measure.geometric_fits import fit_line_points
from measure.measure_workflow import (
    DistanceResult,
    LineResult,
    MeasureObject,
    TwoLinesDistanceObject,
)


def span(start_xy, end_xy):
    """Euclidean length of one ``(x, y)`` endpoint pair."""
    return math.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])


class _MockLine(MeasureObject):
    """Line object that publishes a prepared result, like the real primitives."""

    def __init__(self, label, a, b, c, start, end, measured=None):
        super().__init__(label)
        extra = {}
        if measured is not None:
            extra = {
                "measured_start_row": measured[0][1],
                "measured_start_col": measured[0][0],
                "measured_end_row": measured[1][1],
                "measured_end_col": measured[1][0],
            }
        self.result = LineResult(
            label=label, a=a, b=b, c=c,
            start_row=start[1], start_col=start[0],
            end_row=end[1], end_col=end[0],
            valid=True, **extra,
        )

    def result_type(self):
        return "line"

    def measure(self, image):
        return self.result

    def to_dict(self):
        return {"object_type": "_MockLine"}

    @classmethod
    def from_dict(cls, label, data):
        return cls(label, 0.0, 1.0, 0.0, (0.0, 0.0), (0.0, 1.0))


def _distance(a, b):
    """Run one composed segment distance on two prepared line objects."""
    obj = TwoLinesDistanceObject("d", a.label, b.label)
    obj._input_objects = [a, b]
    return obj.measure(np.zeros((1, 1)))


class TestFitLineEndpoints:
    """``fit_line_points`` must expose both extents."""

    @pytest.mark.parametrize(
        "points, expected",
        [
            # (x, y) samples, measured span along the fitted direction
            ([(0.0, 0.0), (100.0, 0.0)], 100.0),
            ([(0.0, i * 100.0 / 9) for i in range(10)], 100.0),
            ([(0.0, i * 100.0 / 9 + 0.3 * (i % 2)) for i in range(10)], 100.3),
        ],
        ids=["two-points", "ten-probes", "noisy"],
    )
    def test_measured_extent_is_the_sample_span(self, points, expected):
        data = fit_line_points(points)
        measured = span(data["measured_start"], data["measured_end"])
        display = span(data["start"], data["end"])

        assert measured == pytest.approx(expected, abs=1e-9)
        assert display == pytest.approx(1.2 * measured, abs=1e-9)

    def test_measured_endpoints_lie_on_the_fitted_line(self):
        data = fit_line_points([(0.0, i * 30.0) for i in range(6)])
        a, b, c = data["params"]
        for point in (data["measured_start"], data["measured_end"]):
            row, col = point
            assert abs(a * col + b * row + c) < 1e-9


class TestSegmentEndpoints:
    """The single endpoint-selection rule used by every segment consumer."""

    def test_falls_back_to_the_display_pair(self):
        line = LineResult(label="l", a=0.0, b=1.0, c=0.0,
                          start_row=0.0, start_col=-5.0, end_row=0.0, end_col=115.0)
        assert line.segment_endpoints() == ((-5.0, 0.0), (115.0, 0.0))

    def test_prefers_the_measured_pair(self):
        line = LineResult(label="l", a=0.0, b=1.0, c=0.0,
                          start_row=0.0, start_col=-5.0, end_row=0.0, end_col=115.0,
                          measured_start_row=0.0, measured_start_col=0.0,
                          measured_end_row=0.0, measured_end_col=100.0)
        assert line.segment_endpoints() == ((0.0, 0.0), (100.0, 0.0))

    def test_display_length_is_unchanged_by_the_extra_fields(self):
        """``length`` still describes the drawn segment, not the measured one."""
        line = LineResult(label="l", a=0.0, b=1.0, c=0.0,
                          start_row=0.0, start_col=-5.0, end_row=0.0, end_col=115.0,
                          measured_start_row=0.0, measured_start_col=0.0,
                          measured_end_row=0.0, measured_end_col=100.0)
        assert line.length == pytest.approx(120.0)


class TestSegmentDistanceUsesTheMeasuredExtent:
    """The measured extent fixes the datum choice, the lengths and the wedge."""

    @staticmethod
    def _parallel_pair(with_measured):
        """A ``FitLine`` (120 measured / 144 drawn) plus an exact 130 segment."""
        measured = ((0.0, 0.0), (120.0, 0.0)) if with_measured else None
        fit_line = _MockLine("a", 0.0, 1.0, 0.0, (-12.0, 0.0), (132.0, 0.0),
                             measured=measured)
        two_points = _MockLine("b", 0.0, 1.0, -10.0, (0.0, 10.0), (130.0, 10.0))
        return fit_line, two_points

    def test_value_is_invariant_to_the_display_overhang(self):
        """Only the overhang differs, so the reported distance cannot move."""
        measured_line, other = self._parallel_pair(True)
        display_line, _ = self._parallel_pair(False)

        with_measured = _distance(measured_line, other)
        with_display = _distance(display_line, other)

        assert isinstance(with_measured, DistanceResult)
        assert with_measured.valid and with_display.valid
        assert with_measured.value == pytest.approx(10.0)
        assert with_display.value == pytest.approx(with_measured.value)

    def test_datum_is_chosen_by_measured_length(self):
        """Drawn 144 > 130, measured 120 < 130: the datum flips to ``line_b``."""
        measured_line, other = self._parallel_pair(True)
        result = _distance(measured_line, other)

        assert result.meta["reference"] == "line_b"
        assert result.meta["reference_length"] == pytest.approx(130.0)
        assert result.meta["other_length"] == pytest.approx(120.0)

    def test_display_endpoints_would_choose_the_other_datum(self):
        """Without the measured pair the same geometry picks ``line_a``."""
        display_line, other = self._parallel_pair(False)
        result = _distance(display_line, other)

        assert result.meta["reference"] == "line_a"
        assert result.meta["other_length"] == pytest.approx(130.0)

    def test_wedge_uses_the_measured_span(self):
        """A tilted pair spreads over the measured span, not the drawn one."""
        slope = 0.05
        norm = math.hypot(slope, 1.0)
        tilted = _MockLine("b", slope / norm, -1.0 / norm, 10.0 / norm,
                           (0.0, 10.0), (100.0, 10.0 + slope * 100.0))
        fit_line = _MockLine("a", 0.0, 1.0, 0.0, (-6.0, 0.0), (66.0, 0.0),
                             measured=((0.0, 0.0), (60.0, 0.0)))

        result = _distance(fit_line, tilted)

        assert result.valid
        assert result.meta["reference"] == "line_b"
        assert result.meta["wedge"] == pytest.approx(slope * 60.0 / norm, rel=1e-9)
        assert result.meta["wedge"] != pytest.approx(slope * 72.0 / norm, rel=1e-3)


class TestOneRuleAcrossLayers:
    """The engine and the v2 adapter must choose the same endpoint pair.

    ``measured_segment_endpoints`` is the single definition; both layers call it, so
    these assertions would fail as soon as one of them started deciding on its own.
    """

    DISPLAY = ((-5.0, 0.0), (115.0, 0.0))
    MEASURED_INNER = ((0.0, 0.0), (100.0, 0.0))

    @pytest.mark.parametrize(
        "measured",
        [None, MEASURED_INNER, ((1.0, 0.0), None), (None, (99.0, 0.0))],
        ids=["none", "complete", "half-start", "half-end"],
    )
    def test_engine_and_v2_agree(self, measured):
        from measure.geometry_ops import measured_segment_endpoints
        from measure_api.v2.atomic_types import Line as V2Line
        from measure_api.v2.families.geometry import _segment_value

        measured_start, measured_end = measured if measured else (None, None)
        (display_start, display_end) = self.DISPLAY

        shared = measured_segment_endpoints(
            display_start, display_end, measured_start, measured_end)

        engine_line = LineResult(
            label="l", a=0.0, b=1.0, c=0.0,
            start_row=display_start[1], start_col=display_start[0],
            end_row=display_end[1], end_col=display_end[0],
            measured_start_row=None if measured_start is None else measured_start[1],
            measured_start_col=None if measured_start is None else measured_start[0],
            measured_end_row=None if measured_end is None else measured_end[1],
            measured_end_col=None if measured_end is None else measured_end[0],
        )
        assert engine_line.segment_endpoints() == shared

        v2_line = V2Line(
            valid=True, a=0.0, b=1.0, c=0.0,
            start={"x": display_start[0], "y": display_start[1]},
            end={"x": display_end[0], "y": display_end[1]},
            start_measured=None if measured_start is None
            else {"x": measured_start[0], "y": measured_start[1]},
            end_measured=None if measured_end is None
            else {"x": measured_end[0], "y": measured_end[1]},
        )
        built = _segment_value(v2_line)
        assert (built.start, built.end) == shared

    def test_a_half_recorded_pair_never_mixes_the_two_layers(self):
        """One measured endpoint must not be paired with an inflated display one."""
        from measure.geometry_ops import measured_segment_endpoints

        (display_start, display_end) = self.DISPLAY
        assert measured_segment_endpoints(
            display_start, display_end, (0.0, 0.0), None
        ) == (display_start, display_end)
