"""Typed observations and geometric ports shared by atomic operations and recipes."""

from typing import List, Optional, Tuple

from pydantic import Field, model_validator

from measure_api.v2.models import Point, StrictModel


class Observation(StrictModel):
    """Validity describes the observation, independently of execution and business limits."""

    valid: bool
    reason: Optional[str] = None
    frame: str = Field(default='source', min_length=1)
    unit: str = Field(default='px', min_length=1)


class PositionedPoint(Observation):
    point: Optional[Point] = None


class Scalar(Observation):
    value: Optional[float] = None


class Line(Observation):
    """Normalized infinite a*x+b*y+c=0 line with optional endpoints.

    ``start``/``end`` are the segment this line is drawn and reported with.  A
    fitted line inflates them by 10% of the sample span at each end so the drawing
    does not stop exactly on the outermost probe; ``start_measured``/``end_measured``
    carry the support the probes actually covered.  They are absent when the
    displayed endpoints already are the measured extent (a two-point segment), so a
    consumer must fall back to ``start``/``end`` — use ``measured_or_display()``
    rather than reading the fields directly.
    """

    a: Optional[float] = None
    b: Optional[float] = None
    c: Optional[float] = None
    start: Optional[Point] = None
    end: Optional[Point] = None
    start_measured: Optional[Point] = None
    end_measured: Optional[Point] = None

    def measured_or_display(self) -> Tuple[Optional[Point], Optional[Point]]:
        """Return the endpoints describing the real measured support.

        Segment lengths, datum choice and tangential overlap must use this pair: a
        fitted line's displayed segment is 20% longer than what its probes covered.

        Returns:
            The measured pair when both points are present, otherwise ``start``/``end``.
        """
        if self.start_measured is not None and self.end_measured is not None:
            return self.start_measured, self.end_measured
        return self.start, self.end

    @model_validator(mode='after')
    def normalize(self) -> 'Line':
        """Reject missing or degenerate valid coefficients; normalize external lines.

        Returns:
            This line with unit-normalized coefficients and validated nondegenerate geometry.
        """
        if self.valid:
            if self.a is None or self.b is None or self.c is None:
                raise ValueError('Valid line requires a, b and c')
            norm = (self.a * self.a + self.b * self.b) ** 0.5
            if norm <= 1e-12:
                raise ValueError('Line normal must be nonzero')
            self.a, self.b, self.c = self.a / norm, self.b / norm, self.c / norm
        return self


class Circle(Observation):
    center: Optional[Point] = None
    radius: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode='after')
    def check_circle(self) -> 'Circle':
        """Usable circles require an observed center and positive radius.

        Returns:
            This circle after validating its observed center and positive radius.
        """
        if self.valid and (self.center is None or self.radius is None):
            raise ValueError('Valid circle requires center and positive radius')
        return self


class FitDiagnostics(StrictModel):
    sample_count: int
    requested_probe_count: int = 0
    successful_probe_count: int = 0
    residuals: List[float] = Field(default_factory=list)
    mean_absolute_error: Optional[float] = None
    max_absolute_error: Optional[float] = None
    rms_error: Optional[float] = None
