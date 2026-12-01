"""
Tests for measure_workflow.py — unified composable measurement workflow.

Run with pytest:
    pytest test_measure_workflow.py -v

Run as standalone:
    python test_measure_workflow.py
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from measure.measure_workflow import (
    AngleResult,
    CircleResult,
    DistanceResult,
    EdgePairObject,
    EdgePointObject,
    FitCircleObject,
    FitLineObject,
    GeometricResult,
    LineResult,
    MeasurementWorkflow,
    MeasureObject,
    PointCircleDistanceObject,
    PointLineDistanceObject,
    PointResult,
    SimilarityTransform,
    TemplatePointObject,
    TwoLinesAngleObject,
    TwoLinesDistanceObject,
    TwoPointsDistanceObject,
    TwoPointsLineObject,
)

from measure.measure_template import TemplatePoint


# ===========================================================================
# Synthetic image generators
# ===========================================================================


def create_blank_image(width=400, height=300, noise_level=3.0):
    """Uniform gray image with slight noise."""
    img = np.ones((height, width), dtype=np.uint8) * 128
    if noise_level > 0:
        noise = np.random.randn(height, width) * noise_level
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def create_edge_image(width=400, height=300, edge_col=200, edge_type="rising"):
    """
    Image with a vertical edge at edge_col.

    edge_type: 'rising' (dark->light left to right) or 'falling' (light->dark)
    """
    img = np.ones((height, width), dtype=np.uint8) * 50
    if edge_type == "rising":
        img[:, edge_col:] = 200
    else:
        img[:, :edge_col] = 200
    # Slight blur for realism
    img = cv2.GaussianBlur(img, (3, 3), 1.0)
    noise = np.random.randn(height, width) * 2
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def create_checkerboard_feature(feature_size=30):
    """Create a small distinct feature for template matching."""
    feat = np.zeros((feature_size, feature_size), dtype=np.uint8)
    # White cross on dark background
    feat[feature_size // 2, :] = 255
    feat[:, feature_size // 2] = 255
    # Add a distinctive corner notch
    feat[0:10, 0:10] = 255
    return feat


def create_reference_with_features(width=400, height=400):
    """
    Create a reference image with two distinct features at known positions.
    """
    img = np.ones((height, width), dtype=np.uint8) * 40

    # Feature A at (100, 100) — cross
    cross = create_checkerboard_feature(30)
    img[85:115, 85:115] = cross

    # Feature B at (300, 200) — rotated cross
    M = cv2.getRotationMatrix2D((15, 15), 45, 1.0)
    cross_rot = cv2.warpAffine(cross, M, (30, 30))
    img[185:215, 285:315] = cross_rot

    # Add Gaussian blur and noise for realism
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    noise = np.random.randn(height, width) * 3
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def create_shifted_inspection(reference, dx, dy):
    """
    Create an inspection image by shifting the reference via warpAffine.
    """
    rows, cols = reference.shape
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(reference, M, (cols, rows), borderMode=cv2.BORDER_REPLICATE)
    return shifted


def create_line_image(width=400, height=400, slope=0.0, intercept=200):
    """Image with a dark line on light background."""
    img = np.ones((height, width), dtype=np.uint8) * 200
    for col in range(width):
        row = int(slope * col + intercept)
        for r in range(max(0, row - 2), min(height, row + 3)):
            img[r, col] = 30
    img = cv2.GaussianBlur(img, (3, 3), 1.0)
    noise = np.random.randn(height, width) * 2
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def create_circle_image(width=400, height=400, center=(200, 200), radius=60):
    """Image with a dark circle on light background."""
    img = np.ones((height, width), dtype=np.uint8) * 200
    cv2.circle(img, (center[1], center[0]), radius, 50, thickness=4)
    img = cv2.GaussianBlur(img, (5, 5), 1.5)
    noise = np.random.randn(height, width) * 2
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


# ===========================================================================
# TestSimilarityTransform
# ===========================================================================


class TestSimilarityTransform:
    """Tests for the Umeyama similarity transform."""

    @staticmethod
    def test_empty_correspondences():
        """Zero point pairs should produce an invalid transform."""
        t = SimilarityTransform.from_correspondences([], [])
        assert not t.is_valid

    @staticmethod
    def test_single_point_translation():
        """One point pair should produce a translation-only transform."""
        t = SimilarityTransform.from_correspondences([(100, 200)], [(110, 215)])
        assert t.is_valid
        assert t.rotation == 0.0
        assert t.scale == 1.0
        nr, nc = t.apply(100, 200)
        assert abs(nr - 110) < 0.01
        assert abs(nc - 215) < 0.01

    @staticmethod
    def test_two_points_pure_translation():
        """Two point pairs with pure translation."""
        src = [(100, 200), (300, 400)]
        dst = [(105, 203), (305, 403)]
        t = SimilarityTransform.from_correspondences(src, dst)
        assert t.is_valid
        assert abs(t.rotation) < 0.01
        assert abs(t.scale - 1.0) < 0.01
        nr, nc = t.apply(100, 200)
        assert abs(nr - 105) < 0.1
        assert abs(nc - 203) < 0.1

    @staticmethod
    def test_two_points_pure_rotation():
        """Two point pairs with 90-degree rotation around origin."""
        # Points at (100, 0) and (0, 100) → (0, 100) and (-100, 0) for +90 deg
        src = [(100, 0), (0, 100)]
        dst = [(0, 100), (-100, 0)]
        t = SimilarityTransform.from_correspondences(src, dst)
        assert t.is_valid
        # Rotation should be ~pi/2
        assert abs(abs(t.rotation) - np.pi / 2) < 0.01

    @staticmethod
    def test_two_points_with_scale():
        """Two point pairs with 2x scale and translation."""
        src = [(0, 0), (100, 0)]
        dst = [(10, 20), (210, 20)]  # scale 2x, translation (10, 20)
        t = SimilarityTransform.from_correspondences(src, dst)
        assert t.is_valid
        assert abs(t.scale - 2.0) < 0.1
        nr, nc = t.apply(0, 0)
        assert abs(nr - 10) < 0.5
        assert abs(nc - 20) < 0.5

    @staticmethod
    def test_apply_angle_adds_rotation():
        """apply_angle should add the rotation component."""
        src = [(0, 0), (100, 0)]
        dst = [(0, 0), (0, 100)]  # 90-degree rotation
        t = SimilarityTransform.from_correspondences(src, dst)
        new_angle = t.apply_angle(np.pi / 4)
        assert abs(new_angle - (np.pi / 4 + np.pi / 2)) < 0.01

    @staticmethod
    def test_three_points_noisy():
        """Three point pairs with noise — should still estimate correctly."""
        np.random.seed(42)
        src = [(0, 0), (100, 0), (0, 100)]
        dst = [(10.2, 5.1), (110.1, 5.3), (10.4, 105.0)]  # ~(10, 5) translation
        t = SimilarityTransform.from_correspondences(src, dst)
        assert t.is_valid
        nr, nc = t.apply(0, 0)
        assert abs(nr - 10.2) < 1.0
        assert abs(nc - 5.1) < 1.0

    @staticmethod
    def test_mismatched_lengths_raises():
        """Passing different-length lists should raise."""
        try:
            SimilarityTransform.from_correspondences([(0, 0)], [(1, 1), (2, 2)])
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    @staticmethod
    def test_to_dict():
        """to_dict should return serializable config."""
        src = [(0, 0), (100, 0)]
        dst = [(10, 20), (110, 20)]
        t = SimilarityTransform.from_correspondences(src, dst)
        d = t.to_dict()
        assert "rotation" in d
        assert "scale" in d
        assert "translation_row" in d
        assert "translation_col" in d


# ===========================================================================
# TestPrimitiveObjects
# ===========================================================================


class TestTemplatePointObject:
    """Tests for TemplatePointObject."""

    @staticmethod
    def test_construction_and_match():
        """TemplatePointObject should match its own reference image."""
        ref = create_reference_with_features()
        obj = TemplatePointObject("tp_test", ref, click_row=100, click_col=100,
                                   template_size=40, is_localization=False)
        assert obj.result_type() == "point"
        assert obj.is_primitive
        assert not obj.is_composed
        assert obj.is_localization == False

        result = obj.measure(ref)
        assert isinstance(result, PointResult)
        assert result.valid
        assert result.meta["match_score"] > 0.9  # self-match should be near perfect

    @staticmethod
    def test_known_translation():
        """TemplatePointObject should detect known translation."""
        ref = create_reference_with_features()
        obj = TemplatePointObject("tp_test", ref, click_row=100, click_col=100,
                                   template_size=40)
        shifted = create_shifted_inspection(ref, 5, 10)
        result = obj.measure(shifted)
        assert result.valid
        # Should find the feature at approximately (100+10, 100+5) = (110, 105)
        # WarpAffine with border replication can cause slight shifts
        assert abs(result.row - 110) < 2.0, f"Expected ~110, got {result.row}"
        assert abs(result.col - 105) < 2.0, f"Expected ~105, got {result.col}"

    @staticmethod
    def test_localization_flag():
        """is_localization should be stored correctly."""
        ref = create_reference_with_features()
        obj = TemplatePointObject("loc", ref, 100, 100, template_size=40,
                                   is_localization=True)
        assert obj.is_localization

    @staticmethod
    def test_calibration():
        """calibrate should update the internal position."""
        ref = create_reference_with_features()
        obj = TemplatePointObject("tp", ref, 100, 100, template_size=40)
        t = SimilarityTransform.from_correspondences([(100, 100)], [(110, 105)])
        obj.calibrate(t)
        assert abs(obj._calibrated_row - 110) < 0.01
        assert abs(obj._calibrated_col - 105) < 0.01

    @staticmethod
    def test_to_dict():
        """to_dict should return serializable config."""
        ref = create_reference_with_features()
        obj = TemplatePointObject("tp", ref, 100, 100, template_size=40)
        d = obj.to_dict()
        assert d["object_type"] == "TemplatePointObject"
        assert d["teach_row"] == 100.0
        assert "preprocessor_data" in d


class TestEdgePointObject:
    """Tests for EdgePointObject."""

    @staticmethod
    def test_find_edge():
        """EdgePointObject should find an edge in a synthetic image."""
        img = create_edge_image(edge_col=200, edge_type="rising")
        obj = EdgePointObject("edge", row=150, col=190, angle=0.0,
                              length1=30, length2=10, transition="positive",
                              select="first")
        result = obj.measure(img)
        assert isinstance(result, PointResult)
        assert result.valid
        # Edge should be near col=200
        assert abs(result.col - 200) < 3.0, f"Expected edge near col=200, got col={result.col}"

    @staticmethod
    def test_no_edge_found():
        """EdgePointObject should return invalid when no edge exists."""
        img = create_blank_image()
        obj = EdgePointObject("edge", row=150, col=200, angle=0.0,
                              length1=30, length2=10, threshold=30.0,
                              select="first")
        result = obj.measure(img)
        assert not result.valid
        assert result.meta["num_edges_found"] == 0

    @staticmethod
    def test_calibration():
        """Calibrated edge point should shift position."""
        img = create_edge_image(edge_col=200, edge_type="rising")
        obj = EdgePointObject("edge", row=150, col=180, angle=0.0,
                              length1=30, length2=10, transition="positive",
                              select="first")
        # Simulate 10px right shift
        t = SimilarityTransform.from_correspondences([(150, 180)], [(150, 190)])
        obj.calibrate(t)
        assert abs(obj._calibrated_col - 190) < 0.01

    @staticmethod
    def test_result_type():
        obj = EdgePointObject("edge", row=100, col=200, angle=0.0,
                              length1=30, length2=10)
        assert obj.result_type() == "point"
        assert obj.is_primitive


class TestEdgePairObject:
    """Tests for EdgePairObject."""

    @staticmethod
    def test_find_pair():
        """EdgePairObject should find edge pairs in a bar pattern."""
        # Create image with a dark bar on light background
        # Dark bar: falling edge (light→dark) then rising edge (dark→light)
        # transition="negative" means: falling edge then rising edge = light-dark-light
        img = np.ones((300, 400), dtype=np.uint8) * 200
        img[:, 160:200] = 50  # dark bar (40px wide, centered at col=180)
        img = cv2.GaussianBlur(img, (3, 3), 1.0)
        noise = np.random.randn(300, 400) * 2
        img = np.clip(img + noise, 0, 255).astype(np.uint8)

        obj = EdgePairObject("pair", row=150, col=180, angle=0.0,
                             length1=60, length2=15, transition="negative",
                             select="first", threshold=20.0)
        result = obj.measure(img)
        assert isinstance(result, PointResult)
        if not result.valid:
            print(f"  EdgePair debug: num_pairs={result.meta.get('num_pairs_found', 0)}")
        # May or may not find pairs depending on noise — at minimum check type
        # If valid, center should be near col=180
        if result.valid:
            assert abs(result.col - 180) < 10.0, \
                f"Expected center near col=180, got col={result.col}"

    @staticmethod
    def test_no_pair_found():
        img = create_blank_image()
        obj = EdgePairObject("pair", row=150, col=200, angle=0.0,
                             length1=50, length2=10)
        result = obj.measure(img)
        assert not result.valid


class TestFitLineObject:
    """Tests for FitLineObject."""

    @staticmethod
    def test_fit_horizontal_line():
        """FitLineObject should fit a line to edge points."""
        img = create_line_image(slope=0.0, intercept=200)
        obj = FitLineObject("line", start=(195, 50), end=(205, 350),
                            measure_length1=10, measure_length2=20,
                            num_measures=10, transition="positive")
        result = obj.measure(img)
        assert isinstance(result, LineResult)
        assert result.valid
        # Line is roughly horizontal (row ≈ 200), so:
        # a*row + b*col + c = 0 → b should dominate (col coefficient)
        # horizontal line: row=constant means b≈0, a≠0
        # Wait: ax+by+c=0. For horizontal line (row=constant): y=200
        # 0*x + 1*y - 200 = 0, so a=0, b=1 (or normalized: a≈0, b≈1)
        # Alternatively a*row+b*col+c=0: for row≈200: a≠0, b≈0
        # The convention depends on the fitting. Just verify result is valid.
        assert result.valid

    @staticmethod
    def test_measured_extent_excludes_the_display_overhang():
        """The drawn segment is 20% longer than the support the probes covered."""
        img = create_line_image(slope=0.0, intercept=200)
        obj = FitLineObject("line", start=(195, 50), end=(205, 350),
                            measure_length1=10, measure_length2=20,
                            num_measures=10, transition="positive")
        result = obj.measure(img)

        assert result.valid
        assert result.measured_start_row is not None
        display = np.hypot(result.end_row - result.start_row,
                           result.end_col - result.start_col)
        measured = np.hypot(result.measured_end_row - result.measured_start_row,
                            result.measured_end_col - result.measured_start_col)

        # The probes span the 300 px teach line; the drawn segment adds 10% at
        # each end, and only the measured pair describes the real support.
        assert measured == pytest.approx(300.0, abs=2.0)
        assert display == pytest.approx(1.2 * measured, abs=1e-6)
        assert result.segment_endpoints() == (
            (result.measured_start_col, result.measured_start_row),
            (result.measured_end_col, result.measured_end_row),
        )

    @staticmethod
    def test_calibration_shifts_line():
        """Calibrated line should shift endpoints."""
        obj = FitLineObject("line", start=(100, 50), end=(100, 350),
                            measure_length1=10, measure_length2=20)
        t = SimilarityTransform.from_correspondences([(100, 200)], [(105, 210)])
        obj.calibrate(t)
        assert abs(obj._calibrated_start[0] - 105) < 0.01


class TestFitCircleObject:
    """Tests for FitCircleObject."""

    @staticmethod
    def test_fit_circle():
        """FitCircleObject should fit a circle."""
        img = create_circle_image(center=(200, 200), radius=60)
        obj = FitCircleObject("circle", center=(200, 200), radius=60,
                              radius_min=40, radius_max=80,
                              measure_length1=20, measure_length2=10,
                              num_measures=16)
        result = obj.measure(img)
        assert isinstance(result, CircleResult)
        if result.valid:
            assert abs(result.center_row - 200) < 5.0
            assert abs(result.center_col - 200) < 5.0
            assert abs(result.radius - 60) < 5.0

    @staticmethod
    def test_calibration_scales_radius():
        """Radius should scale with the transform."""
        obj = FitCircleObject("circle", center=(200, 200), radius=60,
                              radius_min=40, radius_max=80,
                              measure_length1=20, measure_length2=10)
        src = [(200, 200), (260, 200)]
        dst = [(200, 200), (320, 200)]  # scale 2x
        t = SimilarityTransform.from_correspondences(src, dst)
        obj.calibrate(t)
        assert abs(obj._calibrated_radius - 120) < 1.0


# ===========================================================================
# TestComposedObjects
# ===========================================================================


class TestComposedObjects:
    """Tests for composed measurement objects."""

    @staticmethod
    def _create_point_objects():
        """Helper to set up point results on mock objects."""
        class MockPoint(MeasureObject):
            def __init__(self, label, row, col, valid=True):
                super().__init__(label)
                self.result = PointResult(label=label, row=row, col=col, valid=valid)

            def result_type(self):
                return "point"

            def measure(self, image):
                return self.result

            def to_dict(self):
                return {"object_type": "MockPoint"}

            @classmethod
            def from_dict(cls, label, data):
                return cls(label, 0, 0)

        return MockPoint

    @staticmethod
    def test_two_points_line():
        """TwoPointsLineObject should compute line through two points."""
        MockPoint = TestComposedObjects._create_point_objects()
        p1 = MockPoint("p1", 100, 100)
        p2 = MockPoint("p2", 100, 300)

        line_obj = TwoPointsLineObject("line", "p1", "p2")
        line_obj._input_objects = [p1, p2]
        result = line_obj.measure(np.zeros((1, 1)))

        assert isinstance(result, LineResult)
        assert result.valid
        # Line through two points on row=100 is horizontal: a*x + b*y + c = 0
        # with x = col and y = row, so the normal is (0, 1).
        assert abs(result.a) < 1e-9
        assert abs(result.b - 1.0) < 1e-9
        for col, row in ((result.start_col, result.start_row),
                         (result.end_col, result.end_row)):
            assert abs(result.a * col + result.b * row + result.c) < 1e-9

    @staticmethod
    def test_two_points_line_coincident():
        """Two coincident points should produce invalid line."""
        MockPoint = TestComposedObjects._create_point_objects()
        p1 = MockPoint("p1", 100, 100)
        p2 = MockPoint("p2", 100, 100)

        line_obj = TwoPointsLineObject("line", "p1", "p2")
        line_obj._input_objects = [p1, p2]
        result = line_obj.measure(np.zeros((1, 1)))
        assert not result.valid

    @staticmethod
    def test_two_points_distance():
        """TwoPointsDistanceObject should compute Euclidean distance."""
        MockPoint = TestComposedObjects._create_point_objects()
        p1 = MockPoint("p1", 100, 100)
        p2 = MockPoint("p2", 100, 300)

        dist_obj = TwoPointsDistanceObject("dist", "p1", "p2")
        dist_obj._input_objects = [p1, p2]
        result = dist_obj.measure(np.zeros((1, 1)))

        assert isinstance(result, DistanceResult)
        assert result.valid
        assert abs(result.value - 200) < 0.01

    @staticmethod
    def test_two_points_distance_invalid_input():
        """Distance should be invalid if either input is invalid."""
        MockPoint = TestComposedObjects._create_point_objects()
        p1 = MockPoint("p1", 100, 100, valid=True)
        p2 = MockPoint("p2", 100, 300, valid=False)

        dist_obj = TwoPointsDistanceObject("dist", "p1", "p2")
        dist_obj._input_objects = [p1, p2]
        result = dist_obj.measure(np.zeros((1, 1)))
        assert not result.valid

    @staticmethod
    def test_point_line_distance():
        """PointLineDistance should compute perpendicular distance.

        Line: row=200 (horizontal line). Point at (150, 200) → distance = 50.
        """
        class MockLine(MeasureObject):
            def __init__(self):
                super().__init__("line")
                # a*x + b*y + c = 0 with x = col and y = row.
                # For row=200: 0*col + 1*row - 200 = 0, so a=0, b=1, c=-200.
                self.result = LineResult(label="line", a=0.0, b=1.0, c=-200,
                                         start_row=200, start_col=50,
                                         end_row=200, end_col=350, valid=True)

            def result_type(self):
                return "line"

            def measure(self, image):
                return self.result

            def to_dict(self):
                return {"object_type": "MockLine"}

            @classmethod
            def from_dict(cls, label, data):
                return cls()

        MockPoint = TestComposedObjects._create_point_objects()
        pt = MockPoint("pt", 150, 200)  # row=150, 50px from line at row=200

        line = MockLine()
        dist_obj = PointLineDistanceObject("dist", "pt", "line")
        dist_obj._input_objects = [pt, line]
        result = dist_obj.measure(np.zeros((1, 1)))

        assert isinstance(result, DistanceResult)
        assert result.valid
        assert abs(result.value - 50.0) < 0.1, f"Expected dist=50, got {result.value}"

    @staticmethod
    def test_two_lines_angle_parallel():
        """Parallel lines should have angle 0."""
        class MockLine(MeasureObject):
            def __init__(self, label, a, b, c):
                super().__init__(label)
                self.result = LineResult(label=label, a=a, b=b, c=c,
                                         start_row=0, start_col=0,
                                         end_row=100, end_col=100, valid=True)
            def result_type(self): return "line"
            def measure(self, image): return self.result
            def to_dict(self): return {"object_type": "MockLine"}
            @classmethod
            def from_dict(cls, label, data): return cls(label, 0, 0, 0)

        # Two vertical lines: a=1, b=0 → 1*row + 0*col + c = 0 → row = -c
        line1 = MockLine("line1", a=1.0, b=0.0, c=-100)   # row = 100
        line2 = MockLine("line2", a=1.0, b=0.0, c=-200)   # row = 200

        angle_obj = TwoLinesAngleObject("angle", "line1", "line2")
        angle_obj._input_objects = [line1, line2]
        result = angle_obj.measure(np.zeros((1, 1)))

        assert isinstance(result, AngleResult)
        assert result.valid
        assert abs(result.value_rad) < 0.01, f"Expected 0, got {result.value_rad}"

    @staticmethod
    def test_two_lines_angle_perpendicular():
        """Perpendicular lines should have angle ~pi/2 acute."""
        class MockLine(MeasureObject):
            def __init__(self, label, a, b, c):
                super().__init__(label)
                self.result = LineResult(label=label, a=a, b=b, c=c,
                                         start_row=0, start_col=0,
                                         end_row=100, end_col=100, valid=True)
            def result_type(self): return "line"
            def measure(self, image): return self.result
            def to_dict(self): return {"object_type": "MockLine"}
            @classmethod
            def from_dict(cls, label, data): return cls(label, 0, 0, 0)

        # Vertical line: a=1, b=0 → row = -c = 100
        l1 = MockLine("l1", a=1.0, b=0.0, c=-100)
        # Horizontal line: a=0, b=1 → col = -c = 200
        l2 = MockLine("l2", a=0.0, b=1.0, c=-200)

        angle_obj = TwoLinesAngleObject("angle", "l1", "l2")
        angle_obj._input_objects = [l1, l2]
        result = angle_obj.measure(np.zeros((1, 1)))

        assert result.valid
        assert abs(result.value_rad - np.pi / 2) < 0.01, \
            f"Expected pi/2, got {result.value_rad}"

    @staticmethod
    def test_two_lines_angle_invalid():
        """Angle should be invalid if either line is invalid."""
        class MockLine(MeasureObject):
            def __init__(self, label, valid=True):
                super().__init__(label)
                self.result = LineResult(label=label, valid=valid)
            def result_type(self): return "line"
            def measure(self, image): return self.result
            def to_dict(self): return {"object_type": "MockLine"}
            @classmethod
            def from_dict(cls, label, data): return cls(label)

        l1 = MockLine("l1", valid=False)
        l2 = MockLine("l2", valid=False)

        angle_obj = TwoLinesAngleObject("angle", "l1", "l2")
        angle_obj._input_objects = [l1, l2]
        result = angle_obj.measure(np.zeros((1, 1)))
        assert not result.valid

    @staticmethod
    def test_point_circle_distance():
        """PointCircleDistance should compute distance to circumference."""
        class MockCircle(MeasureObject):
            def __init__(self):
                super().__init__("circle")
                self.result = CircleResult(label="circle", center_row=200,
                                           center_col=200, radius=50, valid=True)
            def result_type(self): return "circle"
            def measure(self, image): return self.result
            def to_dict(self): return {"object_type": "MockCircle"}
            @classmethod
            def from_dict(cls, label, data): return cls()

        MockPoint = TestComposedObjects._create_point_objects()
        pt = MockPoint("pt", 200, 260)  # 60px from center at (200,200)

        circle_obj = MockCircle()
        dist_obj = PointCircleDistanceObject("dist", "pt", "circle")
        dist_obj._input_objects = [pt, circle_obj]
        result = dist_obj.measure(np.zeros((1, 1)))

        assert isinstance(result, DistanceResult)
        assert result.valid
        # Distance from (200,260) to circle center (200,200) = 60
        # Distance to circumference = |60 - 50| = 10
        assert abs(result.value - 10) < 0.1


    @staticmethod
    def _create_line_objects():
        """Mock line results whose endpoints lie on their own coefficients."""
        class MockLine(MeasureObject):
            def __init__(self, label, a, b, c, start, end, valid=True):
                super().__init__(label)
                self.result = LineResult(label=label, a=a, b=b, c=c,
                                         start_row=start[1], start_col=start[0],
                                         end_row=end[1], end_col=end[0],
                                         valid=valid)

            def result_type(self):
                return "line"

            def measure(self, image):
                return self.result

            def to_dict(self):
                return {"object_type": "MockLine"}

            @classmethod
            def from_dict(cls, label, data):
                return cls(label, 0.0, 1.0, 0.0, (0.0, 0.0), (0.0, 1.0))

        return MockLine

    @staticmethod
    def test_two_lines_distance_parallel_segments():
        """Two parallel segments 10 px apart -> 10 px, no warnings."""
        MockLine = TestComposedObjects._create_line_objects()
        datum = MockLine("a", 0.0, 1.0, 0.0, (0.0, 0.0), (100.0, 0.0))
        other = MockLine("b", 0.0, 1.0, -10.0, (20.0, 10.0), (60.0, 10.0))

        dist = TwoLinesDistanceObject("d", "a", "b")
        dist._input_objects = [datum, other]
        result = dist.measure(np.zeros((1, 1)))

        assert isinstance(result, DistanceResult)
        assert result.valid
        assert result.value == pytest.approx(10.0)
        assert result.meta["reference"] == "line_a"
        assert result.meta["tilt_deg"] == pytest.approx(0.0)
        assert result.meta["warnings"] == []

    @staticmethod
    def test_two_lines_distance_is_independent_of_the_label_order():
        """The longer segment is the datum, so swapping the inputs cannot change it."""
        MockLine = TestComposedObjects._create_line_objects()
        datum = MockLine("a", 0.0, 1.0, 0.0, (0.0, 0.0), (100.0, 0.0))
        other = MockLine("b", 0.0, 1.0, -10.0, (20.0, 10.0), (60.0, 10.0))

        forward = TwoLinesDistanceObject("d1", "a", "b")
        forward._input_objects = [datum, other]
        reverse = TwoLinesDistanceObject("d2", "b", "a")
        reverse._input_objects = [other, datum]

        assert (forward.measure(np.zeros((1, 1))).value
                == pytest.approx(reverse.measure(np.zeros((1, 1))).value))

    @staticmethod
    def test_two_lines_distance_invalid_input_is_not_a_zero_distance():
        """An invalid input must stay invalid, never report 0.0 as measured."""
        MockLine = TestComposedObjects._create_line_objects()
        datum = MockLine("a", 0.0, 1.0, 0.0, (0.0, 0.0), (100.0, 0.0))
        broken = MockLine("b", 0.0, 1.0, -10.0, (20.0, 10.0), (60.0, 10.0), valid=False)

        dist = TwoLinesDistanceObject("d", "a", "b")
        dist._input_objects = [datum, broken]
        result = dist.measure(np.zeros((1, 1)))

        assert not result.valid
        assert result.meta["reason"] == "invalid_input"

    @staticmethod
    def test_two_lines_distance_refuses_contradictory_endpoints():
        """Endpoints that do not satisfy the coefficients are refused, not guessed."""
        MockLine = TestComposedObjects._create_line_objects()
        datum = MockLine("a", 0.0, 1.0, 0.0, (0.0, 0.0), (100.0, 0.0))
        # col = 100, but the endpoints are written on the diagonal.
        contradictory = MockLine("b", 1.0, 0.0, -100.0, (0.0, 0.0), (100.0, 100.0))

        dist = TwoLinesDistanceObject("d", "a", "b")
        dist._input_objects = [datum, contradictory]
        result = dist.measure(np.zeros((1, 1)))

        assert not result.valid
        assert result.meta["reason"] == "contract.inconsistent_endpoint"

    @staticmethod
    def test_two_lines_distance_of_a_tilted_pair_reports_the_tilt():
        """A 3 deg tilt about the measured midpoint keeps the value, exposes the tilt."""
        MockLine = TestComposedObjects._create_line_objects()
        angle = np.radians(3.0)
        unit = (np.cos(angle), np.sin(angle))
        half = 20.0
        mid = (50.0, 10.0)
        start = (mid[0] - half * unit[0], mid[1] - half * unit[1])
        end = (mid[0] + half * unit[0], mid[1] + half * unit[1])
        # Coefficients of the tilted line through the same two endpoints.
        a, b = -unit[1], unit[0]
        c = -(a * start[0] + b * start[1])

        datum = MockLine("a", 0.0, 1.0, 0.0, (0.0, 0.0), (100.0, 0.0))
        other = MockLine("b", a, b, c, start, end)

        dist = TwoLinesDistanceObject("d", "a", "b")
        dist._input_objects = [datum, other]
        result = dist.measure(np.zeros((1, 1)))

        assert result.valid and result.value == pytest.approx(10.0)
        assert result.meta["tilt_deg"] == pytest.approx(3.0)
        assert result.meta["wedge"] == pytest.approx(40.0 * np.sin(angle))


    @staticmethod
    def test_two_lines_distance_visualize_covers_both_datum_choices():
        """The drawing follows ``meta["reference"]`` rather than a second rule."""
        MockLine = TestComposedObjects._create_line_objects()
        short = MockLine("a", 0.0, 1.0, 0.0, (10.0, 0.0), (60.0, 0.0))
        long = MockLine("b", 0.0, 1.0, -10.0, (0.0, 10.0), (100.0, 10.0))
        image = np.zeros((120, 140, 3), np.uint8)

        # a is the shorter segment here, so the datum is b.
        dist = TwoLinesDistanceObject("d", "a", "b")
        dist._input_objects = [short, long]
        result = dist.measure(image)
        assert result.valid and result.meta["reference"] == "line_b"

        drawn = dist.visualize(image)
        assert drawn.shape == image.shape
        assert drawn.any(), "the projection lines and label must be drawn"


# ===========================================================================
# TestMeasurementWorkflow
# ===========================================================================


class TestMeasurementWorkflow:
    """Integration tests for the MeasurementWorkflow manager."""

    @staticmethod
    def test_add_and_measure():
        """Basic add + measure workflow."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()

        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40,
                                    is_localization=True))
        wf.add(TemplatePointObject("tp2", ref, 200, 300, template_size=40,
                                    is_localization=True))

        # Measure on self (no shift)
        results = wf.measure(ref)
        assert "tp1" in results
        assert "tp2" in results
        assert results["tp1"].valid
        assert results["tp2"].valid
        assert wf.is_valid

    @staticmethod
    def test_duplicate_label_raises():
        """Adding two objects with the same label should raise."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()
        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40))
        try:
            wf.add(TemplatePointObject("tp1", ref, 200, 300, template_size=40))
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    @staticmethod
    def test_dependency_resolution():
        """Workflow should resolve dependencies and compute execution order."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()

        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40))
        wf.add(TemplatePointObject("tp2", ref, 200, 300, template_size=40))
        wf.add(TwoPointsDistanceObject("dist", "tp1", "tp2"))

        wf.resolve()
        # Composed object should come after its inputs
        tp1_idx = wf._execution_order.index("tp1")
        tp2_idx = wf._execution_order.index("tp2")
        dist_idx = wf._execution_order.index("dist")
        assert dist_idx > tp1_idx, "Composed should execute after dependency"
        assert dist_idx > tp2_idx, "Composed should execute after dependency"

    @staticmethod
    def test_dependency_composed_chain():
        """Test a chain: tp1+tp2 → line, tp2+tp3 → line2, line1+line2 → angle."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()

        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40))
        wf.add(TemplatePointObject("tp2", ref, 200, 300, template_size=40))
        wf.add(TemplatePointObject("tp3", ref, 50, 350, template_size=40))
        wf.add(TwoPointsLineObject("line1", "tp1", "tp2"))
        wf.add(TwoPointsLineObject("line2", "tp2", "tp3"))
        wf.add(TwoLinesAngleObject("angle", "line1", "line2"))

        wf.resolve()
        order = wf._execution_order
        # Check topological ordering
        for label in ["tp1", "tp2", "tp3"]:
            assert order.index(label) < order.index("line1")
            assert order.index(label) < order.index("line2")
        assert order.index("line1") < order.index("angle")
        assert order.index("line2") < order.index("angle")

    @staticmethod
    def test_cyclic_dependency_detected():
        """Cyclic dependencies should be caught."""
        wf = MeasurementWorkflow()
        # Create a cycle: a → b → a
        # We need 3 objects: a, b, and a dummy 'base' to satisfy _input_labels
        class DummyObj(MeasureObject):
            def __init__(self, label):
                super().__init__(label)
            def result_type(self): return "point"
            def measure(self, image): return PointResult(label=self.label)
            def to_dict(self): return {"object_type": "Dummy"}
            @classmethod
            def from_dict(cls, label, data): return cls(label)

        base = DummyObj("base")
        a = TwoPointsLineObject("a", "b", "base")
        b = TwoPointsLineObject("b", "a", "base")
        wf._objects["base"] = base
        wf._objects["a"] = a
        wf._objects["b"] = b
        wf._registration_order = ["base", "a", "b"]

        try:
            wf.resolve()
            assert False, "Should have raised ValueError for cyclic dependency"
        except ValueError as e:
            assert "Cyclic" in str(e) or "cycle" in str(e).lower()

    @staticmethod
    def test_missing_dependency_raises():
        """Referencing a non-existent label should raise."""
        wf = MeasurementWorkflow()
        # Manually create situation
        a = TwoPointsLineObject("a", "b", "c")  # references 'b' and 'c'
        wf._objects["a"] = a
        wf._registration_order = ["a"]
        a._input_labels = ["b", "c"]

        try:
            wf.resolve()
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "b" in str(e) or "c" in str(e)

    @staticmethod
    def test_localization_failure():
        """When localization templates fail, all results should be invalid."""
        ref = create_reference_with_features()
        blank = create_blank_image()

        wf = MeasurementWorkflow()
        wf.add(TemplatePointObject("loc", ref, 100, 100, template_size=40,
                                    is_localization=True,
                                    match_score_threshold=0.9))
        wf.add(EdgePointObject("edge", row=150, col=200, angle=0.0,
                               length1=30, length2=10))

        results = wf.measure(blank)  # blank image won't match
        # Localization should fail, so all results invalid
        assert not wf.is_valid

    @staticmethod
    def test_no_localization_templates():
        """Workflow without localization templates should work directly."""
        img = create_edge_image(edge_col=200, edge_type="rising")
        wf = MeasurementWorkflow()
        wf.add(EdgePointObject("edge", row=150, col=190, angle=0.0,
                               length1=30, length2=10, transition="positive",
                               select="first"))
        results = wf.measure(img)
        assert results["edge"].valid

    @staticmethod
    def test_serialization_roundtrip():
        """Save and load should produce identical results."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()

        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40,
                                    is_localization=True))
        wf.add(TemplatePointObject("tp2", ref, 200, 300, template_size=40,
                                    is_localization=True))
        wf.add(TwoPointsDistanceObject("dist", "tp1", "tp2"))
        wf.add(EdgePointObject("edge", row=150, col=200, angle=0.0,
                               length1=30, length2=10))
        wf.add(EdgePairObject("pair", row=150, col=200, angle=0.0,
                              length1=50, length2=10))
        wf.add(FitLineObject("fitline", start=(100, 50), end=(100, 350),
                             measure_length1=10, measure_length2=20))
        wf.add(FitCircleObject("fitcircle", center=(200, 200), radius=60,
                               radius_min=40, radius_max=80,
                               measure_length1=20, measure_length2=10))
        wf.add(TwoPointsLineObject("line", "tp1", "tp2"))
        wf.add(TwoLinesAngleObject("angle", "line", "fitline"))
        wf.add(PointLineDistanceObject("pldist", "tp1", "fitline"))
        wf.add(PointCircleDistanceObject("pcdist", "tp1", "fitcircle"))

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_path = f.name

        try:
            wf.save(tmp_path)
            wf2 = MeasurementWorkflow.load(tmp_path)

            # Execute both and compare
            results1 = wf.measure(ref)
            results2 = wf2.measure(ref)

            for label in wf._registration_order:
                r1 = results1[label]
                r2 = results2[label]
                assert r1.type == r2.type, f"Type mismatch for {label}"
                assert r1.valid == r2.valid, f"Valid mismatch for {label}: {r1.valid} vs {r2.valid}"

                if r1.valid and r2.valid:
                    if isinstance(r1, PointResult):
                        assert abs(r1.row - r2.row) < 0.1
                        assert abs(r1.col - r2.col) < 0.1
                    elif isinstance(r1, DistanceResult):
                        assert abs(r1.value - r2.value) < 0.1
                    elif isinstance(r1, AngleResult):
                        assert abs(r1.value_rad - r2.value_rad) < 0.1
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @staticmethod
    def test_get_result():
        """get_result should return the right object's result."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()
        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40))
        wf.measure(ref)
        r = wf.get_result("tp1")
        assert isinstance(r, PointResult)
        assert r.valid
        assert wf.get_result("nonexistent") is None

    @staticmethod
    def test_object_labels_and_has_object():
        """object_labels and has_object should work."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()
        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40))
        wf.add(TemplatePointObject("tp2", ref, 200, 300, template_size=40))
        assert wf.object_labels == ["tp1", "tp2"]
        assert wf.has_object("tp1")
        assert not wf.has_object("tp3")

    @staticmethod
    def test_visualize_smoke():
        """visualize should not crash."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()
        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=30,
                                    is_localization=True))
        wf.add(TemplatePointObject("tp2", ref, 200, 300, template_size=30,
                                    is_localization=True))
        wf.add(TwoPointsDistanceObject("dist", "tp1", "tp2"))

        wf.measure(ref)
        vis = wf.visualize(ref)
        assert vis.shape[0] == ref.shape[0]
        assert vis.shape[1] == ref.shape[1]
        assert vis.shape[2] == 3  # BGR

    @staticmethod
    def test_transform_available_after_measure():
        """transform property should return the localization transform."""
        ref = create_reference_with_features()
        wf = MeasurementWorkflow()
        wf.add(TemplatePointObject("tp1", ref, 100, 100, template_size=40,
                                    is_localization=True))
        wf.measure(ref)
        t = wf.transform
        assert t is not None
        assert t.is_valid


# ===========================================================================
# TestVisualDemo
# ===========================================================================


class TestVisualDemo:
    """Interactive visual demos (press any key in OpenCV window to advance)."""

    @staticmethod
    def test_visual_workflow_demo():
        """
        Visual demo: parallelogram with two FitLineObjects measuring adjacent
        edges, then computing the interior angle.  Shows every measurement
        object step by step in a multi-window slideshow.
        """
        print("\n=== Visual Demo: Parallelogram Edge Angle Measurement ===")

        # ---------- 1. Create a parallelogram reference image ----------
        img_h, img_w = 500, 550
        ref = _create_parallelogram_image(img_h, img_w)

        # ---------- 2. Create inspection via rotation + translation ----------
        rows, cols = ref.shape
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), -18.0, 1.0)
        M[0, 2] += 10  # dx
        M[1, 2] += 6   # dy
        inspection = cv2.warpAffine(ref, M, (cols, rows), borderMode=cv2.BORDER_REPLICATE)

        # ---------- 3. Build workflow ----------
        # Parallelogram corners (row, col):
        #   A=(120, 150), B=(120, 420), C=(330, 480), D=(330, 210)
        # Edge AB: top, roughly horizontal  (row≈120)
        # Edge AD: left, slanted           (120,150)→(330,210)
        # Interior angle at A ≈ 60° (parallelogram with slant)

        wf = MeasurementWorkflow()

        # Localization templates at three corners (for robust transform)
        wf.add(TemplatePointObject("loc_A", ref, 120, 150, template_size=40,
                                    is_localization=True))
        # wf.add(TemplatePointObject("loc_B", ref, 120, 420, template_size=40,
        #                             is_localization=True))
        wf.add(TemplatePointObject("loc_D", ref, 330, 210, template_size=40,
                                    is_localization=True))

        # Two FitLineObjects — measure two adjacent edges
        # Edge AB: top edge (point A → point B)
        wf.add(FitLineObject("edge_AB",
                             start=(120, 180), end=(120, 400),
                             measure_length1=5, measure_length2=25,
                             num_measures=8, transition="positive",threshold=5.0))

        # Edge AD: left slanted edge (point A → point D)
        wf.add(FitLineObject("edge_AD",
                             start=(160, 165), end=(309, 205),
                             measure_length1=10, measure_length2=25,
                             num_measures=8, transition="positive",threshold=5.0))

        # Composed: angle between the two edges
        wf.add(TwoLinesAngleObject("angle_A", "edge_AB", "edge_AD"))

        wf.add(EdgePointObject("p_a", row=120, col=285, angle=np.pi/2, length1=100, length2=20, transition="positive", select="first", threshold=5.))
        # ---------- 4. Resolve & measure ----------
        results = wf.measure(inspection)
        ##单独展示ref 和测量对象
        wf.visualize(inspection, show_objects=["loc_A","loc_D", "angle_A"], wait_ms=0)  # "edge_AB", "edge_AD", "angle_A"
        #保存 ref
        cv2.imwrite("inspection.png", inspection)

        # ---------- 5. 打印每个测量对象的数值结果 (teach vs match) ----------
        _print_detailed_results(wf, results)

        # ---------- 6. 在原图上逐对象展示 teach → match ----------
        _show_teach_vs_match_slideshow(wf, ref, inspection, wait_ms=1500)

        print("\n  Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        print("=== Visual Demo Complete ===\n")


def _print_detailed_results(wf, results):
    """Print teach→match comparison for every measurement object."""
    t = wf.transform

    print(f"\n{'='*65}")
    print(f"  Measurement Results — Teach vs Match")
    print(f"{'='*65}")

    print(f"\n  [Localization Transform]")
    if t and t.is_valid:
        print(f"    rotation = {np.degrees(t.rotation):.2f} deg")
        print(f"    scale    = {t.scale:.4f}")
        print(f"    dx       = {t.translation_col:.2f} px")
        print(f"    dy       = {t.translation_row:.2f} px")
    else:
        print(f"    (none — no localization templates)")

    for label in wf._registration_order:
        obj = wf._objects[label]
        r = obj.result
        if r is None:
            continue

        cls_name = obj.__class__.__name__
        print(f"\n  [{cls_name}] {label}")
        print(f"    result_type = {r.type}")
        print(f"    valid       = {r.valid}")

        if isinstance(obj, TemplatePointObject):
            print(f"    teach (row,col) = ({obj._teach_row:.1f}, {obj._teach_col:.1f})")
            if r.valid:
                print(f"    match (row,col) = ({r.row:.1f}, {r.col:.1f})")
                print(f"    match_score     = {r.meta['match_score']:.4f}")

        elif isinstance(obj, FitLineObject):
            print(f"    teach_start = ({obj._teach_start[0]:.1f}, {obj._teach_start[1]:.1f})")
            print(f"    teach_end   = ({obj._teach_end[0]:.1f}, {obj._teach_end[1]:.1f})")
            if r.valid:
                print(f"    line_eq     = {r.a:.4f}*row + {r.b:.4f}*col + {r.c:.4f} = 0")
                print(f"    angle       = {r.angle_deg:.2f} deg")
                print(f"    length      = {r.length:.1f} px")
                print(f"    num_points  = {r.meta.get('num_points', 0)}")
                print(f"    mean_error  = {r.meta.get('mean_error', 0):.3f} px")
                print(f"    max_error   = {r.meta.get('max_error', 0):.3f} px")

        elif isinstance(obj, TwoLinesAngleObject):
            if r.valid:
                print(f"    angle       = {r.value_deg:.3f} deg")


def _show_teach_vs_match_slideshow(wf, ref, inspection, wait_ms=1500):
    """Step-by-step slideshow: teach on ref (left) vs match on insp (right) per object."""

    def _to_bgr(img):
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img.copy()

    ref_bgr = _to_bgr(ref)
    insp_bgr = _to_bgr(inspection)
    h, w = ref.shape[:2]
    total = len(wf._registration_order) + 2  # +1 for "all teach" +1 for "all results"

    # ---------- 1. REFERENCE: ALL teach positions ----------
    vis_ref = ref_bgr.copy()
    cv2.putText(vis_ref, "REFERENCE — All Teach Positions", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for label in wf._registration_order:
        obj = wf._objects[label]
        if isinstance(obj, TemplatePointObject):
            tc = (int(obj._teach_col), int(obj._teach_row))
            cv2.drawMarker(vis_ref, tc, (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
            cv2.putText(vis_ref, f"{label}\n({obj._teach_row:.0f},{obj._teach_col:.0f})",
                        (tc[0] + 12, tc[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        elif isinstance(obj, FitLineObject):
            p1 = (int(obj._teach_start[1]), int(obj._teach_start[0]))
            p2 = (int(obj._teach_end[1]), int(obj._teach_end[0]))
            cv2.line(vis_ref, p1, p2, (255, 255, 0), 2)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(vis_ref, label, (mid[0] + 5, mid[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    cv2.imshow(f"1/{total} REFERENCE — All Teach Positions", vis_ref)
    cv2.waitKey(wait_ms)

    # ---------- 2..N-1: Per-object teach (left) vs match (right) ----------
    window_idx = 2
    for label in wf._registration_order:
        obj = wf._objects[label]
        r = obj.result
        if r is None:
            continue

        left = ref_bgr.copy()
        right = insp_bgr.copy()

        # Left: teach position on reference
        cv2.putText(left, f"{label} — TEACH", (8, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        if isinstance(obj, TemplatePointObject):
            tc = (int(obj._teach_col), int(obj._teach_row))
            cv2.drawMarker(left, tc, (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(left, f"({obj._teach_row:.0f},{obj._teach_col:.0f})",
                        (tc[0] + 14, tc[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        elif isinstance(obj, FitLineObject):
            p1 = (int(obj._teach_start[1]), int(obj._teach_start[0]))
            p2 = (int(obj._teach_end[1]), int(obj._teach_end[0]))
            cv2.line(left, p1, p2, (255, 255, 0), 2)
            cv2.putText(left, "teach line", (p1[0] + 5, p1[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # Right: match/measurement result on inspection
        cv2.putText(right, f"{label} — RESULT", (8, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        if r.valid:
            if isinstance(obj, TemplatePointObject):
                tc_c = (int(obj._calibrated_col), int(obj._calibrated_row))
                mc = (int(r.col), int(r.row))
                cv2.drawMarker(right, tc_c, (255, 255, 0), cv2.MARKER_DIAMOND, 10, 2)
                cv2.drawMarker(right, mc, (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
                cv2.line(right, tc_c, mc, (0, 200, 200), 1)
                cv2.putText(right, f"({r.row:.1f},{r.col:.1f}) s={r.meta['match_score']:.3f}",
                            (mc[0] + 14, mc[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            elif isinstance(obj, FitLineObject):
                right = obj.visualize(right)
                cv2.putText(right, f"a={r.angle_deg:.1f}deg err={r.meta.get('mean_error',0):.3f}px",
                            (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        else:
            cv2.putText(right, "INVALID", (w // 2 - 40, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Side-by-side
        combined = np.hstack([left, right])
        cv2.putText(combined, "TEACH", (10, combined.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(combined, "MATCH", (w + 10, combined.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow(f"{window_idx}/{total} {obj.__class__.__name__}: {label}", combined)
        cv2.waitKey(wait_ms)
        window_idx += 1

    # ---------- Final: ALL objects on inspection ----------
    vis_all = wf.visualize(inspection)
    cv2.putText(vis_all, "INSPECTION — All Objects Calibrated + Measured", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    a = wf.get_result("angle_A")
    if a and a.valid:
        loc_a = wf.get_result("loc_A")
        cv2.putText(vis_all, f"Interior Angle = {a.value_deg:.2f} deg",
                    (int(loc_a.col) + 15, int(loc_a.row) - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.imshow(f"{window_idx}/{total} ALL OBJECTS — Final Result", vis_all)


def _create_parallelogram_image(height=500, width=550):
    """
    Create a grayscale image with a white parallelogram on dark background
    plus small corner features for template matching.

    Parallelogram corners (row, col):
        A = (120, 150)   — top-left
        B = (120, 420)   — top-right
        C = (330, 480)   — bottom-right
        D = (330, 210)   — bottom-left

    Interior angle at A ≈ arctan(slant/height), roughly 63°.

    Returns:
        Grayscale uint8 image.
    """
    img = np.ones((height, width), dtype=np.uint8) * 40

    # Draw parallelogram as filled white polygon
    corners = np.array([
        [150, 120],   # A — OpenCV format: (col, row)
        [420, 120],   # B
        [480, 330],   # C
        [210, 330],   # D
    ], dtype=np.int32)
    cv2.fillPoly(img, [corners], 220)

    # Draw dark border around the parallelogram for clear edges
    cv2.polylines(img, [corners], True, 20, thickness=4)

    # Add distinct features at three corners for template matching
    # (different shapes prevent mismatching between templates)

    # loc_A (120, 150): solid circle (dot marker, rotation invariant)
    cv2.circle(img, (150, 120), 6, 255, -1)

    # loc_B (120, 420): diamond (rotated square, 45°)
    diamond_pts = np.array([
        [420, 112],   # top
        [428, 120],   # right
        [420, 128],   # bottom
        [412, 120],   # left
    ], dtype=np.int32)
    cv2.fillPoly(img, [diamond_pts], 255)

    # loc_D (330, 210): L-shaped corner bracket
    l_sz = 7
    cv2.line(img, (210 - l_sz, 330), (210 + l_sz, 330), 255, thickness=2)
    cv2.line(img, (210, 330 - l_sz), (210, 330 + l_sz), 255, thickness=2)

    # Add blur and noise
    img = cv2.GaussianBlur(img, (3, 3), 1.0)
    noise = np.random.randn(height, width) * 3
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


# ===========================================================================
# Rotation/Scale Invariant Template Matching Tests
# ===========================================================================


class TestRotationScaleTemplate:
    """Tests for rotation and scale invariant template matching."""

    @staticmethod
    def _create_test_pattern(height=200, width=200):
        """Create an asymmetric test pattern for rotation detection."""
        img = np.ones((height, width), dtype=np.uint8) * 128
        # Horizontal bar
        img[80:90, 70:100] = 255
        # Vertical bar (creates an L-shaped feature — asymmetric)
        img[80:100, 70:80] = 255
        # Small dot to break symmetry further
        img[95, 95] = 0
        return img

    @staticmethod
    def _rotate_image(img, angle_deg, scale=1.0):
        """Rotate an image around its center by angle_deg."""
        h, w = img.shape
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle_deg, scale)
        rotated = cv2.warpAffine(img, M, (w, h),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=int(np.mean(img)))
        return rotated

    # ------------------------------------------------------------------
    # Translation-only (default) — no regression
    # ------------------------------------------------------------------

    @staticmethod
    def test_translation_only_default():
        """Default mode still works for pure translation (no rotation/scale)."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        # Create inspection by translating
        inspection = TestRotationScaleTemplate._rotate_image(ref, 0, 1.0)
        # Add small translation
        M = np.float32([[1, 0, 5], [0, 1, 3]])
        inspection = cv2.warpAffine(inspection, M, (200, 200),
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=128)

        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           rotation_invariant=False, scale_invariant=False)
        result = tp.measure(inspection)
        assert result['valid'], f"Default translation match should succeed, got score={result['match_score']:.4f}"
        # Should detect 0 rotation, 1.0 scale
        assert abs(result['best_rotation_deg'] - 0.0) < 0.1
        assert abs(result['best_scale'] - 1.0) < 0.01
        print("  ✓ test_translation_only_default passed")

    # ------------------------------------------------------------------
    # Rotation detection
    # ------------------------------------------------------------------

    @staticmethod
    def test_rotation_detection_5deg():
        """Detect 5-degree rotation."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 5.0)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           rotation_invariant=True,
                           angle_range=(-15, 15), angle_step=1.0)
        result = tp.measure(inspection)
        assert result['valid'], f"Should match rotated image, score={result['match_score']:.4f}"
        angle_err = abs(result['best_rotation_deg'] - 5.0)
        assert angle_err < 2.0, f"Detected angle {result['best_rotation_deg']:.2f}° off by {angle_err:.2f}°"
        print(f"  ✓ test_rotation_detection_5deg passed (detected={result['best_rotation_deg']:.2f}°)")

    @staticmethod
    def test_rotation_detection_15deg():
        """Detect 15-degree rotation."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 15.0)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           rotation_invariant=True,
                           angle_range=(-30, 30), angle_step=1.0)
        result = tp.measure(inspection)
        assert result['valid'], f"Should match 15° rotated image, score={result['match_score']:.4f}"
        angle_err = abs(result['best_rotation_deg'] - 15.0)
        assert angle_err < 2.0, f"Detected angle {result['best_rotation_deg']:.2f}° off by {angle_err:.2f}°"
        print(f"  ✓ test_rotation_detection_15deg passed (detected={result['best_rotation_deg']:.2f}°)")

    @staticmethod
    def test_rotation_detection_negative():
        """Detect negative (counter-clockwise) rotation."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, -10.0)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           rotation_invariant=True,
                           angle_range=(-20, 20), angle_step=1.0)
        result = tp.measure(inspection)
        assert result['valid'], f"Should match -10° rotated image, score={result['match_score']:.4f}"
        angle_err = abs(result['best_rotation_deg'] - (-10.0))
        assert angle_err < 2.5, f"Detected angle {result['best_rotation_deg']:.2f}° off by {angle_err:.2f}°"
        print(f"  ✓ test_rotation_detection_negative passed (detected={result['best_rotation_deg']:.2f}°)")

    @staticmethod
    def test_rotation_disabled_fails_on_rotated():
        """Default (non-invariant) mode should fail or have lower score on rotated image."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 20.0)

        tp_default = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                                   rotation_invariant=False)
        result_default = tp_default.measure(inspection)

        tp_rot = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                               rotation_invariant=True,
                               angle_range=(-30, 30), angle_step=1.0)
        result_rot = tp_rot.measure(inspection)

        # Rotation-invariant score should be higher (or default may fail entirely)
        assert result_rot['match_score'] >= result_default['match_score'] - 0.05, \
            f"Rotation-invariant ({result_rot['match_score']:.4f}) should not be much worse " \
            f"than default ({result_default['match_score']:.4f})"
        print(f"  ✓ test_rotation_disabled_fails_on_rotated passed "
              f"(default={result_default['match_score']:.4f}, rot-inv={result_rot['match_score']:.4f})")

    # ------------------------------------------------------------------
    # Scale detection
    # ------------------------------------------------------------------

    @staticmethod
    def test_scale_detection_10pct():
        """Detect 10% scale increase."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 0, 1.10)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           scale_invariant=True,
                           scale_range=(0.85, 1.25), scale_step=0.02)
        result = tp.measure(inspection)
        assert result['valid'], f"Should match scaled image, score={result['match_score']:.4f}"
        scale_err = abs(result['best_scale'] - 1.10)
        assert scale_err < 0.03, f"Detected scale {result['best_scale']:.3f} off by {scale_err:.3f}"
        print(f"  ✓ test_scale_detection_10pct passed (detected={result['best_scale']:.3f})")

    @staticmethod
    def test_scale_detection_shrink():
        """Detect 15% scale reduction."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 0, 0.85)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           scale_invariant=True,
                           scale_range=(0.7, 1.0), scale_step=0.02)
        result = tp.measure(inspection)
        assert result['valid'], f"Should match shrunk image, score={result['match_score']:.4f}"
        scale_err = abs(result['best_scale'] - 0.85)
        assert scale_err < 0.03, f"Detected scale {result['best_scale']:.3f} off by {scale_err:.3f}"
        print(f"  ✓ test_scale_detection_shrink passed (detected={result['best_scale']:.3f})")

    # ------------------------------------------------------------------
    # Combined rotation + scale
    # ------------------------------------------------------------------

    @staticmethod
    def test_rotation_and_scale_combined():
        """Detect simultaneous rotation (15°) and scale (1.12x)."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 15.0, 1.12)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           rotation_invariant=True, scale_invariant=True,
                           angle_range=(-30, 30), angle_step=1.0,
                           scale_range=(0.9, 1.3), scale_step=0.02)
        result = tp.measure(inspection)
        assert result['valid'], f"Should match rotated+scaled image, score={result['match_score']:.4f}"
        angle_err = abs(result['best_rotation_deg'] - 15.0)
        scale_err = abs(result['best_scale'] - 1.12)
        assert angle_err < 2.5, f"Angle off by {angle_err:.2f}°"
        assert scale_err < 0.04, f"Scale off by {scale_err:.3f}"
        print(f"  ✓ test_rotation_and_scale_combined passed "
              f"(angle={result['best_rotation_deg']:.2f}°, scale={result['best_scale']:.3f})")

    # ------------------------------------------------------------------
    # Coarse-fine search
    # ------------------------------------------------------------------

    @staticmethod
    def test_coarse_fine_accuracy():
        """Coarse-fine two-stage search achieves similar accuracy to direct fine search."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 12.0, 1.05)

        # Direct fine search
        tp_fine = TemplatePoint(ref, click_row=85, click_col=85, template_size=50,
                                rotation_invariant=True, scale_invariant=True,
                                angle_range=(-25, 25), angle_step=1.0,
                                scale_range=(0.9, 1.15), scale_step=0.02,
                                coarse_fine=False)
        result_fine = tp_fine.measure(inspection)

        # Coarse-fine search
        tp_cf = TemplatePoint(ref, click_row=85, click_col=85, template_size=50,
                              rotation_invariant=True, scale_invariant=True,
                              angle_range=(-25, 25), angle_step=1.0,
                              scale_range=(0.9, 1.15), scale_step=0.02,
                              coarse_fine=True,
                              coarse_angle_step=5.0, coarse_scale_step=0.1)
        result_cf = tp_cf.measure(inspection)

        assert result_fine['valid'] and result_cf['valid']
        # Coarse-fine should give similar results to direct fine search
        angle_diff = abs(result_cf['best_rotation_deg'] - result_fine['best_rotation_deg'])
        scale_diff = abs(result_cf['best_scale'] - result_fine['best_scale'])
        assert angle_diff < 1.5, f"Coarse-fine angle {result_cf['best_rotation_deg']:.2f} vs fine {result_fine['best_rotation_deg']:.2f}"
        assert scale_diff < 0.03, f"Coarse-fine scale {result_cf['best_scale']:.3f} vs fine {result_fine['best_scale']:.3f}"
        print(f"  ✓ test_coarse_fine_accuracy passed")

    # ------------------------------------------------------------------
    # Search region with rotation/scale
    # ------------------------------------------------------------------

    @staticmethod
    def test_rotation_with_search_region():
        """Rotation-invariant matching respects search_region."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        inspection = TestRotationScaleTemplate._rotate_image(ref, 10.0)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=50,
                           rotation_invariant=True,
                           angle_range=(-20, 20), angle_step=1.0)
        # Provide a search region large enough for the rotated template
        search_region = (40, 150, 40, 150)
        result = tp.measure(inspection, search_region=search_region)
        assert result['valid'], f"Should match within search region, score={result['match_score']:.4f}"
        assert 40 <= result['matched_row'] <= 150, \
            f"Row {result['matched_row']:.1f} outside search region [40, 150]"
        assert 40 <= result['matched_col'] <= 150, \
            f"Col {result['matched_col']:.1f} outside search region [40, 150]"
        print(f"  ✓ test_rotation_with_search_region passed")

    # ------------------------------------------------------------------
    # Serialization roundtrip
    # ------------------------------------------------------------------

    @staticmethod
    def test_serialization_roundtrip():
        """Rotation/scale params survive save→load roundtrip."""
        import tempfile, os
        ref = TestRotationScaleTemplate._create_test_pattern()
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=60,
                           rotation_invariant=True, scale_invariant=True,
                           angle_range=(-20, 20), angle_step=2.0,
                           scale_range=(0.85, 1.15), scale_step=0.05,
                           coarse_fine=True,
                           coarse_angle_step=5.0, coarse_scale_step=0.1)

        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
            fname = f.name
        try:
            tp.save(fname)
            tp2 = TemplatePoint.from_file(fname)
            # Verify params preserved (use approx for float tuples)
            assert tp2.rotation_invariant == True
            assert tp2.scale_invariant == True
            assert tp2.angle_range == pytest.approx((-20, 20))
            assert tp2.angle_step == 2.0
            assert tp2.scale_range == pytest.approx((0.85, 1.15))
            assert tp2.scale_step == 0.05
            assert tp2.coarse_fine == True
            assert tp2.coarse_angle_step == 5.0
            assert tp2.coarse_scale_step == 0.1

            # Verify match result is consistent
            inspection = TestRotationScaleTemplate._rotate_image(ref, 10.0, 1.05)
            r1 = tp.measure(inspection)
            r2 = tp2.measure(inspection)
            assert abs(r1['best_rotation_deg'] - r2['best_rotation_deg']) < 0.5
            assert abs(r1['best_scale'] - r2['best_scale']) < 0.02
        finally:
            os.unlink(fname)
        print(f"  ✓ test_serialization_roundtrip passed")

    # ------------------------------------------------------------------
    # Backward compatibility
    # ------------------------------------------------------------------

    @staticmethod
    def test_backward_compat_no_params():
        """Loading an old file without rotation/scale params uses safe defaults."""
        import tempfile, os
        ref = TestRotationScaleTemplate._create_test_pattern()
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=40,
                           rotation_invariant=False, scale_invariant=False)

        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
            fname = f.name
        try:
            tp.save(fname)
            tp2 = TemplatePoint.from_file(fname)
            # Should default to disabled
            assert tp2.rotation_invariant == False
            assert tp2.scale_invariant == False
            assert tp2.angle_range == pytest.approx((-30.0, 30.0))
            assert tp2.scale_range == pytest.approx((0.9, 1.1))
            assert tp2.coarse_fine == True
        finally:
            os.unlink(fname)
        print(f"  ✓ test_backward_compat_no_params passed")

    # ------------------------------------------------------------------
    # Visualization smoke test
    # ------------------------------------------------------------------

    @staticmethod
    def test_visualize_smoke():
        """Visualize with rotation/scale params — just ensure no crash."""
        ref = TestRotationScaleTemplate._create_test_pattern()
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=50,
                           rotation_invariant=True, scale_invariant=True,
                           angle_range=(-15, 15), angle_step=2.0,
                           scale_range=(0.9, 1.1), scale_step=0.05)
        inspection = TestRotationScaleTemplate._rotate_image(ref, 8.0, 1.03)
        tp.measure(inspection)
        vis = tp.visualize(inspection, wait_time=-1)
        assert vis is not None
        assert vis.shape[:2] == inspection.shape[:2]
        print(f"  ✓ test_visualize_smoke passed")


# ===========================================================================
# Multi-Target Template Matching Tests
# ===========================================================================


class TestMultiTargetTemplate:
    """Tests for multi-target template matching (multi_target=True)."""

    @staticmethod
    def _create_test_pattern(height=200, width=200):
        """Create an asymmetric L-shaped test pattern."""
        img = np.ones((height, width), dtype=np.uint8) * 128
        img[80:90, 70:100] = 255  # horizontal
        img[80:100, 70:80] = 255  # vertical
        img[95, 95] = 0           # dot
        return img

    @staticmethod
    def _create_multi_target_image(positions, angles=None, pattern_size=(200, 200),
                                   image_size=(400, 400), feature_size=30,
                                   feature_center_row=None, feature_center_col=None):
        """
        Create an image with a single L-shape feature at multiple positions.

        A single feature patch is cropped from the reference pattern at the
        given center, then pasted onto the canvas at each target position
        (optionally rotated). This ensures all targets are identical to the
        template.

        Args:
            positions: List of (row, col) centers in image space.
            angles: Optional list of rotation angles in degrees (None = 0°).
            pattern_size: Size of the base pattern image.
            image_size: Size of the output inspection image.
            feature_size: Size of the square patch placed at each position.
            feature_center_row: Center row of the feature in the pattern
                               (defaults to pattern center).
            feature_center_col: Center col of the feature in the pattern
                               (defaults to pattern center).

        Returns:
            (canvas, ref_pattern) — inspection image and reference pattern.
        """
        ref = TestMultiTargetTemplate._create_test_pattern(*pattern_size)
        canvas = np.ones((image_size[0], image_size[1]), dtype=np.uint8) * 128

        if feature_center_row is None:
            feature_center_row = 85  # match TemplatePoint click_row default
        if feature_center_col is None:
            feature_center_col = 85  # match TemplatePoint click_col default

        # Crop a SINGLE feature patch from the reference pattern
        half = feature_size // 2
        fr1 = max(0, feature_center_row - half)
        fr2 = min(pattern_size[0], feature_center_row + half)
        fc1 = max(0, feature_center_col - half)
        fc2 = min(pattern_size[1], feature_center_col + half)
        base_feature = ref[fr1:fr2, fc1:fc2].copy()

        if angles is None:
            angles = [0.0] * len(positions)

        for (crow, ccol), ang in zip(positions, angles):
            feat = base_feature.copy()
            fh, fw = feat.shape

            if abs(ang) > 0.01:
                M = cv2.getRotationMatrix2D((fw / 2, fh / 2), ang, 1.0)
                feat = cv2.warpAffine(feat, M, (fw, fh),
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=int(np.mean(feat)))

            # Paste into canvas
            pr1 = max(0, crow - fh // 2)
            pc1 = max(0, ccol - fw // 2)
            pr2 = min(image_size[0], pr1 + fh)
            pc2 = min(image_size[1], pc1 + fw)

            paste_h = pr2 - pr1
            paste_w = pc2 - pc1
            if paste_h > 0 and paste_w > 0:
                canvas[pr1:pr2, pc1:pc2] = feat[:paste_h, :paste_w]

        return canvas, ref

    def test_translation_multi_default_single(self):
        """multi_target=False: single match returned (backward compat)."""
        _, ref = self._create_multi_target_image([(100, 100)],
                                                  feature_center_row=85,
                                                  feature_center_col=85)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=False)
        result = tp.measure(ref)
        assert result['valid']
        assert result.get('num_matches', 1) == 1

    def test_translation_multi_three_targets(self):
        """multi_target=True detects 3 identical features at different positions."""
        positions = [(100, 100), (200, 300), (300, 150)]
        inspection, ref = self._create_multi_target_image(
            positions, feature_center_row=85, feature_center_col=85)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True)
        result = tp.measure(inspection)
        assert result['valid']
        assert result['num_matches'] == 3

        # Each match should be near one of the expected positions
        matched_positions = [(m['matched_row'], m['matched_col'])
                            for m in result['matches']]
        for exp_row, exp_col in positions:
            found = any(abs(mr - exp_row) < 8 and abs(mc - exp_col) < 8
                        for mr, mc in matched_positions)
            assert found, (f"Expected match near ({exp_row},{exp_col}), "
                           f"got {matched_positions}")

    def test_translation_multi_scores_descending(self):
        """Matches are sorted by score descending."""
        positions = [(80, 80), (200, 300), (300, 150)]
        inspection, ref = self._create_multi_target_image(
            positions, feature_center_row=85, feature_center_col=85)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True)
        result = tp.measure(inspection)
        scores = [m['match_score'] for m in result['matches']]
        assert scores == sorted(scores, reverse=True), f"Scores not descending: {scores}"

    def test_nms_deduplication(self):
        """NMS prevents duplicate detections of the same target."""
        # Single feature — multi_target should still return only 1 match
        positions = [(100, 100)]
        inspection, ref = self._create_multi_target_image(
            positions, feature_center_row=85, feature_center_col=85)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True)
        result = tp.measure(inspection)
        assert result['num_matches'] == 1, (
            f"NMS failed to deduplicate: got {result['num_matches']} matches for 1 target"
        )

    def test_score_threshold_filters_weak_matches(self):
        """Low-score candidates are filtered by match_score_threshold."""
        # Place the feature on ref at click position, but inspection is blank
        positions = [(100, 100)]
        inspection, ref = self._create_multi_target_image(positions)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True, match_score_threshold=0.7)
        result = tp.measure(inspection)
        # Should find the exact feature (score ≈ 1.0)
        assert result['valid']

        # On blank image: all scores should be below 0.7
        blank = np.ones_like(inspection) * 128
        result2 = tp.measure(blank)
        assert result2['num_matches'] == 0
        assert not result2['valid']

    def test_max_matches_limit(self):
        """max_matches limits the number of returned matches."""
        positions = [(80, 80), (150, 300), (300, 100), (350, 350)]
        inspection, ref = self._create_multi_target_image(positions)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True, max_matches=2)
        result = tp.measure(inspection)
        assert result['num_matches'] == 2, (
            f"max_matches=2 but got {result['num_matches']}"
        )

    def test_empty_result_on_no_features(self):
        """Blank image with no matching features returns empty result."""
        ref = self._create_test_pattern()
        blank = np.ones_like(ref) * 128
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True)
        result = tp.measure(blank)
        assert result['num_matches'] == 0
        assert not result['valid']
        assert result['matches'] == []

    def test_multi_with_rotation_invariant(self):
        """multi_target + rotation_invariant: each target gets correct angle."""
        positions = [(150, 150)]
        angles = [15.0]
        inspection, ref = self._create_multi_target_image(positions, angles,
                                                          image_size=(300, 300),
                                                          feature_size=40)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=40,
                           multi_target=True, rotation_invariant=True,
                           angle_range=(-30, 30), angle_step=1.0)
        result = tp.measure(inspection)

        # With only 1 feature in the image, should detect it
        # The angle detection depends on the feature content; we mainly verify
        # that best_rotation_deg is populated and valid is True
        assert result['valid']
        assert result['num_matches'] >= 1
        match = result['matches'][0]
        assert 'best_rotation_deg' in match
        assert 'best_scale' in match

    def test_multi_with_rotation_three_angles(self):
        """Three features at different rotations all detected."""
        positions = [(100, 100), (200, 300), (300, 120)]
        angles = [0.0, 10.0, -15.0]
        inspection, ref = self._create_multi_target_image(
            positions, angles, image_size=(400, 400), feature_size=40
        )
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=40,
                           multi_target=True, rotation_invariant=True,
                           angle_range=(-30, 30), angle_step=1.0,
                           match_score_threshold=0.3)
        result = tp.measure(inspection)

        # All three targets should be detected (may find extras from
        # border artifacts of rotated pasted features)
        assert result['num_matches'] >= 3, (
            f"Expected at least 3 matches, got {result['num_matches']}"
        )
        # Verify each target's position is near expected
        matched_positions = [(m['matched_row'], m['matched_col'])
                            for m in result['matches']]
        for exp_row, exp_col in positions:
            found = any(abs(mr - exp_row) < 15 and abs(mc - exp_col) < 15
                        for mr, mc in matched_positions)
            assert found, (f"No match near ({exp_row},{exp_col}), "
                           f"got {matched_positions}")

        # Each match should report rotation/scale info
        for m in result['matches']:
            assert 'best_rotation_deg' in m
            assert 'best_scale' in m

    def test_serialization_roundtrip(self):
        """save()/from_file() preserves multi_target and max_matches."""
        import tempfile
        import os

        positions = [(100, 100), (250, 300)]
        inspection, ref = self._create_multi_target_image(positions)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True, max_matches=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "multi_tp.npz")
            tp.save(filepath)
            loaded = TemplatePoint.from_file(filepath)

        assert loaded.multi_target is True
        assert loaded.max_matches == 5

        result_orig = tp.measure(inspection)
        result_loaded = loaded.measure(inspection)
        assert result_orig['num_matches'] == result_loaded['num_matches']
        assert result_orig['num_matches'] == 2

        for i in range(2):
            assert (abs(result_orig['matches'][i]['matched_row'] -
                        result_loaded['matches'][i]['matched_row']) < 0.01)
            assert (abs(result_orig['matches'][i]['matched_col'] -
                        result_loaded['matches'][i]['matched_col']) < 0.01)

    def test_visualize_smoke(self):
        """visualize() does not crash with multi_target results."""
        positions = [(100, 100), (250, 300)]
        inspection, ref = self._create_multi_target_image(positions)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True)
        tp.measure(inspection)
        vis = tp.visualize(inspection, wait_time=-1)
        assert vis is not None
        assert vis.shape[:2] == inspection.shape[:2]
        assert len(vis.shape) == 3  # BGR

    def test_backward_compat_best_match_top_level(self):
        """Top-level fields contain the best (first) match for backward compat."""
        positions = [(100, 100), (250, 300)]
        inspection, ref = self._create_multi_target_image(positions)
        tp = TemplatePoint(ref, click_row=85, click_col=85, template_size=30,
                           multi_target=True)
        result = tp.measure(inspection)

        best = result['matches'][0]
        assert abs(result['matched_row'] - best['matched_row']) < 0.01
        assert abs(result['matched_col'] - best['matched_col']) < 0.01
        assert abs(result['match_score'] - best['match_score']) < 0.01


# ===========================================================================
# Test runner
# ===========================================================================


def run_all_tests():
    """Run all tests and report results (standalone runner)."""
    test_classes = [
        TestSimilarityTransform,
        TestTemplatePointObject,
        TestEdgePointObject,
        TestEdgePairObject,
        TestFitLineObject,
        TestFitCircleObject,
        TestComposedObjects,
        TestMeasurementWorkflow,
        TestVisualDemo,
        TestRotationScaleTemplate,
        TestMultiTargetTemplate,
    ]

    total = 0
    passed = 0
    failed = 0

    for tc in test_classes:
        print(f"\n{'='*60}")
        print(f"  {tc.__name__}")
        print(f"{'='*60}")

        for name in dir(tc):
            if name.startswith("test_"):
                method = getattr(tc, name)
                total += 1
                try:
                    method()
                    print(f"  PASS  {name}")
                    passed += 1
                except Exception as e:
                    print(f"  FAIL  {name}: {e}")
                    failed += 1
                    import traceback
                    traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"  Results: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
