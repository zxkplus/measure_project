"""The full-resolution refinement window is the variant plus a stated margin.

The window used to be sized from the support *diagonal*, which is only the
right extent when the angle is unrestricted. At one angle it gave a 1560 px
support 346 px of translation freedom where 24 px had been asked for, and the
surplus was paid as a full-resolution correlation over 484k positions instead
of 2.4k. These tests pin the two things that must stay true for the cheaper
window to be legal: it holds the largest variant whole, and the margin it
buys is exactly ``fine_search_radius_px`` on each side.
"""

import math

import cv2
import numpy as np
import pytest

from measure.computation_types import RotatedBox, Space
from measure.preprocessing import RawSpec
from measure.template_search import (
    SearchOptions,
    SupportSpec,
    _fine_span,
    prepare_support,
    search_support,
    variant_size,
)

REFERENCE_SPACE = Space("reference", "px")
SUPPORT_SPACE = Space("support", "px")
INSPECTION_SPACE = Space("inspection", "px")

SIDE = 120


def _prepared(side=SIDE):
    """Return a prepared support carrying a textured ``side`` x ``side`` patch."""
    rng = np.random.RandomState(11)
    texture = cv2.GaussianBlur((rng.rand(side, side) * 255).astype(np.uint8), (5, 5), 1.5)
    cv2.rectangle(texture, (20, 20), (side - 20, side // 2), 255, 2)
    reference = np.zeros((400, 500), np.uint8)
    reference[150:150 + side, 200:200 + side] = texture
    spec = SupportSpec(box=RotatedBox((200.0 + side / 2.0, 150.0 + side / 2.0),
                                      (float(side), float(side)), 0.0),
                       anchor_reference=(200.0 + side / 2.0, 150.0 + side / 2.0))
    result = prepare_support(reference, spec, RawSpec(), reference_space=REFERENCE_SPACE,
                             support_space=SUPPORT_SPACE)
    assert result.valid
    return result.value


def _options(margin_px=24.0, angle_step_deg=1.0):
    return SearchOptions(score_threshold=0.4, fine_search_radius_px=margin_px,
                         angle_step_rad=math.radians(angle_step_deg))


def _expected_span(prepared, angles, margin_px):
    widths = [variant_size(prepared.pixels, a, 1.0, origin=prepared.origin)[0]
              for a in angles]
    heights = [variant_size(prepared.pixels, a, 1.0, origin=prepared.origin)[1]
               for a in angles]
    return (max(widths) + int(math.ceil(2.0 * margin_px)),
            max(heights) + int(math.ceil(2.0 * margin_px)))


def test_unrotated_span_is_the_support_plus_the_margin():
    prepared = _prepared()
    span = _fine_span(prepared, _options(24.0), [0.0], [1.0])
    assert span == (SIDE + 48, SIDE + 48)


def test_span_grows_with_the_rotated_bounding_box():
    prepared = _prepared()
    flat = _fine_span(prepared, _options(24.0), [0.0], [1.0])
    tilted = _fine_span(prepared, _options(24.0), [math.radians(15.0)], [1.0])
    assert tilted[0] > flat[0]
    # A square's rotated bounding box is the diagonal at 45 degrees.
    diagonal = int(math.ceil(SIDE * math.sqrt(2.0))) + 48
    at_45 = _fine_span(prepared, _options(24.0), [math.radians(45.0)], [1.0])
    assert at_45 == (diagonal, diagonal)


@pytest.mark.parametrize("margin", [0.0, 4.0, 24.0, 64.0])
def test_margin_is_translation_freedom_on_each_side(margin):
    prepared = _prepared()
    angles = [math.radians(-15.0), 0.0, math.radians(15.0)]
    span = _fine_span(prepared, _options(margin), angles, [1.0])
    assert span == _expected_span(prepared, angles, margin)


def test_span_never_exceeds_the_legacy_diagonal_bound():
    """The tight window is a subset of the old one, so it cannot cost more."""
    prepared = _prepared()
    options = _options(24.0)
    for angle_deg in (-30.0, -15.0, 0.0, 15.0, 30.0):
        angle = math.radians(angle_deg)
        span = _fine_span(prepared, options, [angle], [1.0])
        legacy = (math.ceil(2.0 * (0.5 * math.hypot(SIDE, SIDE) + 24.0)),
                  math.ceil(2.0 * (0.5 * math.hypot(SIDE, SIDE) + 24.0)))
        assert span[0] <= legacy[0]
        assert span[1] <= legacy[1]


def test_rotated_search_keeps_every_pose_available():
    """The window must still hold the variant whole, or poses get dropped."""
    prepared = _prepared()
    reference, _ = _scene(prepared)
    options = SearchOptions(
        score_threshold=0.4, max_matches=1, subpixel=True,
        fine_search_radius_px=24.0,
        angle_min_rad=math.radians(-15.0), angle_max_rad=math.radians(15.0),
        angle_step_rad=math.radians(1.0), coarse_fine=True,
        coarse_angle_step_rad=math.radians(5.0))
    result = search_support(reference, prepared, options, image_space=INSPECTION_SPACE)
    assert result.valid
    assert result.diagnostics["unavailable_variant_count"] == 0
    windows = result.diagnostics["fine_windows"]
    assert windows
    largest = max(max(entry["width"], entry["height"]) for entry in windows)
    assert largest < 2.0 * (0.5 * math.hypot(SIDE, SIDE) + 24.0)


def test_reported_radius_matches_the_window_it_used():
    prepared = _prepared()
    reference, _ = _scene(prepared)
    options = _options(24.0)
    result = search_support(reference, prepared, options, image_space=INSPECTION_SPACE)
    assert result.valid
    windows = result.diagnostics["fine_windows"]
    expected = 0.5 * max(max(entry["width"], entry["height"]) for entry in windows)
    assert result.diagnostics["fine_search_radius"] == pytest.approx(expected)


def _scene(prepared):
    """Return an inspection image holding the support at a known offset."""
    reference = np.zeros((400, 500), np.uint8)
    reference[150:150 + SIDE, 200:200 + SIDE] = np.asarray(prepared.pixels, dtype=np.uint8)
    inspection = np.zeros_like(reference)
    inspection[166:166 + SIDE, 214:214 + SIDE] = np.asarray(prepared.pixels, dtype=np.uint8)
    return inspection, (214 + SIDE / 2.0, 166 + SIDE / 2.0)


def test_translated_target_is_still_located_exactly():
    """Shrinking the window must not move the reported centre."""
    prepared = _prepared()
    inspection, expected_centre = _scene(prepared)
    result = search_support(inspection, prepared, _options(24.0),
                            image_space=INSPECTION_SPACE)
    assert result.valid
    centre = result.value.matches[0].center
    assert centre[0] == pytest.approx(expected_centre[0], abs=0.05)
    assert centre[1] == pytest.approx(expected_centre[1], abs=0.05)