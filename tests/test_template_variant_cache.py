"""
Cross-frame variant cache invariants for TemplatePoint.

A rendered variant at a given (angle, scale) is a pure function of the
immutable support pixels, so caching rendered variants across frames is only
safe while repeated searches stay deterministic: the same model, the same
image and the same options must produce bit-identical results on every call.

These tests pin that invariant *before* the cache exists, so the cache
implementation lands inside a harness that already fails if it drifts.
"""

import os
import sys

import cv2
import numpy as np

# Ensure the module can be imported from the repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from measure.measure_template import TemplatePoint


# =========================================================================
# Seeded synthetic image generators (self-contained, deterministic)
# =========================================================================

def _reference_image(width: int = 400, height: int = 400) -> np.ndarray:
    """Two notched dark squares on a light ground, blurred like a camera."""
    img = np.ones((height, width), dtype=np.uint8) * 200
    # Feature A with an asymmetric notch, centre ~ (100, 100)
    cv2.rectangle(img, (70, 70), (130, 130), 50, -1)
    cv2.rectangle(img, (70, 70), (90, 90), 200, -1)
    # Feature B with a different notch, centre ~ (300, 200)
    cv2.rectangle(img, (270, 170), (330, 230), 50, -1)
    cv2.rectangle(img, (310, 170), (330, 200), 200, -1)
    return cv2.GaussianBlur(img, (3, 3), 0.8)


def _inspection_image(reference: np.ndarray, angle_deg: float = 0.0,
                      scale: float = 1.0, offset_row: float = 5.0,
                      offset_col: float = 3.0,
                      noise_level: float = 3.0) -> np.ndarray:
    """Warp the reference (rotate/scale/translate) and add seeded noise."""
    rng = np.random.default_rng(20261208)
    h, w = reference.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
    M[0, 2] += offset_col
    M[1, 2] += offset_row
    out = cv2.warpAffine(reference, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if noise_level > 0:
        out = np.clip(out.astype(np.float32)
                      + rng.normal(0, noise_level, out.shape).astype(np.float32),
                      0, 255).astype(np.uint8)
    return out


# =========================================================================
# Test: repeated measure() must be bit-identical
# =========================================================================

class TestRepeatedMeasureEquivalence:
    """Same model + same image + same options => identical result dicts."""

    def test_translation_repeats_identically(self):
        ref = _reference_image()
        img = _inspection_image(ref)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80)
        first = pt.measure(img)
        assert first['valid']
        for _ in range(4):
            assert pt.measure(img) == first

    def test_rotation_search_repeats_identically(self):
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=7.0)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           rotation_invariant=True, angle_range=(-30.0, 30.0),
                           angle_step=1.0)
        first = pt.measure(img)
        assert first['valid']
        for _ in range(2):
            assert pt.measure(img) == first

    def test_multi_target_scale_repeats_identically(self):
        ref = _reference_image()
        img = _inspection_image(ref, scale=1.04)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           scale_invariant=True, scale_range=(0.95, 1.05),
                           scale_step=0.02, multi_target=True)
        first = pt.measure(img)
        assert first['num_matches'] >= 2
        for _ in range(2):
            assert pt.measure(img) == first
