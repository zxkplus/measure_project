"""
Coarse-fine gate regression tests.

The threshold-relative gate (skip the full-resolution rescan of coarse
candidates that provably cannot reach the caller's score threshold) must
change nothing while it is off, and must stay inert on the degenerate
supports where coarse scores are not a reliable bound -- the class the
32x24 flat-support incident came from.

These invariants are pinned *before* the gate exists: with no gate in the
engine both sides of every comparison run the identical code path, so the
tests are green today and stay green only if the implementation honours
"off by default" and the small-support guard.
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
    cv2.rectangle(img, (70, 70), (130, 130), 50, -1)
    cv2.rectangle(img, (70, 70), (90, 90), 200, -1)
    cv2.rectangle(img, (270, 170), (330, 230), 50, -1)
    cv2.rectangle(img, (310, 170), (330, 200), 200, -1)
    return cv2.GaussianBlur(img, (3, 3), 0.8)


def _inspection_image(reference: np.ndarray, angle_deg: float = 0.0,
                      noise_level: float = 3.0) -> np.ndarray:
    """Rotate the reference around its centre and add seeded noise."""
    rng = np.random.default_rng(20261208)
    h, w = reference.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    out = cv2.warpAffine(reference, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if noise_level > 0:
        out = np.clip(out.astype(np.float32)
                      + rng.normal(0, noise_level, out.shape).astype(np.float32),
                      0, 255).astype(np.uint8)
    return out


def _measurement(result: dict) -> dict:
    """The result minus every diagnostics dict (measurement fields only)."""
    out = {key: value for key, value in result.items() if key != 'diagnostics'}
    matches = out.get('matches')
    if matches:
        out['matches'] = [{key: value for key, value in match.items()
                           if key != 'diagnostics'} for match in matches]
    return out


# =========================================================================
# Test: gate-off invariants (green before the gate exists)
# =========================================================================

class TestCoarseGateDefaults:
    """Off means off: unset, explicit zero and guarded small supports."""

    def test_unset_env_matches_explicitly_disabled(self, monkeypatch):
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=6.0)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           rotation_invariant=True, angle_range=(-15.0, 15.0),
                           angle_step=1.0, match_score_threshold=0.7)
        monkeypatch.delenv("MEASURE_TEMPLATE_COARSE_GATE_RATIO", raising=False)
        unset = pt.measure(img)
        assert unset['valid']
        monkeypatch.setenv("MEASURE_TEMPLATE_COARSE_GATE_RATIO", "0")
        off = pt.measure(img)
        assert _measurement(off) == _measurement(unset)

    def test_small_support_guard_keeps_gate_inert(self, monkeypatch):
        # A 24 px support is the 32x24-incident class: its coarse ranking can
        # sit a whole grid cell from the truth, so a score-relative gate must
        # never engage there, whatever the environment asks for.
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=4.0)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=24,
                           rotation_invariant=True, angle_range=(-10.0, 10.0),
                           angle_step=1.0, match_score_threshold=0.5)
        monkeypatch.setenv("MEASURE_TEMPLATE_COARSE_GATE_RATIO", "0.6")
        guarded = pt.measure(img)
        assert guarded['valid']
        monkeypatch.setenv("MEASURE_TEMPLATE_COARSE_GATE_RATIO", "0")
        off = pt.measure(img)
        assert _measurement(off) == _measurement(guarded)
