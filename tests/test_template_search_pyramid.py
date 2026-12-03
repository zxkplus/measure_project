"""Pyramid verify-level geometry and the single-pose short-circuit.

These cover the speed-up work on the NCC search:

* ``render_variant`` returns the support untouched at the identity pose (A1).
* An entirely valid footprint is ordinary NCC, so a mask that is all ones scores
  exactly like no mask (A2).
* ``_rescale_match`` re-derives centre/anchor/size from the *target* grid's
  support, so hopping a verify-level match back to full resolution keeps the
  full support's exact pixel-centre offset instead of the decimated truncated
  one (B1). The pose linear part is grid-independent and must not be scaled.
* When the verify grid equals the coarse grid and there is one pose, the coarse
  peak is the answer: the engine skips the redundant neighbourhood rescan and
  the second decimation (B3).

The support sides are deliberately odd so ``floor(side * 0.5)`` truncates and the
old one-pixel bias would show up if the geometry regressed.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure.computation_types import Space
from measure.template_search import (
    PreparedSupport,
    SearchOptions,
    correlate,
    render_variant,
    search_support,
)

SUPPORT_W, SUPPORT_H = 101, 83
FRAME_W, FRAME_H = 400, 300
TOP_LEFT = (120, 90)


def _support() -> np.ndarray:
    rng = np.random.default_rng(20261203)
    # A distinctive, well-textured patch: smooth background plus sharp features.
    yy, xx = np.mgrid[0:SUPPORT_H, 0:SUPPORT_W]
    base = 128 + 40 * np.sin(xx / 7.0) * np.cos(yy / 5.0)
    base += rng.normal(0, 6, (SUPPORT_H, SUPPORT_W))
    return np.clip(base, 0, 255).astype(np.float32)


def _frame(support: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(7)
    frame = rng.normal(128, 12, (FRAME_H, FRAME_W)).astype(np.float32)
    x0, y0 = TOP_LEFT
    frame[y0:y0 + SUPPORT_H, x0:x0 + SUPPORT_W] = support
    return np.clip(frame, 0, 255).astype(np.float32)


def _prepared(support: np.ndarray) -> PreparedSupport:
    return PreparedSupport(
        pixels=np.ascontiguousarray(support, dtype=np.float32),
        valid_mask=np.ones((SUPPORT_H, SUPPORT_W), dtype=bool),
        anchor_support=((SUPPORT_W - 1) / 2.0, (SUPPORT_H - 1) / 2.0),
        support_to_reference=None,
        reference_space=None,
        support_space=Space("support", "px"),
        mask=None,
        origin="pixel_center",
    )


def _options(**kw) -> SearchOptions:
    base = dict(
        score_threshold=0.5, max_matches=1, subpixel=True, coarse_fine=False,
        angle_list=(0.0,), scale_list=(1.0,), auto_levels=False,
    )
    base.update(kw)
    return SearchOptions(**base)


def _locate(frame, prepared, options):
    obs = search_support(frame, prepared, options, image_space=Space("image", "px"))
    assert obs.valid and obs.value is not None, obs.reason
    assert obs.value.matches, "expected a match"
    return obs.value.matches[0], obs.diagnostics


class TestIdentityRender:
    def test_identity_pose_returns_pixels_unchanged(self):
        support = _support()
        rendered = render_variant(support, 0.0, 1.0, origin="pixel_center")
        np.testing.assert_array_equal(rendered.pixels, support)
        np.testing.assert_allclose(rendered.matrix, np.eye(3))
        assert rendered.mask is None
        assert rendered.size_wh == (SUPPORT_W, SUPPORT_H)
        assert rendered.center == pytest.approx(((SUPPORT_W - 1) / 2, (SUPPORT_H - 1) / 2))

    def test_all_valid_mask_scores_like_no_mask(self):
        support = _support()
        frame = _frame(support)
        ones = np.ones((SUPPORT_H, SUPPORT_W), dtype=np.float32)
        a = correlate(frame, support, None)
        b = correlate(frame, support, ones)
        np.testing.assert_array_equal(a, b)


class TestVerifyLevelGeometry:
    def test_verify_hop_keeps_full_support_offset(self):
        support = _support()
        frame = _frame(support)
        prepared = _prepared(support)
        full, _ = _locate(frame, prepared, _options(
            decimate_exponent=0, coarse_template_side=200))
        verify, diag = _locate(frame, prepared, _options(
            decimate_exponent=1, coarse_template_side=60, min_verify_level=1))
        # The half-resolution peak maps back with the full support's centre
        # offset; the old truncated offset lost a whole pixel on odd sides.
        assert verify.center[0] == pytest.approx(full.center[0], abs=0.2)
        assert verify.center[1] == pytest.approx(full.center[1], abs=0.2)
        assert verify.center[0] == pytest.approx(TOP_LEFT[0] + (SUPPORT_W - 1) / 2, abs=0.2)
        assert verify.center[1] == pytest.approx(TOP_LEFT[1] + (SUPPORT_H - 1) / 2, abs=0.2)
        # The pose linear part is grid-independent: a frame hop must not scale it.
        matrix = np.array(verify.support_to_image.matrix)
        assert matrix[0, 0] == pytest.approx(1.0)
        assert matrix[1, 1] == pytest.approx(1.0)
        assert verify.size_wh == pytest.approx((SUPPORT_W, SUPPORT_H))
        assert diag["verify_level"] == 1

    def test_single_pose_same_level_short_circuits(self):
        support = _support()
        frame = _frame(support)
        prepared = _prepared(support)
        _, diag = _locate(frame, prepared, _options(
            decimate_exponent=1, coarse_template_side=60, min_verify_level=1))
        assert diag["search_strategy"] == "single_decimated"
        assert diag["fine_neighborhoods"] == 0
        # One pose, one correlation: no redundant neighbourhood rescan.
        assert diag["ncc_evaluations"] == 1

    def test_multi_pose_does_not_short_circuit(self):
        support = _support()
        frame = _frame(support)
        prepared = _prepared(support)
        _, diag = _locate(frame, prepared, _options(
            decimate_exponent=1, coarse_template_side=60, min_verify_level=1,
            angle_list=(0.0, 0.05), coarse_fine=False))
        assert diag["search_strategy"] != "single_decimated"

    def test_default_verify_zero_unchanged(self):
        support = _support()
        frame = _frame(support)
        prepared = _prepared(support)
        # pyramid_levels=0 with a small side cap still decimates the coarse scan
        # and verifies at full resolution (the historical path). It must not take
        # the single-pose short-circuit, and must land on the true pose.
        default, diag = _locate(frame, prepared, _options(
            decimate_exponent=0, coarse_template_side=64))
        assert diag["verify_level"] == 0
        assert diag["search_strategy"] != "single_decimated"
        assert default.center[0] == pytest.approx(TOP_LEFT[0] + (SUPPORT_W - 1) / 2, abs=0.05)
        assert default.center[1] == pytest.approx(TOP_LEFT[1] + (SUPPORT_H - 1) / 2, abs=0.05)
