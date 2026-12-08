"""
Cross-frame variant cache invariants for TemplatePoint.

A rendered variant at a given (angle, scale) is a pure function of the
immutable support pixels, so caching rendered variants across frames is only
safe while repeated searches stay deterministic: the same model, the same
image and the same options must produce bit-identical results on every call.

These tests pin that invariant *before* the cache exists, so the cache
implementation lands inside a harness that already fails if it drifts.
"""

import math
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

def _comparable(result: dict) -> dict:
    """Drop variant-cache counters: they grow by design between searches.

    The invariant under test is the measurement (positions, scores, matches).
    ``variant_cache_*`` diagnostics are lifetime observability counters, so
    the second identical search legitimately reports more hits than the first.
    """
    out = dict(result)
    diag = out.get('diagnostics')
    if isinstance(diag, dict):
        out['diagnostics'] = {key: value for key, value in diag.items()
                              if not key.startswith('variant_cache_')}
    matches = out.get('matches')
    if matches:
        out['matches'] = [_comparable(match) for match in matches]
    return out


def _measurement(result: dict) -> dict:
    """The result minus every diagnostics dict (measurement fields only)."""
    out = {key: value for key, value in result.items() if key != 'diagnostics'}
    matches = out.get('matches')
    if matches:
        out['matches'] = [{key: value for key, value in match.items()
                           if key != 'diagnostics'} for match in matches]
    return out


class TestRepeatedMeasureEquivalence:
    """Same model + same image + same options => identical measurements."""

    def test_translation_repeats_identically(self):
        ref = _reference_image()
        img = _inspection_image(ref)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80)
        first = pt.measure(img)
        assert first['valid']
        for _ in range(4):
            assert _comparable(pt.measure(img)) == _comparable(first)

    def test_rotation_search_repeats_identically(self):
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=7.0)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           rotation_invariant=True, angle_range=(-30.0, 30.0),
                           angle_step=1.0)
        first = pt.measure(img)
        assert first['valid']
        for _ in range(2):
            assert _comparable(pt.measure(img)) == _comparable(first)

    def test_multi_target_scale_repeats_identically(self):
        ref = _reference_image()
        img = _inspection_image(ref, scale=1.04)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           scale_invariant=True, scale_range=(0.95, 1.05),
                           scale_step=0.02, multi_target=True)
        first = pt.measure(img)
        assert first['num_matches'] >= 2
        for _ in range(2):
            assert _comparable(pt.measure(img)) == _comparable(first)


# =========================================================================
# Test: the cache engages, is bounded, and stays out of the way
# =========================================================================

class TestVariantCacheBehaviour:
    """The cache must accelerate without changing any reported match."""

    def test_cache_engages_across_frames(self, monkeypatch):
        monkeypatch.delenv("MEASURE_TEMPLATE_VARIANT_CACHE_BYTES", raising=False)
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=6.0)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           rotation_invariant=True, angle_range=(-15.0, 15.0),
                           angle_step=1.0)
        first = pt.measure(img)
        assert first['valid']
        assert first['diagnostics']['variant_cache_misses'] > 0
        hits_first = first['diagnostics']['variant_cache_hits']
        second = pt.measure(img)
        # The first search already reuses variants across rescan windows; the
        # second must additionally reuse everything the first one rendered.
        assert second['diagnostics']['variant_cache_hits'] > hits_first
        assert _comparable(second) == _comparable(first)

    def test_tiny_budget_falls_back_to_rendering(self, monkeypatch):
        # One byte can never hold a variant, so every pose renders on demand.
        monkeypatch.setenv("MEASURE_TEMPLATE_VARIANT_CACHE_BYTES", "1")
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=6.0)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           rotation_invariant=True, angle_range=(-15.0, 15.0),
                           angle_step=1.0)
        first = pt.measure(img)
        second = pt.measure(img)
        for diag in (first['diagnostics'], second['diagnostics']):
            assert diag['variant_cache_hits'] == 0
            assert diag['variant_cache_entries'] == 0
        assert _comparable(second) == _comparable(first)

    def test_disabled_cache_matches_enabled_results(self, monkeypatch):
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=6.0)
        common = dict(click_row=100, click_col=100, template_size=80,
                      rotation_invariant=True, angle_range=(-15.0, 15.0),
                      angle_step=1.0)
        monkeypatch.setenv("MEASURE_TEMPLATE_VARIANT_CACHE_BYTES", "0")
        pt_off = TemplatePoint(ref, **common)
        off = pt_off.measure(img)
        monkeypatch.setenv("MEASURE_TEMPLATE_VARIANT_CACHE_BYTES", "")
        pt_on = TemplatePoint(ref, **common)
        on = pt_on.measure(img)
        assert _measurement(off) == _measurement(on)

    def test_thread_count_does_not_change_results(self, monkeypatch):
        monkeypatch.delenv("MEASURE_TEMPLATE_VARIANT_CACHE_BYTES", raising=False)
        ref = _reference_image()
        img = _inspection_image(ref, angle_deg=5.0)
        pt = TemplatePoint(ref, click_row=100, click_col=100, template_size=80,
                           rotation_invariant=True, angle_range=(-20.0, 20.0),
                           angle_step=1.0)
        monkeypatch.setenv("MEASURE_TEMPLATE_SEARCH_THREADS", "1")
        single = pt.measure(img)
        monkeypatch.setenv("MEASURE_TEMPLATE_SEARCH_THREADS", "16")
        many = pt.measure(img)
        assert _measurement(many) == _measurement(single)

    def test_inplace_variants_bypass_the_cache(self):
        from measure.computation_types import Space, make_mapping
        from measure.template_search import (PreparedSupport, SearchOptions,
                                             _variant_for_correlation,
                                             new_variant_cache)

        ref = _reference_image()
        template = np.ascontiguousarray(ref[60:140, 60:140], dtype=np.float32)
        space = Space("engine", "px")
        prepared = PreparedSupport(
            pixels=template,
            valid_mask=np.ones(template.shape[:2], dtype=bool),
            anchor_support=(40.0, 40.0),
            support_to_reference=make_mapping(
                np.eye(3, dtype=np.float64), source=space, destination=space,
                kind="similarity"),
            reference_space=space,
            support_space=space,
            mask=None,
            variant_cache=new_variant_cache(),
        )
        cache = prepared.variant_cache
        # An inplace variant may live in a caller-owned buffer, so it must
        # never be stored: two calls, zero hits, zero entries.
        inplace = SearchOptions(inplace_variants=True)
        for _ in range(2):
            value = _variant_for_correlation(
                template, prepared, inplace, math.radians(5.0), 1.0)
            assert value[0].size > 0 and value[0].dtype == np.float32
        assert cache.hits == 0
        assert cache.entries == {}
        # The same poses with a regular render go through the cache instead.
        regular = SearchOptions(inplace_variants=False)
        _variant_for_correlation(template, prepared, regular,
                                 math.radians(5.0), 1.0)
        _variant_for_correlation(template, prepared, regular,
                                 math.radians(5.0), 1.0)
        assert cache.hits == 1
        assert len(cache.entries) == 1
