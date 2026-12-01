"""A coarse neighbourhood that cannot win is not rescanned at full resolution.

The coarse stage admits every peak above the relaxed threshold, so one target
easily yields a dozen neighbourhoods, each costing a full-resolution scan. The
bound is the bounded-correlation argument moved up one level: once a
neighbourhood has been refined, another whose *coarse* score sits further below
it than any plausible gain cannot overtake it, so scanning it buys nothing.

The tests pin the three halves of that: the dominated neighbourhood is skipped,
the answer is unchanged, and every safety valve (all-matches, a large slack, too
few refined matches) disables the pruning.
"""

import math

import cv2
import numpy as np
import pytest

from measure.computation_types import RotatedBox, Space
from measure.preprocessing import RawSpec
from measure.template_search import (
    DEFAULT_NEIGHBOURHOOD_SCORE_SLACK,
    SearchOptions,
    SupportSpec,
    neighbourhood_score_slack,
    prepare_support,
    search_support,
)

REFERENCE_SPACE = Space("reference", "px")
SUPPORT_SPACE = Space("support", "px")
INSPECTION_SPACE = Space("inspection", "px")

SIDE = 120
#: The bound used by the tests. Not the default: the default is 0 (off), because
#: the bound is empirical and one shipped support (a 32x24 flat patch) gets a
#: coarse ranking a whole grid cell away from the truth.
SLACK = 0.10


def _prepared():
    rng = np.random.RandomState(11)
    texture = cv2.GaussianBlur((rng.rand(SIDE, SIDE) * 255).astype(np.uint8), (5, 5), 1.5)
    cv2.rectangle(texture, (20, 20), (SIDE - 20, 60), 255, 2)
    reference = np.zeros((400, 600), np.uint8)
    reference[150:150 + SIDE, 200:200 + SIDE] = texture
    spec = SupportSpec(box=RotatedBox((260.0, 210.0), (float(SIDE), float(SIDE)), 0.0),
                       anchor_reference=(260.0, 210.0))
    result = prepare_support(reference, spec, RawSpec(), reference_space=REFERENCE_SPACE,
                             support_space=SUPPORT_SPACE)
    assert result.valid
    return result.value, texture


def _scene(prepared, texture):
    """Return an inspection image with the target plus a degraded second copy."""
    inspection = np.zeros((400, 600), np.uint8)
    inspection[150:150 + SIDE, 200:200 + SIDE] = texture
    # Blurred: well above the coarse threshold, far below the untouched copy.
    inspection[150:150 + SIDE, 360:360 + SIDE] = cv2.GaussianBlur(texture, (15, 15), 6)
    return inspection


def _options(max_matches=1):
    return SearchOptions(
        score_threshold=0.4, max_matches=max_matches, subpixel=True, coarse_fine=True,
        angle_min_rad=0.0, angle_max_rad=0.0, angle_step_rad=math.radians(1.0),
        coarse_angle_step_rad=math.radians(5.0))


def _run(monkeypatch, slack, max_matches=1):
    """Search the two-copy scene with ``slack`` as the pruning bound."""
    prepared, texture = _prepared()
    inspection = _scene(prepared, texture)
    # The slack is read per search, so the environment is the switch under test.
    monkeypatch.setenv("MEASURE_TEMPLATE_NEIGHBOURHOOD_SLACK", str(slack))
    return search_support(inspection, prepared, _options(max_matches),
                          image_space=INSPECTION_SPACE)


def test_the_dominated_neighbourhood_is_skipped(monkeypatch):
    result = _run(monkeypatch, SLACK)
    assert result.valid
    diagnostics = result.diagnostics
    assert diagnostics["fine_neighborhoods_available"] >= 2
    assert diagnostics["fine_neighborhoods_skipped"] >= 1
    assert diagnostics["fine_neighborhoods_refined"] == 1
    assert diagnostics["searched_variant_count"] == 1
    assert diagnostics["fine_score_slack"] == pytest.approx(SLACK)


def test_pruning_does_not_change_the_answer(monkeypatch):
    pruned = _run(monkeypatch, SLACK)
    exhaustive = _run(monkeypatch, 2.0)
    assert pruned.valid and exhaustive.valid
    assert exhaustive.diagnostics["fine_neighborhoods_skipped"] == 0
    assert exhaustive.diagnostics["fine_neighborhoods_refined"] >= 2
    best = pruned.value.matches[0]
    reference = exhaustive.value.matches[0]
    # Bit-identical, not merely close: the skipped scan could never have won.
    assert best.center == reference.center
    assert best.score == reference.score
    assert best.angle_rad == reference.angle_rad


def test_all_matches_disables_pruning(monkeypatch):
    """``max_matches == 0`` asks for every instance, so nothing may be dropped."""
    result = _run(monkeypatch, DEFAULT_NEIGHBOURHOOD_SCORE_SLACK, max_matches=0)
    assert result.valid
    assert result.diagnostics["fine_neighborhoods_skipped"] == 0
    assert result.diagnostics["fine_score_slack"] is None


def test_requested_match_count_is_never_pruned_away(monkeypatch):
    """Two requested matches means two neighbourhoods must be refined."""
    result = _run(monkeypatch, DEFAULT_NEIGHBOURHOOD_SCORE_SLACK, max_matches=2)
    assert result.valid
    assert result.diagnostics["fine_neighborhoods_refined"] >= 2
    assert len(result.value.matches) == 2


def test_a_large_slack_disables_pruning(monkeypatch):
    result = _run(monkeypatch, 2.0)
    assert result.diagnostics["fine_neighborhoods_skipped"] == 0


def test_the_default_does_not_prune():
    """Off unless asked: the bound is empirical, so it is never a silent default."""
    assert DEFAULT_NEIGHBOURHOOD_SCORE_SLACK == 0.0
    prepared, texture = _prepared()
    inspection = _scene(prepared, texture)
    result = search_support(inspection, prepared, _options(1),
                            image_space=INSPECTION_SPACE)
    assert result.valid
    assert result.diagnostics["fine_neighborhoods_skipped"] == 0
    assert result.diagnostics["fine_score_slack"] is None


def test_env_override_is_read(monkeypatch):
    monkeypatch.setenv("MEASURE_TEMPLATE_NEIGHBOURHOOD_SLACK", "0.25")
    assert neighbourhood_score_slack() == pytest.approx(0.25)
    monkeypatch.setenv("MEASURE_TEMPLATE_NEIGHBOURHOOD_SLACK", "not-a-number")
    assert neighbourhood_score_slack() == pytest.approx(DEFAULT_NEIGHBOURHOOD_SCORE_SLACK)
    monkeypatch.delenv("MEASURE_TEMPLATE_NEIGHBOURHOOD_SLACK")
    assert neighbourhood_score_slack() == pytest.approx(DEFAULT_NEIGHBOURHOOD_SCORE_SLACK)