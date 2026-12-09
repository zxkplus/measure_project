"""The ``region`` contract: expectation derivation, clipping guard and diagnostics.

The three-layer priority (explicit region > derived expectation > full image) is
exercised through the public HTTP contract, together with the self-describing
errors and the four ``search_plan`` fields. The no-parameter path is pinned to
the explicit-full-image path bit for bit.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from measure_api.v2.app import create_app
from measure_api.v2.families.templates import SearchExpect, TemplateSearch
from measure_api.v2.models import ServiceSettings

DATA = Path(__file__).parent / "data" / "template-precision" / "tooth"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))


def ref(path: str) -> dict:
    return {"root": "exchange", "path": path}


def call(client, route, payload):
    response = client.post("/api/v2" + route, json=payload)
    assert response.status_code == 200, response.text
    return response.json()["result"]


def error(client, route, payload):
    response = client.post("/api/v2" + route, json=payload)
    assert response.status_code == 422, response.text
    return response.json()["error"]


@pytest.fixture
def client(tmp_path):
    settings = ServiceSettings(shared_roots={"exchange": tmp_path}, max_workers=1)
    with TestClient(create_app(settings)) as value:
        yield value


def teach(client, tmp_path):
    """Build the 60x20 textured support used by the region cases."""
    rng = np.random.default_rng(7)
    patch = rng.integers(20, 230, (20, 60), dtype=np.uint8)
    reference = np.zeros((100, 160), np.uint8)
    reference[30:50, 40:100] = patch
    cv2.imwrite(str(tmp_path / "reference.png"), reference)
    built = call(client, "/template-builds", {
        "image": ref("reference.png"),
        "roi": {"center": {"x": 69.5, "y": 39.5}, "width": 60, "height": 20},
        "anchor": {"x": 45, "y": 35},
        "preprocessing": {"type": "raw"},
        "output": {"directory": ref("templates")},
    })
    return patch, built["artifacts"][0]["file"]


def scene(client, tmp_path):
    """Teach the support and write one 300x200 inspection image at (129.5, 79.5)."""
    patch, asset = teach(client, tmp_path)
    image = np.zeros((200, 300), np.uint8)
    image[70:90, 100:160] = patch
    cv2.imwrite(str(tmp_path / "inspection.png"), image)
    return asset


def match_payload(asset, search=None):
    return {"image": ref("inspection.png"), "template": asset,
            "search": search or {"score_threshold": 0.9}}


# ---------------------------------------------------------------------------
# 1. No parameters keeps the pre-contract behaviour, bit for bit.
# ---------------------------------------------------------------------------


def test_omitted_region_is_bit_identical_to_explicit_full_image(client, tmp_path):
    shutil.copy(DATA / "frame-sc.png", tmp_path / "frame-sc.png")
    shutil.copy(DATA / "template.npz", tmp_path / "template.npz")
    payload = {"image": ref("frame-sc.png"), "template": ref("template.npz"),
               "search": GOLDEN["search"]}
    omitted = call(client, "/template-matches", payload)
    explicit = call(client, "/template-matches", {
        **payload,
        "search": {**GOLDEN["search"],
                   "region": {"x": 0, "y": 0, "width": 1024, "height": 768}},
    })
    assert omitted["valid"] and explicit["valid"]
    # The contract calls this equivalence out explicitly: no region and an
    # explicit full-image region must produce identical observations.
    assert omitted["matches"][0]["center"] == explicit["matches"][0]["center"]
    assert omitted["matches"][0]["score"] == explicit["matches"][0]["score"]
    assert omitted["matches"][0]["anchor"] == explicit["matches"][0]["anchor"]
    assert omitted["diagnostics"]["search_plan"]["region_source"] == "full"
    assert omitted["diagnostics"]["search_plan"]["region_applied"] == {
        "x": 0, "y": 0, "width": 1024, "height": 768}
    assert omitted["diagnostics"]["search_plan"]["region_clipped"] is False
    assert explicit["diagnostics"]["search_plan"]["region_source"] == "request"


# ---------------------------------------------------------------------------
# 2. Explicit region wins over the expectation.
# ---------------------------------------------------------------------------


def test_explicit_region_takes_priority_over_expect(client, tmp_path):
    asset = scene(client, tmp_path)
    region = {"x": 70, "y": 40, "width": 120, "height": 80}
    result = call(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.9,
        "region": region,
        "expect": {"x": 10, "y": 10, "margin_px": 200},
    }))
    plan = result["diagnostics"]["search_plan"]
    assert plan["region_source"] == "request"
    assert plan["region_applied"] == region
    assert result["valid"]


# ---------------------------------------------------------------------------
# 3. Expectation derivation: template + 2*margin, clamped to the image.
# ---------------------------------------------------------------------------


def test_expect_derives_window_from_template_and_margin(client, tmp_path):
    asset = scene(client, tmp_path)
    blank = np.zeros((200, 300), np.uint8)
    cv2.imwrite(str(tmp_path / "blank.png"), blank)
    base = {"image": ref("blank.png"), "template": asset, "search": {}}

    top_left = call(client, "/template-matches", {
        **base, "search": {"expect": {"x": 0, "y": 0, "margin_px": 60}}})
    plan = top_left["diagnostics"]["search_plan"]
    assert plan["region_source"] == "derived"
    # 60 + 2*60 = 180 wide, 20 + 2*60 = 140 high, clamped at the origin.
    assert plan["region_applied"] == {"x": 0, "y": 0, "width": 180, "height": 140}

    far = call(client, "/template-matches", {
        **base, "search": {"expect": {"x": 1000, "y": 1000, "margin_px": 60}}})
    plan = far["diagnostics"]["search_plan"]
    # The same window is pushed inside the 300x200 image at the far corner.
    assert plan["region_applied"] == {"x": 120, "y": 60, "width": 180, "height": 140}


def test_expect_margin_is_bounded():
    assert SearchExpect(x=0, y=0).margin_px == 60
    with pytest.raises(ValueError):
        SearchExpect(x=0, y=0, margin_px=-1)
    with pytest.raises(ValueError):
        SearchExpect(x=0, y=0, margin_px=2049)
    assert TemplateSearch().expect is None
    assert TemplateSearch().on_clipped == "reject"


def test_full_image_window_with_oversized_support_stays_http_200(client, tmp_path):
    """No region/expect and an explicit whole-image region share the legacy answer."""
    _, asset = teach(client, tmp_path)
    # The 60x20 support cannot fit a 30x20 image; a window equal to the whole
    # image is the legacy path, so the engine (not the new size check) owns the
    # answer. §3.6 pins the omitted and explicit-whole-image forms as equivalent.
    cv2.imwrite(str(tmp_path / "tiny.png"), np.zeros((20, 30), np.uint8))
    whole = {"x": 0, "y": 0, "width": 30, "height": 20}
    for search, source in (
            ({"score_threshold": 0.9}, "full"),
            ({"score_threshold": 0.9, "region": whole}, "request")):
        response = client.post("/api/v2/template-matches", json={
            "image": ref("tiny.png"), "template": asset, "search": search,
        })
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["valid"] is False
        assert result["reason"] == "support_exceeds_search_area"
        plan = result["diagnostics"]["search_plan"]
        assert plan["region_source"] == source
        assert plan["region_applied"] == whole


# ---------------------------------------------------------------------------
# 4-5. The two self-describing errors.
# ---------------------------------------------------------------------------


def test_region_too_small_reports_template_and_minimum(client, tmp_path):
    asset = scene(client, tmp_path)
    failure = error(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.9,
        "region": {"x": 100, "y": 70, "width": 30, "height": 20},
    }))
    assert failure["code"] == "template.region_too_small"
    assert failure["details"]["template"] == [60, 20]
    assert failure["details"]["region"] == [30, 20]
    assert failure["details"]["minimum"] == [60, 20]


def test_region_outside_reports_maximum_window_at_that_position(client, tmp_path):
    asset = scene(client, tmp_path)
    failure = error(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.9,
        "region": {"x": 250, "y": 150, "width": 100, "height": 100},
    }))
    assert failure["code"] == "template.region_outside"
    assert failure["details"]["image"] == [300, 200]
    assert failure["details"]["region"] == [250, 150, 100, 100]
    # Only 50 columns and 50 rows remain to the right/below that origin.
    assert failure["details"]["maximum"] == [50, 50]
    assert failure["details"]["legacy_code"] == "template.search_outside"


def test_region_outside_keeps_a_legacy_alias(client, tmp_path):
    """The historical spelling stays discoverable for clients that match on it."""
    from measure_api.v2.families.templates import REGION_OUTSIDE_LEGACY_CODE
    assert REGION_OUTSIDE_LEGACY_CODE == "template.search_outside"


def test_region_outside_clamps_maximum_to_zero_past_the_image(client, tmp_path):
    asset = scene(client, tmp_path)
    failure = error(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.9,
        # The origin itself is beyond the 300 px width.
        "region": {"x": 400, "y": 100, "width": 60, "height": 40},
    }))
    assert failure["code"] == "template.region_outside"
    assert failure["details"]["region"] == [400, 100, 60, 40]
    # A negative "maximum" would read as a usable window; zero = no room left.
    assert failure["details"]["maximum"] == [0, 100]


def test_api_reference_catalogues_the_region_errors():
    """The deprecated token must remain discoverable by API clients."""
    reference = (Path(__file__).resolve().parents[2]
                 / "docs/v2-api-reference.md").read_text(encoding="utf-8")
    assert "## Error catalogue: template search region contract" in reference
    section = reference.split(
        "## Error catalogue: template search region contract", 1)[1]
    for token in ("template.region_too_small", "template.region_outside",
                  "template.region_clipped", "template.search_outside",
                  "legacy_code", "half_extent", "Deprecated alias"):
        assert token in section, token
    assert "max(0, image_width - x)" in section
    assert "max(template_width, template_height) / 2" in section


# ---------------------------------------------------------------------------
# 6. Clipping: reject by default, flag on request.
# ---------------------------------------------------------------------------


CLIPPING_REGION = {"x": 100, "y": 69, "width": 61, "height": 25}


def test_clipped_match_is_rejected_by_default(client, tmp_path):
    asset = scene(client, tmp_path)
    failure = error(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.6, "region": CLIPPING_REGION,
    }))
    assert failure["code"] == "template.region_clipped"
    details = failure["details"]
    assert details["region"] == CLIPPING_REGION
    assert details["center"] == pytest.approx(
        {"x": 129.5, "y": 79.5}, abs=1.0)
    assert details["half_extent"] == pytest.approx(30.0, abs=0.1)


def test_on_clipped_flag_keeps_the_match_and_reports_it(client, tmp_path):
    asset = scene(client, tmp_path)
    result = call(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.6, "region": CLIPPING_REGION, "on_clipped": "flag",
    }))
    assert result["valid"] and result["matches"]
    plan = result["diagnostics"]["search_plan"]
    assert plan["region_source"] == "request"
    assert plan["region_applied"] == CLIPPING_REGION
    assert plan["region_clipped"] is True


# ---------------------------------------------------------------------------
# 7. The four search_plan fields describe the applied window.
# ---------------------------------------------------------------------------


def test_search_plan_publishes_all_four_region_fields(client, tmp_path):
    asset = scene(client, tmp_path)
    region = {"x": 70, "y": 40, "width": 120, "height": 80}
    result = call(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.9, "region": region,
    }))
    plan = result["diagnostics"]["search_plan"]
    assert plan["region_source"] == "request"
    assert plan["region_applied"] == region
    assert plan["region_clipped"] is False
    # Suggested window: the match centre plus the 60x20 template plus a fixed
    # 60 px margin, clamped into the 300x200 image.
    #   w = 60 + 120 = 180, h = 20 + 120 = 140
    #   x = clamp(129.5 - 90, 0, 120) -> 39
    #   y = clamp(79.5 - 70, 0, 60) -> 9
    assert plan["suggested_region"] == {
        "x": 39, "y": 9, "width": 180, "height": 140}

    # The suggestion is accepted verbatim as an expectation, and reproduces the
    # window the server itself recommended.
    reused = call(client, "/template-matches", match_payload(asset, {
        "score_threshold": 0.9,
        "expect": {"x": plan["suggested_region"]["x"] + 90,
                   "y": plan["suggested_region"]["y"] + 70,
                   "margin_px": 60},
    }))
    assert reused["diagnostics"]["search_plan"]["region_applied"] == {
        "x": 39, "y": 9, "width": 180, "height": 140}