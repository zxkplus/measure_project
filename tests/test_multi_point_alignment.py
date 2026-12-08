"""Rectangular control regions for multi-point alignment.

The strategy used to place one fixed 40 px *square* per control point, which
could not cover a long thin feature and could not be tuned per point.  These
tests pin the replacement: independent width/height, an editable angle, a
per-region matching policy, backward compatibility with the point spelling, and
the one convention that is easy to get backwards — the pose grid has to be
centred on the region's own angle.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import cv2

from measure.rectify import crop_and_straighten
from measure.alignment import (
    ControlPoint,
    MultiPointAlignment,
    SingleBoxAlignment,
    patch_box_to_reference,
    reference_box_to_patch,
)


REF_SIZE = (600, 600)
BOX_CENTER = (300.0, 300.0)
BOX_SIZE = (240.0, 260.0)


def make_texture(seed: int = 9, size: int = 600) -> np.ndarray:
    """A deterministic, well-textured grayscale part."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 45, np.uint8)
    for _ in range(90):
        cv2.circle(
            img,
            (int(rng.integers(30, size - 30)), int(rng.integers(30, size - 30))),
            int(rng.integers(4, 13)),
            int(rng.integers(120, 255)),
            -1,
        )
    for _ in range(60):
        p0 = tuple(int(v) for v in rng.integers(20, size - 20, 2))
        p1 = tuple(int(v) for v in rng.integers(20, size - 20, 2))
        cv2.line(img, p0, p1, int(rng.integers(80, 220)), 2)
    return img


REGIONS = (
    # (center_row, center_col, height, width, angle_deg)
    (40.0, 45.0, 34.0, 70.0, 15.0),
    (40.0, 215.0, 34.0, 70.0, -20.0),
    (200.0, 45.0, 60.0, 28.0, 0.0),
    (200.0, 215.0, 34.0, 70.0, 30.0),
)


def build_strategy(regions=REGIONS, reference: np.ndarray | None = None):
    """Teach a multi-point strategy with rectangular control regions."""
    reference = make_texture() if reference is None else reference
    strategy = MultiPointAlignment()
    strategy.teach(reference, center=BOX_CENTER, size=BOX_SIZE, angle_deg=0.0,
                   angle_range=(-5.0, 5.0), angle_step=1.0)
    for index, (row, col, height, width, angle) in enumerate(regions):
        strategy.add_control_point(
            f"cp_{index}", row, col,
            height=height, width=width, angle_deg=angle,
            angle_range=(-3.0, 3.0),
        )
    strategy.build_all_control_matchers()
    return strategy


# ---------------------------------------------------------------------------
# Region matching
# ---------------------------------------------------------------------------


class TestControlRegionMatching:
    def test_axis_aligned_region_self_matches_exactly(self):
        strategy = build_strategy(regions=[(200.0, 45.0, 60.0, 28.0, 0.0)])
        patch = strategy.template_image
        cp = strategy.control_points[0]

        result = cp.match(patch)

        assert result["valid"], result
        assert result["match_score"] == pytest.approx(1.0, abs=1e-3)
        assert result["matched_row"] == pytest.approx(cp.center_row, abs=0.1)
        assert result["matched_col"] == pytest.approx(cp.center_col, abs=0.1)

    @pytest.mark.parametrize("angle", [15.0, -20.0, 30.0])
    def test_rotated_region_self_match_stays_within_a_pixel(self, angle):
        strategy = build_strategy(regions=[(120.0, 130.0, 34.0, 90.0, angle)])
        cp = strategy.control_points[0]

        result = cp.match(strategy.template_image)

        assert result["valid"], result
        # A rotated region is resampled twice (crop + variant render), so it can
        # never score 1.0; the centre must still come back.
        assert result["match_score"] > 0.90
        assert abs(result["matched_row"] - cp.center_row) < 1.0
        assert abs(result["matched_col"] - cp.center_col) < 1.0

    def test_pose_grid_must_be_centred_on_the_region_angle(self):
        """A 0-degree grid must miss a region that is itself rotated.

        This is the failure mode that looks like success: the search finds a
        plausible correlation peak 80 px away at score 0.95.  Pinning it here
        stops someone "simplifying" the grid back to zero.
        """
        from measure.computation_types import Space
        from measure.template_search import SearchOptions, search_support

        strategy = build_strategy(regions=[(120.0, 130.0, 34.0, 90.0, 20.0)])
        cp = strategy.control_points[0]
        matcher = cp.matcher
        processed = matcher._preprocess(strategy.template_image)

        wrong_grid = SearchOptions(
            score_threshold=0.3, max_matches=1, coarse_fine=False,
            angle_min_rad=np.deg2rad(-3.0), angle_max_rad=np.deg2rad(3.0),
            angle_step_rad=np.deg2rad(0.5), fine_search_radius_px=120.0,
        )
        found = search_support(processed, matcher._support, wrong_grid,
                              image_space=Space("control_reference", "px"))
        assert found.valid and found.value.matches
        wrong_score = found.value.matches[0].score

        # The matcher's own grid is centred on the region's angle and finds it.
        assert cp.match(strategy.template_image)["match_score"] > 0.9
        # Measured: 0.46 for the zero-centred grid versus 0.94 for the correct
        # one.  A tolerant threshold keeps the test about the convention, not
        # about exact NCC values.
        assert wrong_score < 0.7, (
            "a 0-degree grid scored too well on a rotated region; the pose grid "
            "is probably not centred on the region's own angle"
        )

    def test_search_radius_is_a_local_window(self):
        strategy = build_strategy(
            regions=[(120.0, 130.0, 30.0, 60.0, 0.0)])
        cp = strategy.control_points[0]
        matcher = cp.matcher

        # radius 0 means "the whole patch"; a positive radius bounds the window
        # around the expected position.
        assert matcher._window_for(matcher._window_shape) == (0, 240, 0, 260)
        matcher._radius = 12.0
        r1, r2, c1, c2 = matcher._window_for(matcher._window_shape)
        assert (r1, r2, c1, c2) != (0, 240, 0, 260)
        assert r1 < cp.center_row < r2 and c1 < cp.center_col < c2
        # The window must still contain the region itself, or it could never match.
        assert (r2 - r1) >= cp.height and (c2 - c1) >= cp.width

        matcher._radius = 0.0
        assert cp.match(strategy.template_image)["valid"]

    def test_region_outside_the_template_names_itself(self):
        strategy = MultiPointAlignment()
        strategy.teach(make_texture(), center=BOX_CENTER, size=BOX_SIZE, angle_deg=0.0)

        # add_control_point builds eagerly once the template exists, so the
        # rejection happens there; the label must still identify the region.
        with pytest.raises(ValueError, match="cp_off"):
            strategy.add_control_point("cp_off", 239.0, 259.0,
                                       height=80.0, width=80.0)

    def test_constant_region_is_rejected(self):
        blank = np.full((600, 600), 128, np.uint8)
        strategy = MultiPointAlignment()
        strategy.teach(blank, center=BOX_CENTER, size=BOX_SIZE, angle_deg=0.0)

        with pytest.raises(ValueError, match="no usable texture"):
            strategy.add_control_point("cp_flat", 120.0, 130.0,
                                       height=40.0, width=40.0)

    def test_region_smaller_than_the_minimum_is_rejected(self):
        with pytest.raises(ValueError, match="minimum"):
            ControlPoint("cp_small", 10.0, 10.0, height=4.0, width=40.0)


# ---------------------------------------------------------------------------
# Serialization and compatibility
# ---------------------------------------------------------------------------


class TestControlPointSerialization:
    def test_legacy_point_dict_becomes_a_square_region(self):
        # Written by the previous build: a point plus one square side.
        legacy = {
            "label": "cp_0",
            "ref_row": 40.0,
            "ref_col": 45.0,
            "template_size": 40,
            "preprocessor_data": {"type": "raw"},
            "match_score_threshold": 0.5,
            "angle_range": [-15.0, 15.0],
        }

        cp = ControlPoint.from_dict(legacy)

        assert (cp.center_row, cp.center_col) == (40.0, 45.0)
        assert (cp.height, cp.width) == (40.0, 40.0)
        assert cp.angle_deg == 0.0
        assert cp.template_size == 40.0
        assert cp.angle_range == (-15.0, 15.0)

    def test_rectangle_round_trips(self):
        cp = ControlPoint(
            "cp_3", 12.5, 44.25, height=34.0, width=70.0, angle_deg=-18.0,
            match_score_threshold=0.62, angle_range=(-4.0, 4.0), angle_step=0.5,
            search_radius_px=25.0, use_subpixel=False,
            preprocessor_data={"type": "clahe", "clip_limit": 3.0,
                               "tile_grid_size": [8, 8]},
        )

        restored = ControlPoint.from_dict(cp.to_dict())

        assert (restored.center_row, restored.center_col) == (12.5, 44.25)
        assert (restored.height, restored.width) == (34.0, 70.0)
        assert restored.angle_deg == -18.0
        assert restored.match_score_threshold == pytest.approx(0.62)
        assert restored.angle_step == pytest.approx(0.5)
        assert restored.search_radius_px == pytest.approx(25.0)
        assert restored.use_subpixel is False
        assert restored.preprocessor_data["clip_limit"] == 3.0

    def test_legacy_keys_are_still_written(self):
        cp = ControlPoint("cp_0", 40.0, 45.0, height=34.0, width=70.0)
        data = cp.to_dict()
        # Old readers (project manager, scripts) only know these three.
        assert data["ref_row"] == 40.0
        assert data["ref_col"] == 45.0
        assert data["template_size"] == 70


# ---------------------------------------------------------------------------
# Coordinate frames
# ---------------------------------------------------------------------------


class TestFrames:
    def test_reference_box_round_trip(self):
        for center_row, center_col, angle in (
            (300.0, 300.0, 0.0),
            (239.421, 200.225, 20.0),
            (360.0, 250.0, -35.0),
        ):
            patch_row, patch_col, patch_angle = reference_box_to_patch(
                (center_row, center_col, 40.0, 70.0, 12.0 + angle),
                center=BOX_CENTER, size=BOX_SIZE, angle_deg=12.0,
            )
            back = patch_box_to_reference(
                (patch_row, patch_col, 40.0, 70.0, patch_angle),
                center=BOX_CENTER, size=BOX_SIZE, angle_deg=12.0,
            )
            assert back[0] == pytest.approx(center_row, abs=1e-6)
            assert back[1] == pytest.approx(center_col, abs=1e-6)
            assert back[2] == pytest.approx(12.0 + angle, abs=1e-6)

    def test_taught_box_centre_maps_to_the_patch_centre(self):
        row, col, angle = reference_box_to_patch(
            (BOX_CENTER[0], BOX_CENTER[1], 40.0, 70.0, 7.0),
            center=BOX_CENTER, size=BOX_SIZE, angle_deg=7.0,
        )
        assert row == pytest.approx(BOX_SIZE[0] / 2.0, abs=1e-6)
        assert col == pytest.approx(BOX_SIZE[1] / 2.0, abs=1e-6)
        assert angle == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Alignment behaviour
# ---------------------------------------------------------------------------


class TestAlignment:
    def test_refinement_normalises_a_scaled_part(self):
        """A 3 % larger part must be resampled back onto the taught frame.

        The rigid patch keeps the scale error, so the template no longer
        correlates with it; the refined patch does.  That is the whole point of
        the strategy, and it is measurable without inspecting internals.
        """
        reference = make_texture()
        scale = cv2.getRotationMatrix2D((BOX_CENTER[1], BOX_CENTER[0]), 0.0, 1.03)
        inspection = cv2.warpAffine(reference, scale, REF_SIZE,
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)

        multi = build_strategy(reference=reference)
        rigid = SingleBoxAlignment()
        rigid.teach(reference, center=BOX_CENTER, size=BOX_SIZE, angle_deg=0.0)

        multi_result = multi.align(inspection, BOX_CENTER[0], BOX_CENTER[1], 0.0)
        rigid_result = rigid.align(inspection, BOX_CENTER[0], BOX_CENTER[1], 0.0)

        assert multi_result.alignment_refined is True
        assert multi_result.alignment_fallback_reason is None
        taught = multi.template_image
        assert _ncc(multi_result.patch, taught) > 0.90
        assert _ncc(rigid_result.patch, taught) < 0.80

    def test_fallback_is_reported_when_regions_do_not_match(self):
        strategy = build_strategy()
        blank = np.full((600, 600), 128, np.uint8)

        result = strategy.align(blank, BOX_CENTER[0], BOX_CENTER[1], 0.0)

        assert result.alignment_refined is False
        assert result.alignment_fallback_reason
        # The rigid crop is still returned, so a measurement never crashes on a
        # frame whose refinement failed.
        assert result.patch.shape[:2] == (int(BOX_SIZE[0]), int(BOX_SIZE[1]))
        assert result.control_matches
        assert all(match is None for match in result.control_matches)

    def test_save_and_load_rebuilds_the_matchers(self, tmp_path):
        """A reloaded model must still refine.

        Regression: ``load()`` restored the region geometry but never rebuilt the
        matchers, so a saved multi-point model silently aligned rigidly forever
        while still reporting mode ``multi_point``.
        """
        from measure.multi_target_workflow import MultiTargetWorkflow

        workflow = MultiTargetWorkflow()
        strategy = MultiPointAlignment()
        workflow.alignment = strategy
        workflow.teach_template(make_texture(), center=BOX_CENTER, size=BOX_SIZE,
                                angle_deg=0.0, angle_range=(-5.0, 5.0))
        for index, (row, col, height, width, angle) in enumerate(REGIONS):
            strategy.add_control_point(f"cp_{index}", row, col, height=height,
                                       width=width, angle_deg=angle)
        strategy.build_all_control_matchers()

        workflow.save(str(tmp_path))
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        stored = manifest["alignment"]["roi_state"]["control_points"]
        assert len(stored) == len(REGIONS)
        assert stored[0]["height"] == pytest.approx(REGIONS[0][2])

        reloaded = MultiTargetWorkflow.load(str(tmp_path))

        assert reloaded.alignment.mode_name == "multi_point"
        loaded_regions = reloaded.alignment.control_points
        assert len(loaded_regions) == len(REGIONS)
        assert all(cp.matcher is not None for cp in loaded_regions)

        result = reloaded.alignment.align(make_texture(), BOX_CENTER[0],
                                          BOX_CENTER[1], 0.0)
        assert result.alignment_refined is True

    def test_workflow_measure_reports_the_refinement(self):
        from measure.multi_target_workflow import MultiTargetWorkflow

        reference = make_texture()
        inspection = cv2.warpAffine(
            reference,
            cv2.getRotationMatrix2D((BOX_CENTER[1], BOX_CENTER[0]), 0.0, 1.03),
            REF_SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        workflow = MultiTargetWorkflow()
        strategy = MultiPointAlignment()
        workflow.alignment = strategy
        workflow.teach_template(reference, center=BOX_CENTER, size=BOX_SIZE,
                                angle_deg=0.0, angle_range=(-5.0, 5.0))
        for index, (row, col, height, width, angle) in enumerate(REGIONS):
            strategy.add_control_point(f"cp_{index}", row, col, height=height,
                                       width=width, angle_deg=angle)
        strategy.build_all_control_matchers()

        targets = workflow.measure(inspection)

        assert targets
        assert targets[0].meta["alignment_refined"] is True
        assert targets[0].meta["alignment_fallback_reason"] is None


def _ncc(first: np.ndarray, second: np.ndarray) -> float:
    """Zero-mean normalised correlation, for patch-content comparisons."""
    a = np.asarray(first, np.float32)
    b = np.asarray(second, np.float32)
    if a.shape != b.shape:
        return -1.0
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    return float((a * b).mean())

# ---------------------------------------------------------------------------
# Inclusion masks ("ignore" brush)
# ---------------------------------------------------------------------------


class TestRegionMasks:
    def test_mask_excludes_a_changing_defect(self):
        """A masked-out glare/defect must stop influencing the correlation.

        The support deliberately straddles a stable feature and an area that
        changes between the reference and the inspection image — the situation the
        ignore brush exists for.  Measured: 0.55 without the mask, 1.00 with it.
        """
        reference = make_texture()
        inspection = reference.copy()
        # The right half of the support (rows 280..320, cols 360..420 in image
        # coordinates for a 240x260 box centred at 300,300) becomes noise.
        rng = np.random.default_rng(21)
        inspection[280:320, 360:420] = rng.integers(0, 255, (40, 60), dtype=np.uint8)
        inspection_patch = crop_and_straighten(inspection, BOX_CENTER, BOX_SIZE, 0.0)[0]

        mask = np.zeros((40, 120), bool)
        mask[:, :60] = True

        def build(with_mask):
            strategy = MultiPointAlignment()
            strategy.teach(reference, center=BOX_CENTER, size=BOX_SIZE, angle_deg=0.0)
            strategy.add_control_point(
                "cp_0", 120.0, 190.0, height=40.0, width=120.0,
                mask=mask if with_mask else None)
            strategy.build_all_control_matchers()
            return strategy.control_points[0]

        plain = build(False).match(inspection_patch)
        masked = build(True).match(inspection_patch)

        assert masked["valid"], masked
        assert masked["match_score"] > 0.95
        assert plain["match_score"] < 0.80
        assert abs(masked["matched_col"] - 190.0) < 0.5
        assert abs(masked["matched_row"] - 120.0) < 0.5

    def test_mask_survives_save_and_load(self, tmp_path):
        from measure.multi_target_workflow import MultiTargetWorkflow

        mask = np.zeros((40, 120), bool)
        mask[:, :60] = True

        workflow = MultiTargetWorkflow()
        strategy = MultiPointAlignment()
        workflow.alignment = strategy
        workflow.teach_template(make_texture(), center=BOX_CENTER, size=BOX_SIZE,
                                angle_deg=0.0, angle_range=(-5.0, 5.0))
        strategy.add_control_point("cp_0", 120.0, 190.0, height=40.0, width=120.0,
                                   mask=mask)
        strategy.build_all_control_matchers()
        workflow.save(str(tmp_path))

        manifest = json.loads((tmp_path / "manifest.json").read_text())
        stored = manifest["alignment"]["roi_state"]["control_points"][0]["mask"]
        assert stored["shape"] == [40, 120]

        reloaded = MultiTargetWorkflow.load(str(tmp_path))
        restored = reloaded.alignment.control_points[0].mask
        assert restored is not None
        assert np.array_equal(restored, mask)

    def test_mask_shape_must_match_the_region(self):
        with pytest.raises(ValueError, match="mask shape"):
            ControlPoint("cp_0", 10.0, 10.0, height=20.0, width=30.0,
                         mask=np.ones((10, 10), bool))

    def test_mask_that_keeps_nothing_is_rejected(self):
        with pytest.raises(ValueError, match="nothing left"):
            ControlPoint("cp_0", 10.0, 10.0, height=20.0, width=30.0,
                         mask=np.zeros((20, 30), bool))

    def test_all_masked_region_fails_to_build(self):
        strategy = MultiPointAlignment()
        strategy.teach(make_texture(), center=BOX_CENTER, size=BOX_SIZE, angle_deg=0.0)
        mask = np.zeros((30, 40), bool)
        mask[0, 0] = True  # above the "nothing left" threshold? no: 1/1200 < 2 %
        with pytest.raises(ValueError):
            strategy.add_control_point("cp_0", 120.0, 130.0, height=30.0, width=40.0,
                                       mask=mask)
