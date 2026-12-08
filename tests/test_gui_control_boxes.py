"""GUI side of rectangular control regions.

The canvas only knows the reference image, the engine only knows the straightened
patch, and the panel shows what the model stores.  These tests pin the boundary:
legacy point lists become square regions, hit-testing respects a rotated region
rather than its bounding box, and the dialog turns free-form preprocessor text
into the dict the engine consumes.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

_tk = pytest.importorskip("tkinter")

from measure_gui.dialogs import build_control_preprocessor_data


def _display_available() -> bool:
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return False
    try:
        root = _tk.Tk()
    except Exception:
        return False
    root.destroy()
    return True


gui_only = pytest.mark.skipif(not _display_available(),
                              reason="requires an X/Wayland display")


@pytest.fixture
def root():
    from tkinter import ttk

    ttk.Style().theme_use("default")
    widget_root = _tk.Tk()
    widget_root.withdraw()
    try:
        yield widget_root
    finally:
        widget_root.destroy()


# ---------------------------------------------------------------------------
# Preprocessor configuration (pure)
# ---------------------------------------------------------------------------


class TestPreprocessorData:
    def test_defaults_come_from_the_registry(self):
        data = build_control_preprocessor_data("clahe")
        assert data["type"] == "clahe"
        assert data["clip_limit"] == pytest.approx(2.0)
        assert data["tile_grid_size"] == [8, 8]

    def test_overrides_are_parsed(self):
        data = build_control_preprocessor_data("clahe", "clip_limit=3.5; tile=6")
        assert data["clip_limit"] == pytest.approx(3.5)
        assert data["tile_grid_size"] == [6, 6]

    def test_unknown_key_is_rejected(self):
        with pytest.raises(ValueError, match="没有参数"):
            build_control_preprocessor_data("canny", "nope=1")

    def test_malformed_pair_is_rejected(self):
        with pytest.raises(ValueError, match="缺少"):
            build_control_preprocessor_data("raw", "oops")

    def test_unknown_type_is_rejected(self):
        with pytest.raises(ValueError, match="未知的预处理类型"):
            build_control_preprocessor_data("sharpen")


# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------


@gui_only
class TestCanvasControlBoxes:
    def test_boxes_round_trip_and_normalise(self, root):
        from measure_gui.image_canvas import ImageCanvas

        canvas = ImageCanvas(root, width=200, height=200)
        canvas.load_image(np.zeros((100, 100, 3), np.uint8))

        # A legacy point + side is still accepted and becomes a square region.
        canvas.set_control_boxes([
            {"ref_row": 20.0, "ref_col": 30.0, "template_size": 40.0},
            {"center_row": 60.0, "center_col": 70.0, "height": 12.0,
             "width": 34.0, "angle_deg": 15.0},
        ])

        boxes = canvas.get_control_boxes()
        # Geometry is normalised; the legacy keys are carried along untouched so a
        # mask payload or matching parameter in the same mapping survives a canvas
        # round trip.
        assert (boxes[0]["center_row"], boxes[0]["center_col"]) == (20.0, 30.0)
        assert (boxes[0]["height"], boxes[0]["width"]) == (40.0, 40.0)
        assert boxes[0]["angle_deg"] == 0.0
        assert boxes[0]["template_size"] == 40.0
        assert boxes[1]["height"] == 12.0
        assert boxes[1]["width"] == 34.0

    def test_add_and_remove_report_changes(self, root):
        from measure_gui.image_canvas import ImageCanvas

        canvas = ImageCanvas(root, width=200, height=200)
        canvas.load_image(np.zeros((100, 100, 3), np.uint8))
        seen = []
        canvas.on_control_boxes_changed = lambda boxes: seen.append(len(boxes))

        canvas.add_control_box({"center_row": 50.0, "center_col": 50.0,
                                "height": 20.0, "width": 20.0})
        assert len(canvas.get_control_boxes()) == 1
        assert canvas.remove_control_box(0) is True
        assert canvas.get_control_boxes() == []
        assert seen == [1, 0]

    def test_hit_test_respects_the_rotated_footprint(self, root):
        from measure_gui.image_canvas import ImageCanvas

        canvas = ImageCanvas(root, width=400, height=400)
        canvas.load_image(np.zeros((200, 200, 3), np.uint8))
        canvas.set_control_boxes([{
            "center_row": 100.0, "center_col": 100.0,
            "height": 20.0, "width": 120.0, "angle_deg": 90.0,
        }])
        canvas.set_view_state({"zoom": 1.0, "offset_x": 0.0, "offset_y": 0.0})

        # A 120 px wide region rotated by 90 degrees occupies a tall footprint:
        # 40 px above the centre is inside it, 40 px to the side is not.
        assert canvas._hit_test_control_box(100.0, 60.0) == 0
        assert canvas._hit_test_control_box(140.0, 100.0) == -1

    def test_uncommitted_draft_is_not_stored(self, root):
        from measure_gui.image_canvas import ImageCanvas

        canvas = ImageCanvas(root, width=200, height=200)
        canvas.load_image(np.zeros((100, 100, 3), np.uint8))

        class _Event:
            x = 10
            y = 10

        canvas._cb_draft = {"center_row": 10.0, "center_col": 10.0,
                            "height": 2.0, "width": 2.0, "angle_deg": 0.0,
                            "_anchor_row": 9.0, "_anchor_col": 9.0}
        canvas._drag_what = "cb_draw"
        canvas._on_mouse_up(_Event())

        # Below the minimum size the drag was a stray click, not a region.
        assert canvas.get_control_boxes() == []


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------


@gui_only
class TestControlBoxPanel:
    def test_rows_render_the_model_values(self, root):
        from measure_gui.tool_panel import ToolPanel

        panel = ToolPanel(root)
        panel.set_control_boxes([
            {"center_row": 40.0, "center_col": 45.0, "height": 34.0,
             "width": 70.0, "angle_deg": 15.0, "match_score_threshold": 0.6,
             "preprocessor_data": {"type": "clahe", "clip_limit": 2.0,
                                   "tile_grid_size": [8, 8]}},
            {"center_row": 200.0, "center_col": 215.0, "height": 34.0,
             "width": 70.0, "angle_deg": -20.0},
        ])

        rows = panel._control_tree.get_children()
        assert len(rows) == 2
        first = panel._control_tree.item(rows[0], "values")
        assert first[1] == "40,45"
        assert first[2] == "34×70"
        assert first[3] == "15°"
        assert first[5] == "clahe"

    def test_form_is_visible_only_for_multi_point(self, root):
        from measure_gui.tool_panel import ToolPanel

        panel = ToolPanel(root)

        panel.set_alignment_mode("single_box")
        panel.set_alignment_form()
        assert not panel._control_form.winfo_manager()

        panel.set_alignment_mode("multi_point")
        panel.set_alignment_form()
        assert panel._control_form.winfo_manager() == "pack"

# ---------------------------------------------------------------------------
# Teaching flow
# ---------------------------------------------------------------------------


def _texture(size=400, seed=5):
    import cv2

    rng = np.random.default_rng(seed)
    img = np.full((size, size), 45, np.uint8)
    for _ in range(60):
        cv2.circle(img, (int(rng.integers(20, size - 20)), int(rng.integers(20, size - 20))),
                   int(rng.integers(3, 10)), int(rng.integers(120, 255)), -1)
    for _ in range(40):
        cv2.line(img, tuple(int(v) for v in rng.integers(15, size - 15, 2)),
                 tuple(int(v) for v in rng.integers(15, size - 15, 2)),
                 int(rng.integers(80, 220)), 2)
    return img


@gui_only
class TestMultiPointTeachingFlow:
    """The end-to-end path an operator walks: ROI -> regions -> template."""

    def _app(self, root, monkeypatch):
        import tkinter.messagebox as mb

        # The teaching path reports through message boxes; a real one needs a
        # live default root and would block a headless run.
        self.popups: list = []
        monkeypatch.setattr(mb, "showwarning", lambda *a, **k: self.popups.append(("warn", a)))
        monkeypatch.setattr(mb, "showerror", lambda *a, **k: self.popups.append(("err", a)))
        monkeypatch.setattr(mb, "showinfo", lambda *a, **k: self.popups.append(("info", a)))

        from measure_gui.app import MeasureApp

        app = MeasureApp(root)
        app._reference_image = _texture()
        app._ref_canvas.load_image(app._reference_image)
        app.tool_panel.set_alignment_mode("multi_point")
        app.tool_panel.set_alignment_form()
        app._on_alignment_mode_changed("多点仿射")
        return app

    def test_confirming_the_roi_starts_region_drawing(self, root, monkeypatch):
        from measure_gui.image_canvas import CanvasMode

        app = self._app(root, monkeypatch)
        app._ref_canvas.set_roi((200.0, 200.0), (160.0, 180.0), 0.0)

        app._on_roi_confirmed(200.0, 200.0, 160.0, 180.0, 0.0)

        # Regression: confirm_roi used to force BROWSE right after this callback,
        # so the canvas panned instead of accepting regions.
        assert app._ref_canvas.get_mode() == CanvasMode.DRAW_CONTROL_BOXES

    def test_regions_reach_the_model_and_refine(self, root, monkeypatch):
        import cv2

        app = self._app(root, monkeypatch)
        app._ref_canvas.set_roi((200.0, 200.0), (180.0, 160.0), 0.0)
        app._on_roi_confirmed(200.0, 200.0, 180.0, 160.0, 0.0)

        app._ref_canvas.set_control_boxes([
            {"center_row": 150.0, "center_col": 150.0, "height": 30.0, "width": 50.0},
            {"center_row": 150.0, "center_col": 250.0, "height": 30.0, "width": 50.0},
            {"center_row": 250.0, "center_col": 150.0, "height": 40.0, "width": 26.0},
            {"center_row": 250.0, "center_col": 250.0, "height": 30.0, "width": 50.0},
        ])
        assert len(app._control_boxes) == 4
        assert len(app.tool_panel._control_tree.get_children()) == 4

        app._create_template_from_roi(200.0, 200.0, 180.0, 160.0, 0.0,
                                      control_boxes=app._control_boxes)

        regions = app._workflow.alignment.control_points
        assert app._workflow.alignment.mode_name == "multi_point"
        assert len(regions) == 4
        assert all(cp.matcher is not None for cp in regions)
        # The panel stores patch coordinates, like the model.
        assert all(0 <= cp.center_row <= 180 for cp in regions)

        scaled = cv2.warpAffine(
            app._reference_image,
            cv2.getRotationMatrix2D((200, 200), 0.0, 1.03),
            (400, 400), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        targets = app._workflow.measure(scaled)
        assert targets
        assert targets[0].meta["alignment_refined"] is True

# ---------------------------------------------------------------------------
# Region masks
# ---------------------------------------------------------------------------


@gui_only
class TestRegionMaskDialog:
    def test_painting_excludes_pixels(self, root):
        from measure_gui.dialogs import RegionMaskDialog

        crop = np.full((40, 60), 128, np.uint8)
        dialog = RegionMaskDialog(root, crop)
        try:
            dialog._scale = 1.0
            dialog._brush.set(4)
            dialog._paint_at(10, 10, False)
            dialog._on_ok()
            result = dialog.result
        finally:
            if dialog.winfo_exists():
                dialog.destroy()

        assert result is not None
        assert result.shape == (40, 60)
        assert result[10, 10] == False  # noqa: E712 - numpy bool
        assert result[30, 50] == True   # noqa: E712

    def test_clearing_everything_reports_no_mask(self, root):
        from measure_gui.dialogs import RegionMaskDialog

        crop = np.full((10, 10), 128, np.uint8)
        dialog = RegionMaskDialog(root, crop)
        try:
            dialog._on_ok()
            result = dialog.result
        finally:
            if dialog.winfo_exists():
                dialog.destroy()

        # All pixels kept -> "no mask" rather than 100 full booleans.
        assert result is None

    def test_cancel_is_not_confused_with_an_empty_mask(self, root):
        from measure_gui.dialogs import RegionMaskDialog

        crop = np.full((10, 10), 128, np.uint8)
        dialog = RegionMaskDialog(root, crop)
        try:
            dialog._on_cancel()
            accepted = dialog.accepted
        finally:
            if dialog.winfo_exists():
                dialog.destroy()

        assert accepted is False


@gui_only
class TestMaskTeachingFlow:
    def test_mask_from_the_box_reaches_the_model(self, root, monkeypatch):
        import tkinter.messagebox as mb

        from measure.alignment import encode_region_mask
        from measure_gui.app import MeasureApp

        monkeypatch.setattr(mb, "showwarning", lambda *a, **k: None)
        monkeypatch.setattr(mb, "showerror", lambda *a, **k: None)
        monkeypatch.setattr(mb, "showinfo", lambda *a, **k: None)

        app = MeasureApp(root)
        app._reference_image = _texture()
        app._ref_canvas.load_image(app._reference_image)
        app.tool_panel.set_alignment_mode("multi_point")
        app.tool_panel.set_alignment_form()
        app._on_alignment_mode_changed("多点仿射")
        app._ref_canvas.set_roi((200.0, 200.0), (180.0, 160.0), 0.0)

        region = {"center_row": 150.0, "center_col": 150.0,
                  "height": 30.0, "width": 50.0}
        mask = np.ones((30, 50), bool)
        mask[:, :25] = False
        app._ref_canvas.set_control_boxes([
            dict(region, mask=encode_region_mask(mask)),
            {"center_row": 150.0, "center_col": 250.0, "height": 30.0, "width": 50.0},
            {"center_row": 250.0, "center_col": 150.0, "height": 30.0, "width": 50.0},
            {"center_row": 250.0, "center_col": 250.0, "height": 30.0, "width": 50.0},
        ])
        app._create_template_from_roi(200.0, 200.0, 180.0, 160.0, 0.0,
                                      control_boxes=app._control_boxes)

        regions = app._workflow.alignment.control_points
        assert regions[0].mask is not None
        assert np.array_equal(regions[0].mask, mask)
        assert regions[1].mask is None
        assert regions[0].matcher is not None
        assert app._workflow.measure(app._reference_image)

@gui_only
class TestControlRegionFailureRollback:
    def test_failed_region_build_keeps_the_previous_mode(self, root, monkeypatch):
        """A region outside the patch must not leave the model untaught.

        The old failure path replaced the strategy with a brand-new
        ``SingleBoxAlignment`` that had never been taught: the workflow then held
        no template, the next save wrote ``alignment.mode = single_box`` with an
        empty model, and the combobox still claimed multi-point.
        """
        import tkinter.messagebox as mb

        from measure_gui.app import MeasureApp

        popups: list = []
        monkeypatch.setattr(mb, "showwarning", lambda *a, **k: popups.append("warn"))
        monkeypatch.setattr(mb, "showerror", lambda *a, **k: popups.append("error"))
        monkeypatch.setattr(mb, "showinfo", lambda *a, **k: popups.append("info"))

        app = MeasureApp(root)
        app._reference_image = _texture()
        app._ref_canvas.load_image(app._reference_image)
        app.tool_panel.set_alignment_mode("single_box")
        app.tool_panel.set_alignment_form()
        app._ref_canvas.set_roi((200.0, 200.0), (180.0, 160.0), 0.0)

        # Teach a valid single-box model first: that is the state to fall back to.
        app._create_template_from_roi(200.0, 200.0, 180.0, 160.0, 0.0)
        taught = app._workflow._alignment
        assert taught.mode_name == "single_box"
        assert taught.template_point is not None

        app.tool_panel.set_alignment_mode("multi_point")
        app.tool_panel.set_alignment_form()
        # Three regions, one of them far outside the 180x160 patch after conversion
        # (reference (20, 20) maps to patch (-90, -80)).
        app._ref_canvas.set_control_boxes([
            {"center_row": 150.0, "center_col": 150.0, "height": 30.0, "width": 50.0},
            {"center_row": 150.0, "center_col": 250.0, "height": 30.0, "width": 50.0},
            {"center_row": 20.0, "center_col": 20.0, "height": 30.0, "width": 50.0},
        ])
        app._create_template_from_roi(200.0, 200.0, 180.0, 160.0, 0.0,
                                      control_boxes=app._control_boxes)

        assert "error" in popups
        # The workflow still holds the taught single-box model...
        assert app._workflow.alignment is taught
        assert app._workflow.alignment.mode_name == "single_box"
        assert app._workflow.alignment.template_point is not None
        # ...and the combobox now agrees with it instead of claiming multi-point.
        assert app.tool_panel.get_alignment_mode() == "single_box"
