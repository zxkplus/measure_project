"""The composed-measurement panel must offer exactly the registry's composed types.

Two defects motivated this file:

* the GUI had no entry for ``TwoPointsLine`` at all, although the engine, v1 and
  the v2 converter all supported it -- so a shipped capability was unreachable;
* every dependency picker listed *every* label, so a ``FitLine`` could be wired
  into a ``point`` slot and only blew up at run time inside the engine's per-tool
  exception handler.

Both are structural, so they are tested without opening a dialog: the candidate
filter is a pure function and the panel's type list is checked against the single
registry in ``measure.object_specs``.
"""

from __future__ import annotations

import os

import pytest

from measure.object_specs import (
    OBJECT_SPECS,
    accepts_result_type,
    composed_types,
    get_spec,
)
from measure_gui.tool_panel import COMPOSED_ORDER, COMPOSED_TITLES, composable_candidates

_tk = pytest.importorskip("tkinter")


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


class TestPanelOffersEveryComposedType:
    def test_no_registered_composed_type_is_missing_from_the_panel(self):
        assert set(COMPOSED_ORDER) == set(composed_types())

    def test_every_offered_type_has_a_button_label_and_a_dialog_title(self):
        for object_type in COMPOSED_ORDER:
            titles = COMPOSED_TITLES[object_type]
            assert titles["button"] and titles["dialog"], object_type
            spec = get_spec(object_type)
            assert spec.is_composed and len(spec.deps) == 2

    @gui_only
    def test_buttons_are_rendered_in_the_declared_order(self):
        from measure_gui.tool_panel import ToolPanel

        root = _tk.Tk()
        root.withdraw()
        try:
            panel = ToolPanel(root)
            panel.pack()
            root.update()
            texts = []

            def walk(widget):
                for child in widget.winfo_children():
                    try:
                        text = child.cget("text")
                    except Exception:
                        text = ""
                    if text:
                        texts.append(text)
                    walk(child)

            walk(panel)
            buttons = [t for t in texts if t.startswith("＋")]
            assert buttons == ["＋" + COMPOSED_TITLES[t]["button"]
                               for t in COMPOSED_ORDER]
        finally:
            root.destroy()


class TestDependencyCandidatesAreTypeChecked:
    ENTRIES = [
        ("edge", "EdgePoint"),
        ("pair", "EdgePair"),
        ("fitted", "FitLine"),
        ("seg", "TwoPointsLine"),
        ("circle", "FitCircle"),
        ("gap", "TwoPointsDistance"),
    ]

    def _slots(self, object_type):
        return composable_candidates(self.ENTRIES, list(get_spec(object_type).deps))

    def test_point_slots_accept_points_edge_pair_endpoints_and_circle_centres(self):
        first, second = self._slots("TwoPointsDistance")
        assert first == ["edge", "pair_A", "pair_B", "circle"]
        assert second == first

    def test_line_slots_accept_only_line_producers(self):
        first, second = self._slots("TwoLinesDistance")
        assert first == ["fitted", "seg"]
        assert second == first

    def test_the_bare_edge_pair_label_is_never_offered_as_a_point(self):
        """An EdgePair publishes only ``_A``/``_B``; its own label is not a point."""
        for object_type in ("TwoPointsLine", "TwoPointsDistance", "PointCircleDistance"):
            for slot in self._slots(object_type):
                assert "pair" not in slot

    def test_mixed_slots_are_filtered_independently(self):
        point_slot, line_slot = self._slots("PointLineDistance")
        assert set(point_slot).isdisjoint(line_slot)
        assert line_slot == ["fitted", "seg"]

    def test_a_slot_without_a_compatible_tool_is_empty_rather_than_wrong(self):
        slots = composable_candidates([("fitted", "FitLine")],
                                      list(get_spec("TwoPointsDistance").deps))
        assert slots == [[], []]

    def test_unknown_and_composed_object_types_are_handled(self):
        entries = [("mystery", "NotARealType"), ("seg", "TwoPointsLine"),
                   ("other", "TwoLinesDistance")]
        slots = composable_candidates(entries, list(get_spec("TwoLinesDistance").deps))
        # A distance result can never feed a line slot; the unknown type is skipped.
        assert slots == [["seg"], ["seg"]]

    def test_segment_inputs_are_lines_not_distances(self):
        assert accepts_result_type("line", "line")
        assert not accepts_result_type("line", "distance")
        assert "TwoLinesDistance" in OBJECT_SPECS


class TestAddComposedFlow:
    """The button -> candidate filter -> callback chain, without a modal dialog."""

    @gui_only
    def test_chosen_labels_reach_the_add_callback(self, monkeypatch):
        from measure_gui.tool_panel import ToolPanel

        root = _tk.Tk()
        root.withdraw()
        try:
            panel = ToolPanel(root)
            panel.pack()
            root.update()
            panel.set_template_created(True)
            panel.add_tool_to_list("edge", "EdgePoint")
            panel.add_tool_to_list("seg", "TwoPointsLine")

            seen = {}

            def fake_ask(parent, params=None, **kwargs):
                seen.update(kwargs)
                return {"line_a_label": "seg", "line_b_label": "seg"}

            monkeypatch.setattr(
                "measure_gui.tool_panel.ComposedMeasureDialog.ask",
                staticmethod(fake_ask))
            captured = {}

            def on_add(obj_type, label, params):
                captured.update(obj_type=obj_type, label=label, params=params)

            panel.on_add_composed = on_add
            panel._add_composed("TwoLinesDistance", "线段平均距离")

            assert seen["param_keys"] == ["line_a_label", "line_b_label"]
            assert seen["input_labels"] == [["seg"], ["seg"]]
            assert captured["obj_type"] == "TwoLinesDistance"
            assert captured["label"].startswith("TwoLinesDistance_")
            assert captured["params"] == {"line_a_label": "seg",
                                          "line_b_label": "seg"}
        finally:
            root.destroy()

    @gui_only
    def test_a_slot_without_candidates_warns_instead_of_opening_the_dialog(
        self, monkeypatch,
    ):
        from measure_gui.tool_panel import ToolPanel

        root = _tk.Tk()
        root.withdraw()
        try:
            panel = ToolPanel(root)
            panel.pack()
            root.update()
            panel.set_template_created(True)
            panel.add_tool_to_list("edge", "EdgePoint")

            warnings = []
            monkeypatch.setattr(
                "measure_gui.tool_panel.messagebox.showwarning",
                lambda title, message, **kw: warnings.append(message))
            opened = []
            monkeypatch.setattr(
                "measure_gui.tool_panel.ComposedMeasureDialog.ask",
                staticmethod(lambda *a, **k: opened.append(True)))
            panel._add_composed("TwoLinesDistance", "线段平均距离")

            assert opened == []
            assert warnings and "线段" in warnings[0]
        finally:
            root.destroy()


class TestComposedDialogRejectsDuplicateInputs:
    """Both slots defaulting to one result caused a real invalid model."""

    @gui_only
    def test_fresh_dialog_preselects_distinct_results(self):
        from measure_gui.dialogs import ComposedMeasureDialog

        root = _tk.Tk()
        root.withdraw()
        try:
            dlg = ComposedMeasureDialog(
                root, title="两点构造线段",
                input_labels=[["tmpl_1", "tmpl_2"], ["tmpl_1", "tmpl_2"]],
                param_keys=["point_a_label", "point_b_label"],
            )
            root.update()
            assert dlg._vars["point_a_label"].get() == "tmpl_1"
            assert dlg._vars["point_b_label"].get() == "tmpl_2"
            dlg.destroy()
        finally:
            root.destroy()

    @gui_only
    def test_duplicate_labels_are_refused_with_an_explanation(self, monkeypatch):
        from measure_gui.dialogs import ComposedMeasureDialog

        root = _tk.Tk()
        root.withdraw()
        try:
            dlg = ComposedMeasureDialog(
                root, title="两点构造线段",
                input_labels=[["tmpl_1", "tmpl_2"], ["tmpl_1", "tmpl_2"]],
                param_keys=["point_a_label", "point_b_label"],
                # Edit mode prefills exactly what the broken model stored.
                params={"point_a_label": "tmpl_1", "point_b_label": "tmpl_1"},
            )
            root.update()
            warnings = []
            monkeypatch.setattr(
                "measure_gui.dialogs.messagebox.showwarning",
                lambda title, message, **kw: warnings.append(message))

            dlg._on_ok()

            assert dlg.result is None, "the dialog must stay open"
            assert warnings and "不同的测量结果" in warnings[0]
            dlg.destroy()
        finally:
            root.destroy()

    @gui_only
    def test_distinct_labels_are_accepted(self):
        from measure_gui.dialogs import ComposedMeasureDialog

        root = _tk.Tk()
        root.withdraw()
        try:
            dlg = ComposedMeasureDialog(
                root, title="两点构造线段",
                input_labels=[["tmpl_1", "tmpl_2"], ["tmpl_1", "tmpl_2"]],
                param_keys=["point_a_label", "point_b_label"],
            )
            root.update()
            dlg._on_ok()
            assert dlg.result == {"point_a_label": "tmpl_1",
                                  "point_b_label": "tmpl_2"}
        finally:
            root.destroy()
