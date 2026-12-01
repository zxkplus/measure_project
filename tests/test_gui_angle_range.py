"""The alignment rotation range is an integer text box, not a dropdown.

A fixed list of "+/-15/30/45/60/90/180 deg" forced the operator to accept one of
six values, and the widget stored the *string* "+/-30 deg", so four call sites
each re-parsed it. The widget now holds the half-range as digits only, restricted
to 0..180.
"""

from __future__ import annotations

import os

import pytest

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


class TestNormalize:
    """Pure conversion rules; no window needed."""

    def test_integers_pass_through(self):
        from measure_gui.tool_panel import ToolPanel

        assert ToolPanel.normalize_angle_range_half(30) == 30
        assert ToolPanel.normalize_angle_range_half("7") == 7

    def test_halves_round_up_instead_of_to_even(self):
        """22.5 -> 23, not 22: an operator expects "nearest", not banker's rounding."""
        from measure_gui.tool_panel import ToolPanel

        assert ToolPanel.normalize_angle_range_half(22.5) == 23
        assert ToolPanel.normalize_angle_range_half(7.5) == 8

    def test_clamped_to_the_supported_interval(self):
        from measure_gui.tool_panel import ToolPanel

        assert ToolPanel.normalize_angle_range_half(-5) == 0
        assert ToolPanel.normalize_angle_range_half(999) == 180
        assert ToolPanel.normalize_angle_range_half(180) == 180
        assert ToolPanel.normalize_angle_range_half(0) == 0

    @pytest.mark.parametrize("bad", ["abc", "", None, float("nan"), float("inf")])
    def test_unreadable_values_fall_back(self, bad):
        from measure_gui.tool_panel import ToolPanel

        assert ToolPanel.normalize_angle_range_half(bad, 30) == 30


@gui_only
class TestAngleRangeWidget:
    @pytest.fixture()
    def panel(self):
        from measure_gui.tool_panel import ToolPanel

        root = _tk.Tk()
        root.withdraw()
        widget = ToolPanel(root)
        widget.pack()
        root.update()
        yield widget
        root.destroy()

    def test_default_is_thirty_and_shows_digits_only(self, panel):
        assert panel.angle_range_half() == 30
        assert panel._angle_var.get() == "30"

    @pytest.mark.parametrize("proposed,accepted", [
        ("", True), ("0", True), ("30", True), ("180", True),
        ("181", False), ("18a", False), ("-3", False), ("3.5", False),
    ])
    def test_keyboard_filter(self, panel, proposed, accepted):
        """Letters, signs, decimals and >180 never reach the variable."""
        assert panel._validate_angle_text(proposed) is accepted

    def test_commit_reports_an_integer(self, panel):
        seen = []
        panel.on_angle_range_changed = seen.append
        panel._angle_var.set("45")
        panel._commit_angle_range()
        assert seen == [45]
        assert panel.angle_range_half() == 45

    def test_empty_box_reverts_instead_of_teaching_zero(self, panel):
        seen = []
        panel.on_angle_range_changed = seen.append
        panel._angle_var.set("40")
        panel._commit_angle_range()
        panel._angle_var.set("")
        panel._commit_angle_range()
        assert panel._angle_var.get() == "40"
        assert panel.angle_range_half() == 40
        assert seen == [40, 40]

    def test_leading_zeros_are_normalized(self, panel):
        panel._angle_var.set("007")
        panel._commit_angle_range()
        assert panel._angle_var.get() == "7"

    def test_restore_does_not_notify_the_app(self, panel):
        seen = []
        panel.on_angle_range_changed = seen.append
        panel.set_angle_range_half(22.5)
        assert panel._angle_var.get() == "23"
        assert seen == []

    def test_reading_the_box_wins_over_a_stale_commit(self, panel):
        """A teach before <FocusOut> must not use the previous range."""
        panel.set_angle_range_half(30)
        panel._angle_var.set("5")          # typed, not yet committed
        assert panel.angle_range_half() == 5

    def test_garbage_in_the_variable_falls_back_to_the_last_commit(self, panel):
        panel.set_angle_range_half(60)
        panel._angle_var.set("abc")
        assert panel.angle_range_half() == 60
