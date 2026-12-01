"""Tests for MeasureProject SDK."""

from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pytest

from measure_api.project import (
    PHASE_CREATED,
    PHASE_HAS_COMPOSED,
    PHASE_HAS_MEASUREMENTS,
    PHASE_MEASURED,
    PHASE_REF_LOADED,
    PHASE_TEMPLATE_READY,
    MeasureProject,
)


# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def proj(temp_dir):
    """Create a MeasureProject with a temp dir."""
    return MeasureProject(temp_dir)


@pytest.fixture
def ref_path(temp_dir):
    """Create a small synthetic reference image."""
    img = np.zeros((200, 200), dtype=np.uint8) + 100
    cv2.circle(img, (100, 100), 60, 200, -1)
    path = os.path.join(temp_dir, "ref.png")
    cv2.imwrite(path, img)
    return path


@pytest.fixture
def insp_path(temp_dir):
    """Create a small synthetic inspection image."""
    img = np.zeros((200, 200), dtype=np.uint8) + 100
    cv2.circle(img, (100, 100), 60, 200, -1)
    cv2.circle(img, (100, 100), 40, 50, -1)
    path = os.path.join(temp_dir, "insp.png")
    cv2.imwrite(path, img)
    return path


@pytest.fixture
def ready_project(proj, ref_path):
    """A project ready for measurements (template set, 2 circles)."""
    proj.load_reference(ref_path)
    proj.set_template(
        center=(100, 100),
        size=(160, 160),
        angle_deg=0,
        preprocessor="raw",
    )
    return proj


# ===========================================================================
# Phase transitions
# ===========================================================================


def test_initial_phase(proj):
    assert proj.phase == _phase_label(PHASE_CREATED)


def test_phase_ref_loaded(proj, ref_path):
    proj.load_reference(ref_path)
    assert proj.phase == _phase_label(PHASE_REF_LOADED)


def test_phase_template_ready(proj, ref_path):
    proj.load_reference(ref_path)
    proj.set_template(center=(100, 100), size=(160, 160), angle_deg=0)
    assert proj.phase == _phase_label(PHASE_TEMPLATE_READY)
    assert proj.has_template
    assert proj.template_shape == (160, 160)


def test_phase_has_measurements(ready_project):
    r = ready_project.add_measurement(
        "FitCircle", "c1",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    assert r["valid"] is not None  # may be valid or not depending on image content
    assert ready_project.phase == _phase_label(PHASE_HAS_MEASUREMENTS)


def test_phase_has_composed(ready_project):
    c1 = ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    c2 = ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40, "measure_length1": 20, "measure_length2": 10,
    })
    comp = ready_project.add_composed(
        "PointCircleDistance", "wall",
        {"point_label": "c1", "circle_label": "c2"},
    )
    assert ready_project.phase == _phase_label(PHASE_HAS_COMPOSED)


# ===========================================================================
# CRUD
# ===========================================================================


def test_add_measurement(ready_project):
    r = ready_project.add_measurement(
        "FitCircle", "c1",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    assert "label" in r
    assert "valid" in r
    assert "object_type" in r


def test_add_duplicate_label(ready_project):
    ready_project.add_measurement(
        "FitCircle", "c1",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    with pytest.raises(ValueError, match="Duplicate"):
        ready_project.add_measurement(
            "FitCircle", "c1",
            {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
        )


def test_update_measurement(ready_project):
    ready_project.add_measurement(
        "FitCircle", "c1",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    r = ready_project.update_measurement("c1", {"threshold": 15.0})
    assert "valid" in r


def test_get_measurement(ready_project):
    ready_project.add_measurement(
        "FitCircle", "c1",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    m = ready_project.get_measurement("c1")
    assert m["label"] == "c1"
    assert m["object_type"] == "FitCircle"
    assert "params" in m


def test_get_measurement_not_found(ready_project):
    with pytest.raises(ValueError, match="not found"):
        ready_project.get_measurement("nonexistent")


def test_list_measurements(ready_project):
    ready_project.add_measurement(
        "FitCircle", "c1",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    lst = ready_project.list_measurements()
    assert len(lst["measurements"]) == 1
    assert len(lst["composed"]) == 0


def test_remove_measurement(ready_project):
    ready_project.add_measurement(
        "FitCircle", "c1",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    r = ready_project.remove_measurement("c1")
    assert r["status"] == "deleted"
    lst = ready_project.list_measurements()
    assert len(lst["measurements"]) == 0


def test_test_measurement(ready_project):
    """Test without saving."""
    r = ready_project.test_measurement(
        "FitCircle", "test_circle",
        {"center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10},
    )
    assert "valid" in r
    # Should NOT be in the project
    lst = ready_project.list_measurements()
    assert len(lst["measurements"]) == 0


# ===========================================================================
# Composed measurements
# ===========================================================================


def test_add_composed(ready_project):
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40, "measure_length1": 20, "measure_length2": 10,
    })
    r = ready_project.add_composed(
        "PointCircleDistance", "wall",
        {"point_label": "c1", "circle_label": "c2"},
    )
    assert "valid" in r
    assert "dependencies" in r


def test_add_composed_missing_dep(ready_project):
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    with pytest.raises(ValueError, match="not found"):
        ready_project.add_composed(
            "TwoPointsDistance", "gap",
            {"point_a_label": "nonexistent", "point_b_label": "c2"},
        )


def test_remove_composed(ready_project):
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40, "measure_length1": 20, "measure_length2": 10,
    })
    ready_project.add_composed(
        "PointCircleDistance", "wall",
        {"point_label": "c1", "circle_label": "c2"},
    )
    r = ready_project.remove_composed("wall")
    assert r["status"] == "deleted"


# ===========================================================================
# Cascade delete
# ===========================================================================


def test_cascade_delete(ready_project):
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40, "measure_length1": 20, "measure_length2": 10,
    })
    ready_project.add_composed(
        "PointCircleDistance", "wall",
        {"point_label": "c1", "circle_label": "c2"},
    )
    r = ready_project.remove_measurement("c1")
    assert r["status"] == "deleted"
    assert len(r.get("cascaded", [])) == 1
    assert r["cascaded"][0]["label"] == "wall"


# ===========================================================================
# DAG
# ===========================================================================


def test_dag_empty(ready_project):
    dag = ready_project.get_dag()
    assert len(dag["nodes"]) == 0
    assert len(dag["edges"]) == 0
    assert dag["execution_order"] == []
    assert dag["is_valid"] is True


def test_dag_with_measurements(ready_project):
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40, "measure_length1": 20, "measure_length2": 10,
    })
    ready_project.add_composed(
        "PointCircleDistance", "wall",
        {"point_label": "c1", "circle_label": "c2"},
    )
    dag = ready_project.get_dag()
    assert len(dag["nodes"]) == 3
    assert len(dag["edges"]) == 2
    assert dag["is_valid"] is True
    # c1, c2 should be before wall
    ci1 = dag["execution_order"].index("c1")
    ci2 = dag["execution_order"].index("c2")
    wi = dag["execution_order"].index("wall")
    assert ci1 < wi
    assert ci2 < wi


def test_dag_text_format(ready_project):
    dag = ready_project.get_dag(format="text")
    assert "text" in dag
    assert "DAG Summary" in dag["text"]


# ===========================================================================
# Save / Load
# ===========================================================================


def test_save_load(ready_project):
    # Add measurements
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40, "measure_length1": 20, "measure_length2": 10,
    })
    ready_project.add_composed(
        "PointCircleDistance", "wall",
        {"point_label": "c1", "circle_label": "c2"},
    )

    # Save
    save_info = ready_project.save()
    assert "saved_to" in save_info
    assert os.path.isdir(save_info["saved_to"])

    # Load into a new project
    proj2 = MeasureProject(ready_project.project_dir)
    load_info = proj2.load()
    assert load_info["num_measurements"] == 2
    assert load_info["num_composed"] == 1


def test_save_load_does_not_duplicate_measurements(ready_project):
    """The model asset already carries the defs; load must not re-add them.

    Regression: load() used to append every primitive measurement from
    config.json on top of the definitions restored from the workflow, so a
    save/load cycle doubled them.
    """
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40, "measure_length1": 20, "measure_length2": 10,
    })
    ready_project.save()

    proj2 = MeasureProject(ready_project.project_dir)
    proj2.load()

    labels = [d["label"] for d in proj2._workflow.measurement_defs]
    assert labels == ["c1", "c2"], f"measurements duplicated on load: {labels}"

    # a second cycle must stay stable too
    proj2.save()
    proj3 = MeasureProject(ready_project.project_dir)
    proj3.load()
    assert [d["label"] for d in proj3._workflow.measurement_defs] == ["c1", "c2"]


def test_save_load_empty_project(proj):
    """Save and load an empty project (no template)."""
    save_info = proj.save()
    proj2 = MeasureProject(proj.project_dir)
    load_info = proj2.load()
    assert load_info["num_measurements"] == 0


# ===========================================================================
# Validation
# ===========================================================================


def test_validate_dag(ready_project):
    assert ready_project._validate_dag() is True
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60, "measure_length1": 30, "measure_length2": 10,
    })
    assert ready_project._validate_dag() is True
    # Manually inject a broken composed def to test DAG validation
    ready_project._composed_defs.append({
        "composed_type": "TwoPointsDistance",
        "label": "gap",
        "deps": {"point_a_label": "c1", "point_b_label": "nonexistent"},
    })
    ready_project._update_phase()
    assert ready_project._validate_dag() is False


# ===========================================================================
# Status
# ===========================================================================


def test_status(proj):
    s = proj.status()
    assert "phase" in s
    assert "has_reference" in s
    assert "has_template" in s


# ===========================================================================
# Helpers
# ===========================================================================


def _phase_label(phase: str) -> str:
    labels = {
        PHASE_CREATED: "created",
        PHASE_REF_LOADED: "reference_loaded",
        PHASE_TEMPLATE_READY: "template_ready",
        PHASE_HAS_MEASUREMENTS: "has_measurements",
        PHASE_HAS_COMPOSED: "has_composed",
        PHASE_MEASURED: "measured",
    }
    return labels.get(phase, phase)


# ===========================================================================
# Composed dependency result-type validation
# ===========================================================================

def test_composed_rejects_line_in_point_slot(ready_project):
    """A line cannot feed a point slot; caught at add time, not run time."""
    ready_project.add_measurement("FitLine", "l1", {
        "start": (60, 60), "end": (140, 140),
        "measure_length1": 20, "measure_length2": 5,
    })
    ready_project.add_measurement("EdgePoint", "p1", {
        "row": 80, "col": 80, "angle": 0.0, "length1": 20, "length2": 5,
    })
    with pytest.raises(ValueError, match="produces 'line'.*requires 'point'"):
        ready_project.add_composed(
            "TwoPointsDistance", "gap",
            {"point_a_label": "l1", "point_b_label": "p1"},
        )


def test_composed_rejects_circle_in_line_slot(ready_project):
    """Only the point slot is circle-compatible; a line slot is not."""
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60,
        "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitLine", "l1", {
        "start": (60, 60), "end": (140, 140),
        "measure_length1": 20, "measure_length2": 5,
    })
    with pytest.raises(ValueError, match="produces 'circle'.*requires 'line'"):
        ready_project.add_composed(
            "TwoLinesAngle", "ang",
            {"line_a_label": "c1", "line_b_label": "l1"},
        )


def test_composed_accepts_circle_in_point_slot(ready_project):
    """CircleResult.row/col alias its centre — shipped models rely on this."""
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60,
        "measure_length1": 30, "measure_length2": 10,
    })
    ready_project.add_measurement("FitCircle", "c2", {
        "center": (100, 100), "radius": 40,
        "measure_length1": 20, "measure_length2": 10,
    })
    r = ready_project.add_composed(
        "TwoPointsDistance", "wall",
        {"point_a_label": "c1", "point_b_label": "c2"},
    )
    assert "valid" in r


def test_composed_rejects_point_in_circle_slot(ready_project):
    """Compatibility is one-directional: point does not satisfy circle."""
    ready_project.add_measurement("EdgePoint", "p1", {
        "row": 80, "col": 80, "angle": 0.0, "length1": 20, "length2": 5,
    })
    ready_project.add_measurement("FitCircle", "c1", {
        "center": (100, 100), "radius": 60,
        "measure_length1": 30, "measure_length2": 10,
    })
    with pytest.raises(ValueError, match="produces 'point'.*requires 'circle'"):
        ready_project.add_composed(
            "PointCircleDistance", "pc",
            {"point_label": "p1", "circle_label": "p1"},
        )


def test_composed_rejects_bare_edgepair_label(ready_project):
    """A valid EdgePair publishes only <label>_A/_B, never its bare label."""
    ready_project.add_measurement("EdgePair", "pair_1", {
        "row": 100, "col": 100, "angle": 0.0, "length1": 60, "length2": 10,
    })
    with pytest.raises(ValueError, match="publishes only 'pair_1_A' / 'pair_1_B'"):
        ready_project.add_composed(
            "TwoPointsDistance", "gap",
            {"point_a_label": "pair_1", "point_b_label": "pair_1_A"},
        )


def test_composed_accepts_edgepair_virtual_endpoints(ready_project):
    """The endpoint form is the supported way to consume an EdgePair."""
    ready_project.add_measurement("EdgePair", "pair_1", {
        "row": 100, "col": 100, "angle": 0.0, "length1": 60, "length2": 10,
    })
    r = ready_project.add_composed(
        "TwoPointsDistance", "gap",
        {"point_a_label": "pair_1_A", "point_b_label": "pair_1_B"},
    )
    assert "valid" in r


def test_composed_endpoint_test_resolves_parent_pair(ready_project):
    """Teaching-time test must build the parent pair for a synthetic endpoint.

    MeasurementWorkflow binds inputs by object label only, so without special
    handling `pair_1_A` would report "not found" and the composed tool could
    never be validated during teaching even though it measures correctly later.
    """
    ready_project.add_measurement("EdgePair", "pair_1", {
        "row": 100, "col": 100, "angle": 0.0, "length1": 60, "length2": 10,
    })
    r = ready_project.add_composed(
        "TwoPointsDistance", "gap",
        {"point_a_label": "pair_1_A", "point_b_label": "pair_1_B"},
    )
    assert "not found" not in json.dumps(r)


def test_composed_accepts_another_composed_as_dependency(ready_project):
    """A segment built from two points is a valid line input for a point distance."""
    for label, row, col, angle in (
        ("e_top", 20.0, 80.0, np.pi / 2),
        ("e_bottom", 140.0, 80.0, np.pi / 2),
        ("e_left", 80.0, 20.0, 0.0),
    ):
        ready_project.add_measurement("EdgePoint", label, {
            "row": row, "col": col, "angle": angle,
            "length1": 10.0, "length2": 2.0, "sigma": 1.0, "threshold": 10.0,
        })
    segment = ready_project.add_composed(
        "TwoPointsLine", "seg",
        {"point_a_label": "e_top", "point_b_label": "e_bottom"},
    )
    assert segment["valid"] is True

    gap = ready_project.add_composed(
        "PointLineDistance", "gap",
        {"point_label": "e_left", "line_label": "seg"},
    )
    assert "error" not in gap
    assert gap["valid"] is True
    assert gap["result"]["value"] == pytest.approx(59.75, abs=0.5)
    assert gap["dependencies"] == {"point_label": "e_left", "line_label": "seg"}


def test_composed_dependency_still_has_to_produce_the_right_type(ready_project):
    """Resolution now sees composed labels, so the type check must too."""
    for label, row, col, angle in (
        ("e_top", 20.0, 80.0, np.pi / 2),
        ("e_bottom", 140.0, 80.0, np.pi / 2),
        ("e_left", 80.0, 20.0, 0.0),
    ):
        ready_project.add_measurement("EdgePoint", label, {
            "row": row, "col": col, "angle": angle,
            "length1": 10.0, "length2": 2.0, "sigma": 1.0, "threshold": 10.0,
        })
    ready_project.add_composed(
        "TwoPointsLine", "seg",
        {"point_a_label": "e_top", "point_b_label": "e_bottom"},
    )
    with pytest.raises(ValueError, match="requires 'line'"):
        ready_project.add_composed(
            "PointLineDistance", "bad",
            {"point_label": "e_left", "line_label": "e_top"},
        )


def test_removing_a_primitive_cascades_through_the_composed_chain(ready_project):
    """A composed tool feeding another composed tool must fall with its input."""
    for label, row, col, angle in (
        ("e_top", 20.0, 80.0, np.pi / 2),
        ("e_bottom", 140.0, 80.0, np.pi / 2),
        ("e_left", 80.0, 20.0, 0.0),
    ):
        ready_project.add_measurement("EdgePoint", label, {
            "row": row, "col": col, "angle": angle,
            "length1": 10.0, "length2": 2.0, "sigma": 1.0, "threshold": 10.0,
        })
    ready_project.add_composed(
        "TwoPointsLine", "seg",
        {"point_a_label": "e_top", "point_b_label": "e_bottom"},
    )
    ready_project.add_composed(
        "PointLineDistance", "gap",
        {"point_label": "e_left", "line_label": "seg"},
    )

    response = ready_project.remove_measurement("e_top")

    assert {item["label"] for item in response["cascaded"]} == {"seg", "gap"}
    assert ready_project.list_composed()["composed"] == []


def test_topological_order_puts_a_composed_dependency_first(ready_project):
    """The DAG view must place the segment before the distance that reads it."""
    for label, row, col, angle in (
        ("e_top", 20.0, 80.0, np.pi / 2),
        ("e_bottom", 140.0, 80.0, np.pi / 2),
        ("e_left", 80.0, 20.0, 0.0),
    ):
        ready_project.add_measurement("EdgePoint", label, {
            "row": row, "col": col, "angle": angle,
            "length1": 10.0, "length2": 2.0, "sigma": 1.0, "threshold": 10.0,
        })
    ready_project.add_composed(
        "TwoPointsLine", "seg",
        {"point_a_label": "e_top", "point_b_label": "e_bottom"},
    )
    ready_project.add_composed(
        "PointLineDistance", "gap",
        {"point_label": "e_left", "line_label": "seg"},
    )

    order, is_valid, errors = ready_project._topological_sort()

    assert is_valid and errors == []
    assert order.index("seg") < order.index("gap")
