"""The pose-grid memory budget as the service sees it.

The engine estimates the peak of one pose grid before it correlates anything. A
grid that cannot fit the worker's limit must fail early with a retryable 429 and
a diagnostic, not get killed mid-correlation by the resident-memory guard (which
used to leave the caller with a silently failed template point).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from measure_api.v2.errors import ServiceError
from measure_api.v2.families.templates import (
    TemplateMatchRequest,
    TemplateSearch,
    match_template,
)
from measure_api.v2.models import FileReference, ServiceSettings
from measure_api.v2.registry import CalculationContext

DATA = Path(__file__).parent / "data" / "template-precision" / "tooth"


def _ref(path: str) -> FileReference:
    return FileReference(root="exchange", path=path)


def _request(**search) -> TemplateMatchRequest:
    controls = {
        "score_threshold": 0.5, "max_matches": 1, "subpixel": False,
        "angle_min": -10, "angle_max": 10, "angle_step": 2,
        # No decimation, so the coarse scan runs at full resolution with all
        # eleven poses: the estimate grows with the pose count.
        "pyramid_levels": 0, "pyramid_max_template_size": 1000,
    }
    controls.update(search)
    return TemplateMatchRequest(
        image=_ref("frame-sc.png"), template=_ref("template.npz"),
        search=TemplateSearch(**controls))


@pytest.fixture
def staged(tmp_path):
    shutil.copy(DATA / "frame-sc.png", tmp_path / "frame-sc.png")
    shutil.copy(DATA / "template.npz", tmp_path / "template.npz")
    return tmp_path


def _context(root: Path, budget: int) -> CalculationContext:
    return CalculationContext(
        settings=ServiceSettings(shared_roots={"exchange": root},
                                 max_worker_memory_bytes=budget),
        operation_id="op", trace_id="trace")


class TestBudgetRefusal:
    def test_over_budget_grid_fails_early_and_is_retryable(self, staged):
        context = _context(staged, 16 * 1024 * 1024)
        with pytest.raises(ServiceError) as caught:
            match_template(_request(), context)
        error = caught.value
        assert error.code == "operation.memory_limit"
        assert error.status == 429
        assert error.retryable is True
        assert error.details["pose_memory_estimate_bytes"] > error.details[
            "pose_memory_budget_bytes"]

    def test_generous_budget_runs_and_reports_the_plan(self, staged):
        context = _context(staged, 8 * 1024 * 1024 * 1024)
        result = match_template(_request(), context)
        assert result.valid, result.reason
        diagnostics = result.diagnostics
        plan = diagnostics["search_plan"]
        # Eleven poses on eleven threads: the plan reports what actually ran.
        assert plan["threads"] == 11
        assert diagnostics["pose_workspace_bytes"] > 0
        assert diagnostics["pose_memory_estimate_bytes"] > 0
        assert diagnostics["pose_memory_budget_bytes"] == 8 * 1024 * 1024 * 1024

    def test_single_pose_is_never_refused_by_a_normal_budget(self, staged):
        context = _context(staged, 256 * 1024 * 1024)
        result = match_template(_request(angle_min=0, angle_max=0), context)
        assert result.valid, result.reason
        assert result.diagnostics["search_plan"]["threads"] == 1
