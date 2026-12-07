"""Pose-grid threading and the memory budget that bounds it.

Two defects are pinned here.

* ``_two_stage`` and ``_rescan_neighbourhood`` used to rebuild ``SearchOptions``
  from scratch, which dropped ``search_threads``: an explicit 4 threads -- or
  ``MEASURE_V2_SEARCH_THREADS=4`` -- fell back to the engine default of 16.
* The budget divided only the input arrays (search image + support), about 77 MB
  for a 4096x3072 frame and a 2457x2733 support, while one padded-DFT
  correlation needs about 355 MB. The cap therefore allowed ten threads where
  one pose already cost more than the budget claimed.
"""

from __future__ import annotations

import numpy as np

from measure.computation_types import Space
from measure.template_search import (
    PreparedSupport,
    SearchOptions,
    pose_workspace_bytes,
    search_support,
    variant_size,
)

FRAME_W, FRAME_H = 1200, 900
SUPPORT_W, SUPPORT_H = 300, 260
TOP_LEFT = (400, 300)


def _support() -> np.ndarray:
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:SUPPORT_H, 0:SUPPORT_W]
    base = 128 + 40 * np.sin(xx / 7.0) * np.cos(yy / 5.0)
    base += rng.normal(0, 6, (SUPPORT_H, SUPPORT_W))
    return np.clip(base, 0, 255).astype(np.float32)


def _frame(support: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(3)
    frame = rng.normal(128, 12, (FRAME_H, FRAME_W)).astype(np.float32)
    x0, y0 = TOP_LEFT
    frame[y0:y0 + SUPPORT_H, x0:x0 + SUPPORT_W] = support
    return np.clip(frame, 0, 255).astype(np.float32)


def _prepared(support: np.ndarray) -> PreparedSupport:
    return PreparedSupport(
        pixels=np.ascontiguousarray(support, dtype=np.float32),
        valid_mask=np.ones((SUPPORT_H, SUPPORT_W), dtype=bool),
        anchor_support=((SUPPORT_W - 1) / 2.0, (SUPPORT_H - 1) / 2.0),
        support_to_reference=None, reference_space=None,
        support_space=Space("support", "px"), mask=None, origin="pixel_center")


def _options(**kw) -> SearchOptions:
    base = dict(
        score_threshold=0.5, max_matches=1, subpixel=False, coarse_fine=False,
        angle_list=(-0.05, 0.0, 0.05), scale_list=(1.0,),
        decimate_exponent=0, coarse_template_side=10 ** 6, auto_levels=False,
    )
    base.update(kw)
    return SearchOptions(**base)


class _Recorder:
    """Record every pose-pool size and still run the real executor."""

    def __init__(self) -> None:
        self.sizes: list = []

    def install(self, monkeypatch) -> None:
        from concurrent.futures import ThreadPoolExecutor as Real

        recorder = self

        class Recording(Real):
            def __init__(self, max_workers=None, *args, **kwargs):
                recorder.sizes.append(max_workers)
                super().__init__(max_workers=max_workers, *args, **kwargs)

        monkeypatch.setattr("measure.template_search.ThreadPoolExecutor", Recording)


class TestThreadPropagation:
    def test_explicit_threads_reach_the_coarse_pool(self, monkeypatch):
        recorder = _Recorder()
        recorder.install(monkeypatch)
        support = _support()
        search_support(_frame(support), _prepared(support), _options(
            search_threads=4, angle_list=(-0.05, -0.03, -0.01, 0.01, 0.03, 0.05)),
            image_space=Space("image", "px"))
        assert recorder.sizes == [4]

    def test_explicit_threads_survive_the_refinement_rebuild(self, monkeypatch):
        recorder = _Recorder()
        recorder.install(monkeypatch)
        support = _support()
        frame = _frame(support)
        # coarse_fine makes the fine stage rescan several poses in one window,
        # which takes the rebuilding path _rescan_neighbourhood owns.
        result = search_support(frame, _prepared(support), _options(
            search_threads=3, coarse_fine=True), image_space=Space("image", "px"))
        assert result.valid and result.value is not None
        assert recorder.sizes, "expected at least one pose pool"
        assert set(recorder.sizes) == {3}

    def test_engine_environment_applies_when_nothing_is_passed(self, monkeypatch):
        monkeypatch.setenv("MEASURE_TEMPLATE_SEARCH_THREADS", "6")
        recorder = _Recorder()
        recorder.install(monkeypatch)
        support = _support()
        search_support(_frame(support), _prepared(support), _options(
            angle_list=(-0.05, -0.036, -0.021, -0.007, 0.007, 0.021, 0.036, 0.05)),
            image_space=Space("image", "px"))
        assert recorder.sizes == [6]


class TestMemoryBudget:
    def test_estimate_counts_the_correlation_workspace(self):
        # A 4K frame with a 2457x2733 support needs roughly 0.4 GB per pose; the
        # old budget assumed the 77 MB its inputs occupy.
        per_pose = pose_workspace_bytes((3072, 4096), (3031, 2793))
        assert per_pose > 300 * 1024 * 1024
        assert per_pose < 700 * 1024 * 1024

    def test_estimate_grows_with_the_variant(self):
        small = pose_workspace_bytes((3072, 4096), (960, 963))
        large = pose_workspace_bytes((3072, 4096), (3031, 2793))
        assert large > small

    def test_budget_caps_the_concurrency(self, monkeypatch):
        support = _support()
        frame = _frame(support)
        prepared = _prepared(support)
        largest = (0, 0)
        for angle in (-0.05, 0.0, 0.05):
            width, height = variant_size(support, angle, 1.0, origin="pixel_center")
            largest = (max(largest[0], int(width)), max(largest[1], int(height)))
        per_pose = pose_workspace_bytes(frame.shape, (largest[1], largest[0]))
        baseline = frame.nbytes + support.nbytes
        recorder = _Recorder()
        recorder.install(monkeypatch)
        result = search_support(frame, prepared, _options(
            search_threads=3,
            memory_budget_bytes=baseline + 2 * per_pose),
            image_space=Space("image", "px"))
        assert result.valid and result.value is not None
        # Two poses' worth of memory fits, so only two run at once.
        assert recorder.sizes == [2]
        assert result.diagnostics["pose_threads_effective"] == 2

    def test_zero_budget_keeps_the_requested_count(self, monkeypatch):
        recorder = _Recorder()
        recorder.install(monkeypatch)
        support = _support()
        search_support(_frame(support), _prepared(support), _options(
            search_threads=5,
            angle_list=(-0.04, -0.02, 0.0, 0.02, 0.04)),
            image_space=Space("image", "px"))
        assert recorder.sizes == [5]

    def test_gross_overrun_refuses_without_correlating(self):
        support = _support()
        result = search_support(_frame(support), _prepared(support), _options(
            search_threads=4, memory_budget_bytes=1024),
            image_space=Space("image", "px"))
        assert not result.valid
        assert result.reason == "search.memory_budget"
        assert result.diagnostics["pose_memory_budget_bytes"] == 1024
        assert result.diagnostics["pose_memory_estimate_bytes"] > 1024

    def test_diagnostics_publish_the_plan(self, monkeypatch):
        _Recorder().install(monkeypatch)
        support = _support()
        result = search_support(_frame(support), _prepared(support),
                                _options(search_threads=3),
                                image_space=Space("image", "px"))
        diagnostics = result.diagnostics
        assert diagnostics["pose_threads_requested"] == 3
        assert diagnostics["pose_threads_effective"] == 3
        assert diagnostics["pose_workspace_bytes"] > 0
        assert diagnostics["pose_memory_estimate_bytes"] > diagnostics["pose_workspace_bytes"]
