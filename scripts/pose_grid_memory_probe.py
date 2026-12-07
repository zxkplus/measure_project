#!/usr/bin/env python3
"""Measure how much memory one pose-grid search needs, and fit the model.

``template_search._scan_once`` splits a pose grid across threads and must cap that
parallelism so one operation cannot exceed the worker memory limit.  The cap needs
a per-pose workspace estimate; this script measures it.

One case runs in a fresh ``spawn`` child so its high-water mark belongs to that
case alone, then reports peak RSS against the padded-DFT plane the engine's
estimate is built from:

    plane = 4 * getOptimalDFTSize(W + variant_w) * getOptimalDFTSize(H + variant_h)
    measured_peak ~= K * plane * (some function of pose count)

Shapes drive the allocation, so the synthetic texture is as valid as a capture and
needs no external asset.

Usage::

    python scripts/pose_grid_memory_probe.py
    python scripts/pose_grid_memory_probe.py --frame 4096x3072 --support 2457x2733 \\
        --poses 1,2,4,8,16 --threads 1
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _peak_rss_mb() -> float:
    """Return this process's peak resident set size in MiB (0 when unknown)."""
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except (ImportError, OSError):
        return 0.0


def _texture(height: int, width: int, seed: int = 7):
    """Return a deterministic textured float32 support of the requested shape."""
    import numpy as np
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype("float32")
    value = 128.0 + 40.0 * np.sin(xx / 7.0) * np.cos(yy / 5.0)
    value += rng.normal(0.0, 6.0, (height, width)).astype("float32")
    return np.clip(value, 0, 255).astype("float32")


def _case_shape(spec: str) -> Tuple[int, int]:
    """Parse ``WxH`` into ``(width, height)``."""
    width, height = spec.lower().split("x")
    return int(width), int(height)


def run_case(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Run one search case in this process and report its peak RSS."""
    import cv2
    import numpy as np

    from measure.computation_types import Space
    from measure.template_search import (
        PreparedSupport,
        SearchOptions,
        pose_workspace_bytes,
        search_support,
        variant_size,
    )

    cv2.setNumThreads(1)
    frame_w, frame_h = int(spec["frame_w"]), int(spec["frame_h"])
    sup_w, sup_h = int(spec["sup_w"]), int(spec["sup_h"])
    poses = int(spec["poses"])
    threads = int(spec["threads"])

    frame = _texture(frame_h, frame_w, seed=3)
    support = _texture(sup_h, sup_w, seed=5)
    y0 = max(0, (frame_h - sup_h) // 2)
    x0 = max(0, (frame_w - sup_w) // 2)
    frame[y0:y0 + sup_h, x0:x0 + sup_w] = support
    prepared = PreparedSupport(
        pixels=np.ascontiguousarray(support),
        valid_mask=np.ones((sup_h, sup_w), dtype=bool),
        anchor_support=((sup_w - 1) / 2.0, (sup_h - 1) / 2.0),
        support_to_reference=None, reference_space=None,
        support_space=Space("support", "px"), mask=None, origin="pixel_center")
    angles = tuple(float(a) for a in np.deg2rad(np.linspace(-7.5, 7.5, max(1, poses))))
    options = SearchOptions(
        score_threshold=0.3, max_matches=1, subpixel=False, coarse_fine=False,
        angle_list=angles, scale_list=(1.0,), decimate_exponent=0,
        coarse_template_side=10 ** 6, auto_levels=False, search_threads=threads)

    largest = (0, 0)
    for angle in angles:
        width, height = variant_size(support, angle, 1.0, origin="pixel_center")
        largest = (max(largest[0], int(width)), max(largest[1], int(height)))
    plane = pose_workspace_bytes((frame_h, frame_w), (largest[1], largest[0]),
                                 planes=1.0)

    before = _peak_rss_mb()
    search_support(frame, prepared, options, image_space=Space("image", "px"))
    peak = _peak_rss_mb()
    delta = peak - before
    return {
        "frame": [frame_w, frame_h], "support": [sup_w, sup_h],
        "poses": poses, "threads": threads,
        "variant_max": list(largest), "plane_mb": plane / (1024.0 * 1024.0),
        "peak_delta_mb": delta,
        "k": delta * 1024.0 * 1024.0 / plane if plane else 0.0,
    }


def _child(spec: Dict[str, Any], queue) -> None:  # pragma: no cover - spawned
    """Run one case in a spawned child and return its measurement."""
    try:
        queue.put(run_case(spec))
    except BaseException as error:  # noqa: BLE001 - reported to the parent
        queue.put({"error": f"{type(error).__name__}: {error}"})


def main(argv: List[str] | None = None) -> int:
    """Run the probe matrix and print the measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", default="4096x3072", help="WxH of the search image")
    parser.add_argument("--support", default="2457x2733", help="WxH of the support")
    parser.add_argument("--poses", default="1,2,4,8,16", help="comma list of pose counts")
    parser.add_argument("--threads", type=int, default=1, help="pose threads per case")
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args(argv)

    frame_w, frame_h = _case_shape(args.frame)
    sup_w, sup_h = _case_shape(args.support)
    pose_counts = [int(value) for value in args.poses.split(",") if value.strip()]
    context = mp.get_context("spawn")
    results: List[Dict[str, Any]] = []
    for poses in pose_counts:
        spec = {"frame_w": frame_w, "frame_h": frame_h, "sup_w": sup_w,
                "sup_h": sup_h, "poses": poses, "threads": args.threads}
        queue = context.Queue()
        process = context.Process(target=_child, args=(spec, queue))
        process.start()
        record = queue.get()
        process.join(30)
        if "error" in record:
            print(f"poses={poses}: {record['error']}", file=sys.stderr)
            continue
        results.append(record)
        if not args.json:
            print("poses=%2d threads=%2d variant=%sx%s plane=%7.1f MB peak=%7.1f MB K=%.2f"
                  % (record["poses"], record["threads"], record["variant_max"][0],
                     record["variant_max"][1], record["plane_mb"],
                     record["peak_delta_mb"], record["k"]))
    if args.json:
        print(json.dumps(results, indent=1))
    elif results:
        k_values = [item["k"] for item in results]
        print("\nK (planes per pose, cumulative over the grid): min %.2f  median %.2f  max %.2f"
              % (min(k_values), sorted(k_values)[len(k_values) // 2], max(k_values)))
        print("Recommended POSE_WORKSPACE_PLANES = %.1f (ceil of the max, for a guard)"
              % (math.ceil(max(k_values) * 10) / 10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
