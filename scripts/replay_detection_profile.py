#!/usr/bin/env python3
"""Replay an exported detection package and profile where its time goes.

The export (``检测记录.json`` + ``算法调试包`` + ``算法调用``) is a recorded
production session: 65 ``/api/v2`` operations, each shipped with the exact
request body and the bytes it referenced.  This script stages those bytes into
one shared root, replays the requests against an in-process V2 service, and
records wall time plus the service's own phase timings per task, so a change can
be measured instead of argued about.

Variants rewrite only the search controls (or the worker pool limits) and leave
the recipe, the images and the templates untouched; every variant is therefore
comparable to the recorded run on the same inputs.

Usage::

    # replay everything as recorded
    python scripts/replay_detection_profile.py --data "<export>" --out output/detect_profile

    # one variant, template searches only, first six of them
    python scripts/replay_detection_profile.py --data "<export>" \
        --variant pyramid2 --only template-matches --limit 6

    # compare a recorded profile against another
    python scripts/replay_detection_profile.py --compare a.json b.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from measure_api.v2.app import create_app  # noqa: E402
from measure_api.v2.models import ServiceSettings  # noqa: E402

#: Search-control rewrites, one per variant. ``None`` keeps the recorded body.
VARIANTS: Dict[str, Optional[Dict[str, Any]]] = {
    "baseline": None,
    # Half resolution coarse sweep, then a full-resolution window: the standard
    # answer for a support that covers most of the frame.
    "pyramid2": {"pyramid_levels": 2},
    "pyramid1": {"pyramid_levels": 1},
    # Gradient-direction matcher: sparse features, so a support that nearly
    # fills the frame stops costing a full correlation.
    "shape": {"algorithm": "shape"},
    # Coarse pose grid + neighbourhood refinement at full resolution.
    "coarse_fine": {"coarse_fine": True, "pyramid_levels": 2,
                    "coarse_score_threshold": 0.3},
    # Shape scores are a response ratio, so the NCC threshold does not transfer;
    # a low threshold is how the best achievable score is measured.
    "shape_low": {"algorithm": "shape", "score_threshold": 0.2},
    # "region" is built per task from the recorded pose (see variant_request).
    "region": {},
    # Single-pose localization at half resolution with the verify hop kept at the
    # coarse level (pyramid_verify_levels=1). Applied only to single-pose searches
    # and sized from the support; rotation sweeps keep their recorded config.
    "fast_localize": {},
}


def parse_ts(text: str) -> float:
    """Return seconds since the epoch for an RFC3339 timestamp with nanoseconds."""
    import datetime as dt

    base, _, fractional = text.rstrip("Z").partition(".")
    return dt.datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").timestamp() + float(
        f"0.{fractional or '0'}")


def packages(data: Path) -> List[Tuple[str, Path]]:
    """Return ``(label, package directory)`` for every exported task, in order."""
    found: List[Tuple[str, Path]] = []
    for index_file in sorted(data.glob("算法调试包/任务索引.json")):
        for entry in json.loads(index_file.read_text(encoding="utf-8")):
            package = index_file.parent / entry["folder"]
            if (package / "request.json").exists():
                found.append((entry.get("label") or package.name, package))
    if not found:  # exports without an index still replay
        for package in sorted((data / "算法调试包" / "任务").iterdir()):
            if (package / "request.json").exists():
                found.append((package.name.split(" · ")[0], package))
    return found


def stage(package: Path, exchange: Path, staged: set) -> None:
    """Copy one package's bytes to the exchange paths its request names."""
    record = json.loads((package / "assets.json").read_text(encoding="utf-8"))
    for entry in record:
        target = exchange / entry["reference"]["path"]
        if str(target) in staged:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        source = package / entry["file"]
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            os.link(source, target) if _same_device(source, target) else _copy(source, target)
        staged.add(str(target))


def _same_device(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_dev == b.stat().st_dev
    except OSError:
        return False


def _copy(source: Path, target: Path) -> None:
    import shutil

    shutil.copyfile(source, target)


def route_of(request: Dict[str, Any]) -> str:
    """Return the v2 route a recorded body belongs to."""
    if "recipe" in request:
        return "/runs"
    if "template" in request and "search" in request:
        return "/template-matches"
    if "template" in request:
        return "/template-inspections"
    raise ValueError(f"unrecognised exported request: {sorted(request)}")


def recorded_match(package: Path) -> Optional[Dict[str, float]]:
    """Return the match the production run recorded for this task, if any."""
    path = package / "result.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    for match in result.get("matches") or []:
        return {"x": float(match["center"]["x"]), "y": float(match["center"]["y"])}
    for target in result.get("targets") or []:
        match = (target.get("localization") or {}).get("match")
        if match:
            return {"x": float(match["center"]["x"]), "y": float(match["center"]["y"])}
    return None


def variant_request(request: Dict[str, Any], variant: str,
                    pose: Optional[Dict[str, float]] = None,
                    size: Optional[Tuple[int, int]] = None,
                    margin: int = 256) -> Dict[str, Any]:
    """Return a copy of ``request`` with the variant's search rewrite applied."""
    patch = dict(VARIANTS[variant] or {})
    if variant == "region":
        if not pose:
            return request
        # A production cycle knows roughly where the part was last frame, so it
        # searches a window around that pose instead of the whole frame.
        if not size:
            return request
        width, height = size
        return _with_region(request, pose, width + 2 * margin, height + 2 * margin)
    if variant == "fast_localize":
        body = json.loads(json.dumps(request))
        search = body.get("search")
        if search is None and "recipe" in body:
            search = (body["recipe"].get("localization") or {}).get("search")
        if not isinstance(search, dict) or not size:
            return request
        single = (search.get("angle_min", 0) == search.get("angle_max", 0)
                  and search.get("scale_min", 1) == search.get("scale_max", 1)
                  and not search.get("coarse_fine", False)
                  and search.get("max_matches", 1) == 1)
        if not single:
            return request
        search["pyramid_levels"] = 1
        search["pyramid_verify_levels"] = 1
        search["pyramid_max_template_size"] = max(size) // 2 + 1
        return body
    if not patch:
        return request
    body = json.loads(json.dumps(request))
    if "search" in body:
        body["search"].update(patch)
    elif "recipe" in body:
        note = body["recipe"].setdefault("localization", {})
        note["search"] = dict(note.get("search") or {}, **patch)
    return body


def support_size(package: Path) -> Optional[Tuple[int, int]]:
    """Return the support size this package's request will search.

    The template asset carries the support's width and height, which is what a
    region has to contain; the recipe's alignment box is used when a package has
    no template entry.
    """
    assets_path = package / "assets.json"
    if assets_path.is_file():
        for entry in json.loads(assets_path.read_text(encoding="utf-8")):
            asset = entry.get("asset") or {}
            if asset.get("purpose") == "template" and asset.get("width"):
                return int(asset["width"]), int(asset["height"])
    request = json.loads((package / "request.json").read_text(encoding="utf-8"))
    box = (request.get("recipe") or {}).get("alignment") or {}
    if "width" in box and "height" in box:
        return int(box["width"]), int(box["height"])
    return None


def _with_region(request: Dict[str, Any], pose: Dict[str, float],
                 width: int, height: int) -> Dict[str, Any]:
    """Return the request with ``search.region`` centred on ``pose``."""
    body = json.loads(json.dumps(request))
    x = max(0, int(round(pose["x"] - width / 2.0)))
    y = max(0, int(round(pose["y"] - height / 2.0)))
    if "search" in body:
        body["search"]["region"] = {"x": x, "y": y, "width": int(width), "height": int(height)}
    elif "recipe" in body:
        note = body["recipe"].setdefault("localization", {})
        note["search"] = dict(note.get("search") or {},
                              region={"x": x, "y": y, "width": int(width),
                                      "height": int(height)})
    return body


def run_one(client: TestClient, body: Dict[str, Any], route: str) -> Dict[str, Any]:
    """Post one operation, wait for it, and return its timings and matches."""
    started = time.perf_counter()
    response = client.post("/api/v2" + route, json=body)
    if response.status_code not in (200, 202):
        return {"status": "http_error", "code": response.status_code,
                "text": response.text[:600]}
    operation = response.json()
    accepted = time.perf_counter()
    polls = 0
    while operation.get("state") in {"queued", "running", "cancelling"}:
        operation = client.get(
            f"/api/v2/operations/{operation['operation_id']}?wait_ms=60000").json()
        polls += 1
    finished = time.perf_counter()
    result = operation.get("result") or {}
    # `/template-matches` reports a flat match list; `/runs` nests one match per
    # target under `localization`. Both are normalised to the same record so a
    # variant can be compared with the recorded run.
    raw = list(result.get("matches") or [])
    for target in result.get("targets") or []:
        match = (target.get("localization") or {}).get("match")
        if match:
            raw.append(match)
        raw.extend(target.get("matches") or [])
    matches = [
        {"x": float(m["center"]["x"]), "y": float(m["center"]["y"]),
         "score": float(m.get("score") or 0.0),
         "angle": float(m.get("angle_degrees") or 0.0)}
        for m in raw
    ]
    timing = (operation.get("diagnostics") or {}).get("timing") or {}
    spans: Dict[str, float] = {}
    for span in timing.get("spans") or []:
        if span.get("duration_ms") is None:
            continue
        spans[span["name"]] = spans.get(span["name"], 0.0) + float(span["duration_ms"])
    return {
        "status": operation.get("state"),
        "wall_ms": (finished - started) * 1000.0,
        "accept_ms": (accepted - started) * 1000.0,
        "wait_ms": (finished - accepted) * 1000.0,
        "polls": polls,
        "performance": operation.get("performance") or {},
        "timing_total_ms": float(timing.get("total_ms") or 0.0),
        "counters": timing.get("counters") or {},
        "matches": matches,
        "span_ms": spans,
        "valid": result.get("valid"),
        "reason": result.get("reason"),
    }


def profile(data: Path, out_dir: Path, variant: str, only: str, limit: int,
            max_workers: int, memory_mb: int, label: str) -> Dict[str, Any]:
    """Replay the package once and write the profile JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exchange = out_dir / "exchange"
    for alias in ("exchange", "assets", "outputs", "state"):
        (out_dir / alias).mkdir(parents=True, exist_ok=True)

    selected = packages(data)
    if only:
        selected = [item for item in selected if only in str(item[1])]
    if limit:
        selected = selected[:limit]

    settings = ServiceSettings(
        shared_roots={"exchange": exchange, "assets": out_dir / "assets",
                      "outputs": out_dir / "outputs"},
        writable_roots=["outputs"],
        state_directory=out_dir / "state",
        max_workers=max_workers,
        max_worker_memory_bytes=memory_mb * 1024 * 1024,
    )

    records: List[Dict[str, Any]] = []
    staged: set = set()
    with TestClient(create_app(settings)) as client:
        for index, (name, package) in enumerate(selected):
            request = json.loads((package / "request.json").read_text(encoding="utf-8"))
            # The export keeps two kinds of bookkeeping the service API does not
            # accept in a body: the call idempotency key, the route it was sent
            # to, and the transport controls that belong in the query string.
            for key in ("idempotency_key", "_request_path", "mode", "wait_ms"):
                request.pop(key, None)
            route = route_of(request)
            stage(package, exchange, staged)
            outcome = run_one(client, variant_request(request, variant,
                                                      recorded_match(package),
                                                      support_size(package), 256), route)
            outcome.update({"task": name, "route": route, "index": index})
            records.append(outcome)
            if "wall_ms" not in outcome:
                print(f"[{variant}] {index:02d} {name[:24]:24s} "
                      f"{outcome.get('status')} {str(outcome.get('text'))[:160]}", flush=True)
                continue
            print(f"[{variant}] {index:02d} {name[:24]:24s} {outcome['status']:9s} "
                  f"wall={outcome['wall_ms']:7.0f}ms "
                  f"compute={outcome['performance'].get('computeMS', 0):7.0f}ms "
                  f"score={(outcome['matches'] or [{}])[0].get('score', 0):.4f}", flush=True)

    summary = {
        "variant": variant,
        "label": label,
        "tasks": len(records),
        "wall_s": sum(record.get("wall_ms", 0.0) for record in records) / 1000.0,
        "compute_s": sum((record.get("performance") or {}).get("computeMS", 0.0)
                         for record in records) / 1000.0,
        "accept_s": sum(record.get("accept_ms", 0.0) for record in records) / 1000.0,
        "wall_median_ms": statistics.median([record["wall_ms"] for record in records
                                             if "wall_ms" in record])
        if any("wall_ms" in record for record in records) else 0.0,
        "errors": [record["task"] for record in records if "wall_ms" not in record],
        "span_s": _sum_spans(records),
        "settings": {"max_workers": max_workers, "memory_mb": memory_mb},
    }
    payload = {"summary": summary, "records": records}
    path = out_dir / f"{label}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[{variant}] {len(records)} tasks  wall={summary['wall_s']:.1f}s  "
          f"compute={summary['compute_s']:.1f}s  transport={summary['accept_s']:.1f}s")
    print(f"[{variant}] wrote {path}")
    return payload


def _sum_spans(records: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for record in records:
        for name, value in (record.get("span_ms") or {}).items():
            totals[name] = totals.get(name, 0.0) + value
    return dict(sorted(totals.items(), key=lambda item: -item[1]))


def compare(a_path: Path, b_path: Path) -> int:
    """Print per-task wall-time and pose differences between two profiles."""
    a = json.loads(a_path.read_text(encoding="utf-8"))
    b = json.loads(b_path.read_text(encoding="utf-8"))
    a_tasks = {record["task"]: record for record in a["records"]}
    b_tasks = {record["task"]: record for record in b["records"]}
    print(f"{'task':26s} {'a wall':>8s} {'b wall':>8s} {'speedup':>8s} "
          f"{'dpose px':>9s} {'dscore':>8s}")
    speeds: List[float] = []
    for name in sorted(set(a_tasks) & set(b_tasks)):
        left, right = a_tasks[name], b_tasks[name]
        if "wall_ms" not in left or "wall_ms" not in right:
            print(f"{name[:26]:26s} {left.get('status')} / {right.get('status')}")
            continue
        speed = left["wall_ms"] / max(right["wall_ms"], 1e-6)
        speeds.append(speed)
        delta = ""
        dscore = ""
        if left["matches"] and right["matches"]:
            delta = f"{abs(left['matches'][0]['x'] - right['matches'][0]['x']):.3f}"
            dscore = f"{right['matches'][0]['score'] - left['matches'][0]['score']:+.4f}"
        print(f"{name[:26]:26s} {left['wall_ms']:8.0f} {right['wall_ms']:8.0f} "
              f"{speed:8.2f}x {delta:>9s} {dscore:>8s}")
    print(f"\nmedian speedup {statistics.median(speeds):.2f}x over {len(speeds)} tasks")
    print(f"total wall  a={a['summary']['wall_s']:.1f}s  b={b['summary']['wall_s']:.1f}s  "
          f"({a['summary']['wall_s'] / max(b['summary']['wall_s'], 1e-9):.2f}x)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="exported detection-data directory")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "output" / "detect_profile")
    parser.add_argument("--variant", default="baseline", choices=sorted(VARIANTS))
    parser.add_argument("--only", default="", help="substring of the task folder to keep")
    parser.add_argument("--limit", type=int, default=0, help="first N tasks only")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--memory-mb", type=int, default=2048,
                        help="max_worker_memory_bytes in MB (worker recycle threshold)")
    parser.add_argument("--label", default="", help="profile file name")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if not args.data:
        parser.error("--data is required")
    label = args.label or f"{args.variant}-w{args.max_workers}-m{args.memory_mb}"
    profile(args.data, args.out, args.variant, args.only, args.limit,
            args.max_workers, args.memory_mb, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
