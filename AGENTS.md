# Repository Guidelines

## Project Structure & Module Organization

```
.
├── measure/                    # Unified measurement engine (imports no GUI/API)
│   ├── __init__.py             # Module initialization, exports main classes
│   ├── constants.py            # Constants (EPS, etc.)
│   ├── signal_ops.py           # Signal processing utilities
│   ├── transforms.py           # Coordinate transformations
│   ├── viz.py                  # Visualization helpers
│   ├── geometric_fits.py       # Reusable line/circle least-squares fits
│   ├── measure1D.py            # 1-D edge detection (Halcon1DMeasure)
│   ├── measure2D.py            # 2-D fit: lines, circles, rectangles
│   ├── measure_calibration.py  # Camera & stereo‑rig calibration
│   ├── pixel_calibration.py    # Scale / mm-per-pixel calibration
│   ├── measure_template.py     # Template‑based matching (TemplatePoint)
│   ├── measure_workflow.py     # Orchestrated measurement workflow
│   ├── multi_target_workflow.py # THE multi-target engine (only implementation)
│   ├── object_specs.py         # Single registry for all 11 object types
│   ├── alignment.py            # AlignmentStrategy: pluggable ROI locators
│   ├── obb_source.py           # OBB detection primitives (no ML dependency)
│   ├── rectify.py              # Pure geometry: crop_and_straighten, affine maps
│   ├── result_format.py        # Result formatting shared by GUI and API layers
│   ├── pick_api.py             # 3-axis gantry pick: vision + offset + locate
│   ├── pick_artifacts.py       # Debug run dirs, annotations, manifests, ZIP
│   └── pick_replay.py          # Offline replay CLI for pick debug runs
├── measure_obb/                # Detector adapters (import ML runtimes; NOT imported by measure/)
│   └── ultralytics_source.py   # YOLO-OBB adapter implementing measure.obb_source.ObbSource
├── run_gui.py                  # GUI entry point
├── measure_gui/                # tkinter / OpenCV GUI panels
│   ├── app.py, template_view.py, image_canvas.py, tool_panel.py,
│   ├── project_manager.py, result_panel.py, calibration_dialog.py, dialogs.py
│   └── alignment.py, multi_target.py, utils.py    # thin shims over measure/*
├── measure_api/                # HTTP APIs — see "APIs" below
│   ├── server.py, project.py, quality.py, schemas.py, visualizer.py   # v1
│   ├── v2/                     # stateless FastAPI service (operation families)
│   ├── pick_server.py          # 3-axis gantry pick service (/api/v1/*)
│   ├── PICK_API.md             # pick service contract + artifact layout
│   ├── PICK_MODULE_GUIDE.md    # colleague walkthrough + troubleshooting
│   └── measure-api/SKILL.md    # agent-facing docs + references/
├── scripts/                    # migrate_models_to_manifest.py, gen_api_reference.py, …
├── tests/                      # Pytest test suite (+ tests/v2 for the FastAPI service)
│   └── conftest.py             # Shared fixtures (headless mode, output dirs)
├── data/sample/                # Sample images for testing (gitignored)
└── output/                     # Generated test outputs (gitignored)
```

## APIs

Three HTTP surfaces coexist and are **not interchangeable**:

- **v1** — `measure_api/server.py`: Flask, stateful sessions under `/api/session/*`,
  persists `config.json` + `template.npz` + `reference.png`.
- **v2** — `measure_api/v2/`: FastAPI, **stateless** atomic operations under `/api/v2/*`,
  organised as operation families with typed port compatibility. Its authoritative contract
  is `docs/v2-openapi.json` (`docs/v2-api-reference.md` for field-level detail).
- **gantry pick** — `measure_api/pick_server.py`: stateless FastAPI service for a
  three-axis gantry, under `/api/v1/*` on port 8100. It is **not** the legacy v1 API;
  the shared prefix is historical. Contract: [`measure_api/PICK_API.md`](measure_api/PICK_API.md).

None of the three imports `measure_gui`; all use the shared `measure/` engine. Before working
on anything that crosses v1/v2, read
[`measure_api/measure-api/references/v1-v2-divergence.md`](measure_api/measure-api/references/v1-v2-divergence.md)
— where they disagree, known shared defects, and undecided ownership questions.

### Gantry pick service (camera-on-arm)

`measure_api/pick_server.py` is a separate stateless FastAPI service for a
three-axis gantry; it is not v1 or v2. Core math lives in
`measure/pick_api.py`, debug artifacts in `measure/pick_artifacts.py`, and
offline replay in `measure/pick_replay.py`. The full contract, request/response
examples, artifact layout and replay instructions are in
[`measure_api/PICK_API.md`](measure_api/PICK_API.md); read that first when
integrating with the equipment software.  The colleague-facing walkthrough
(workflow, field semantics, troubleshooting) is
[`measure_api/PICK_MODULE_GUIDE.md`](measure_api/PICK_MODULE_GUIDE.md).

- All three business calls are `application/json` and take **no image**: target
  detection belongs to the caller (v1 measurement API, v2
  `measurements.circles`, or the equipment's own recipe), which passes the
  sub-pixel centre as `(u, v)`.
- `POST /api/v1/calibrate/vision` takes `image_size` + `image_points` +
  `robot_points` and returns the 3x3 matrix plus `rms_px`/`rms_mm`/`warnings`;
  `POST /api/v1/calibrate/offset` takes place/centre pose samples and returns a
  3x3 offset transform (translation with one sample or when translation
  explains the data; `model=affine` fits a linear part from 4+ samples, with
  `effective_model`/`rms_mm` diagnostics); `POST /api/v1/locate` takes
  `image_uv`, `image_size`, the current flange XY and both matrices and returns
  `camera_center_xy` / `gripper_xy` / `delta_xy` / `gripper_delta_xy`.
- Points are validated against `image_size` (`400 point_out_of_image`), which
  catches a `(row, col)` swap. XY only; Z is ignored. The service never talks
  to the robot/PLC.
- The service is stateless: no `pick_recipe.json` and no `/status`. The
  software stores both matrices and passes them back to `/locate`.
- Global debug switch: `GET/PUT /api/v1/debug`. Debug **on** writes a
  self-contained `data/pick_runs/<run_id>/` with `inputs.json`, `result.json`,
  `manifest.json` and, for vision runs, `points.json`; debug **off** writes no
  per-call files.
- Read artifacts with `GET /api/v1/runs`, `GET /api/v1/runs/{id}`,
  `GET /api/v1/runs/{id}/archive` and `/files/{id}/...`.
- Run with `python -m measure_api.pick_server` (default `127.0.0.1:8100`);
  tests with `pytest tests/test_pick_*.py -q`.

Model assets taught by the GUI use manifest contract 3.1 (`manifest.json` + `reference.npy`
+ derived `workflow.npz`); legacy single-file `.npz` models upgrade automatically on open,
and 3.0 assets load unchanged. Detector-based localisation (`alignment.mode == "obb"`) writes
no template cache and records the detector's identity in `roi_state.model_ref`; the detector
itself is injected at run time, so `measure/` never imports torch.

Multi-point alignment (`alignment.mode == "multi_point"`) stores its control units as
**rectangles** in `alignment.roi_state.control_points` — `center_row`/`center_col`,
`height`/`width`, `angle_deg`, each with its own score threshold, angle range, search radius
and preprocessing, plus an optional inclusion mask painted on the support — expressed in
**straightened-patch** coordinates (use
`measure.alignment.reference_box_to_patch` when converting what the operator drew). The solver
is a *similarity*, not a general affine, and it degrades to the rigid patch when fewer than
three regions match; `AlignResult.alignment_refined` reports that. Rules, parameter semantics
and failure modes: [`docs/multi-point-alignment.md`](docs/multi-point-alignment.md).

The `measure/` package consolidates all measurement-related code into a single, portable module. It includes:
- **Core utilities**: constants, signal processing, coordinate transforms, visualization
- **1D measurement**: Halcon-style 1D edge detection
- **2D measurement**: Line, circle, and rectangle fitting
- **Calibration**: Camera and stereo rig calibration
- **Template matching**: Point-based template matching with subpixel refinement
- **Workflow**: Composable measurement workflow system
- **Multi-target**: Multi-target detection and measurement pipeline

Import examples:
```python
from measure import Halcon1DMeasure, LineMeasureObject, CircleMeasureObject
from measure import CameraCalibration, StereoRigCalibration
from measure import TemplatePoint, DistanceMeasure
from measure import MeasurementWorkflow, MultiTargetWorkflow
```
| Command | Purpose |
|---|---|
| `python run_gui.py` | Launch the measurement GUI application. |
| `pytest` | Run the full test suite. |
| `pytest --headless` | Run tests without `cv2.imshow` pop‑ups (default in `pyproject.toml`). |
| `pytest tests/test_1d_measure.py -v` | Run a specific test file with verbose output. |
| `pytest -k test_fit_circle` | Run tests matching a keyword expression. |
| `python -m measure_api.pick_server` | Start the gantry pick HTTP service (port 8100). |
| `pytest tests/test_pick_*.py -q` | Run the pick API/artifact/HTTP tests. |
| `python -m measure_api.v2.gui_conversion <model_dir> <out_dir> --run` | Convert a GUI model asset into a bundle `POST /api/v2/runs` accepts. |

Tests write visual output to `tests/output/<test_name>/`. All test artifacts are gitignored.

## Template Matching: the Search ROI Must Reach the Taught Click Point

`TemplatePoint.measure()` can only report centres inside
`[roi_x1 + half, roi_x2 - half] × [roi_y1 + half, roi_y2 - half]`
(`half = template_size / 2`). If the taught click point lies outside that
window, `cv2.matchTemplate` pins the correlation peak to the ROI border: the
score drops (e.g. 1.000 → 0.964), the centre is offset by a fixed amount, and
a two-point distance becomes systematically biased. Nothing errors — the
result looks plausible and just fails later on a distance tolerance.

Real incident (bottle-neck alignment, 2026-10): template A was taught at
x=670 with `template_size=1200`, so its left edge is x=70, but the request ROI
started at `x1=92`. A was pinned at x=692 (= 92 + 600) in every frame, the
measured distance came out ~2291 px against a taught reference of 2314 px
(deviation ≈ -23 px vs 8 px tolerance), all 9 frames were rejected and the
session failed with `no valid alignment frame found`. The part itself measured
fine — widening the ROI to `x1=0` restored 2314.0 px and deviation ≤ 0.76 px.
The reference distance is derived from the taught click points, so it is
unreachable while the ROI clips them.

Triage checklist:

- matched centre exactly equals `roi_x1 + half` (or the mirrored
  right/top/bottom bound) in **every** frame → pinned peak, not part motion;
- score visibly below what the same template scores on the teach image;
- constant deviation across all frames → configuration problem, not a
  part/scale difference (the teach image reproduces the same bias).

Detection shipped with the engine:

- `TemplatePoint.measure()` returns a `diagnostics` dict with `search_clip`,
  `clip_sides`, `reachable_center_range` and the effective `search_region`
  (multi-target matches carry their own `diagnostics`);
- `measure.check_roi_covers_template(roi_xyxy, click_col, click_row,
  template_size, margin=...)` returns `left/right/top/bottom` issues and is
  meant for model-save and request-build validation (keep a margin, e.g.
  50 px, not just the bare `half`).

Fix the configuration: widen the ROI to at least `click ± half` (incident:
`x1 ≤ 70`). Do not loosen the distance tolerance and do not move the click
points away from the physical feature — the reference distance is defined by
them.

**Do not confuse that with the teach box.** `TemplatePoint` crops its support
from the *reference image* and stage 1 correlates against the whole frame, so the
taught box does not clip the search. The GUI's `template_roi_issues()` therefore
checks only (a) the template centre lies inside the taught box and (b) the square
support fits inside the reference image. It must **not** require a rectangular
box to contain the square support: the support side is `int(max(h, w))` by
construction, so every non-square box is narrower on the short axis (a
831.8 x 828.1 box overhangs 1.45 px per side) and that check fired on every save
until it was removed.

## Coding Style & Naming Conventions

- **Language:** Python 3.9+.
- **Indentation:** 4 spaces; no tabs.
- **Naming:**
  - `PascalCase` for classes and test classes.
  - `snake_case` for functions, methods, and variables.
  - `UPPER_SNAKE_CASE` for module‑level constants.
- **Docstrings:** Google style (triple‑double‑quoted, with `Args:`, `Returns:` sections).
- **Imports:** Group order: standard library → third‑party → local. Separate groups with a blank line.
- **Type hints:** Required for public function signatures; encouraged internally.
- **Line length:** ≤ 100 characters (flake8 convention).

## Testing Guidelines

- **Framework:** pytest (configured in `pyproject.toml`).
- **Location:** All tests live under `tests/`, named `test_<module>.py`.
- **Naming:** Test classes are `Test<ClassName>`; test functions are `test_<behavior>`.
- **Fixtures:** Shared fixtures go in `tests/conftest.py`. The `test_output_dir` fixture creates a per‑test output directory automatically.
- **Coverage:** Aim for edge‑case coverage on fitting algorithms (e.g., degenerate point sets, empty inputs, extreme aspect ratios). Run with `pytest --cov=.` to check coverage.
- **Headless mode:** Tests must never block on GUI calls. Use the `display_or_save()` helper from `conftest.py` for any visual output.

## Commit & Pull Request Guidelines

This project uses [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add visibility toggle (☑/☐) for each measurement tool
fix: correct circle measurement rectangle orientation
refactor(phase5): test infrastructure overhaul — remove pop‑ups, unify output
test: add calibration module tests (30 tests)
```

- Use scopes like `(phaseN)`, `(gui)`, or `(calibration)` when the change is scoped to a specific area.
- Keep the description imperative and concise (fifty‑character title preferred).
- If the PR closes an issue, reference it in the body: `Closes #123`.
- A PR description should summarize *what* changed and *why*. Include screenshots for any visual or GUI change.

## Agent‑Specific Instructions

This repository contains `.agents/`, `.mimocode/`, and `.claude/` directories that store per‑agent guidance and plans. When making changes:

- **Read first:** Check `CLAUDE.md` before editing any source file — it captures project conventions and current phase context.
- **Simulate before write:** For refactoring or core algorithm changes, prefer writing a focused test to validate behavior before modifying production code.
- **Output hygiene:** Never commit test artifacts (they are already gitignored). Place generated images in `output/` or `tests/output/`.
- **Language:** Keep commit messages and documentation in English. Inline comments and public docstrings should be English; internal implementation notes may use Chinese where it aids clarity.
