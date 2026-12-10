"""Regenerate the checked-in V2 API reference from executable FastAPI schemas."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Tuple


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from measure_api.v2.app import create_app
from measure_api.v2.errors import ServiceError
from measure_api.v2.families import templates as template_family
from measure_api.v2.models import ServiceSettings
from measure_api.v2.registry import operations


def anchor(name: str) -> str:
    """Create a stable schema anchor.

    Args:
        name: Component name in the generated OpenAPI document.

    Returns:
        Lowercase identifier safe for a Markdown fragment.
    """
    return "schema-" + re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")


def schema_type(schema: Dict[str, Any]) -> str:
    """Render linked types without discarding nullable or union alternatives.

    Args:
        schema: One OpenAPI schema node.

    Returns:
        Markdown type description referencing component definitions.
    """
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        return f"[{name}](#{anchor(name)})"
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            separator = " or " if key != "allOf" else " and "
            return separator.join(schema_type(item) for item in schema[key])
    if "const" in schema:
        return "`" + json.dumps(schema["const"]) + "`"
    if "enum" in schema:
        return ", ".join("`" + json.dumps(item) + "`" for item in schema["enum"])
    kind = schema.get("type", "any")
    if kind == "array":
        return "array of " + schema_type(schema.get("items", {}))
    if kind == "object" and isinstance(schema.get("additionalProperties"), dict):
        return "map of " + schema_type(schema["additionalProperties"])
    return kind


def field_table(schema: Dict[str, Any]) -> str:
    """Render actual required fields, defaults and declared schema constraints.

    Args:
        schema: Object schema from FastAPI components.

    Returns:
        Markdown table of all immediate fields, with linked nested types.
    """
    lines = ["| Field | Type | Required | Default | Constraints / description |",
             "|---|---|---|---|---|"]
    required = set(schema.get("required", []))
    keys = ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum", "minLength",
            "maxLength", "minItems", "maxItems", "pattern", "format", "discriminator")
    for name, prop in schema.get("properties", {}).items():
        default = json.dumps(prop["default"]) if "default" in prop else "not declared"
        details = [f"{key}: {json.dumps(prop[key])}" for key in keys if key in prop]
        for union_key in ("anyOf", "oneOf", "allOf"):
            for index, variant in enumerate(prop.get(union_key, [])):
                details.extend(f"{union_key}[{index}] {key}: {json.dumps(variant[key])}"
                               for key in keys if key in variant)
        if prop.get("description"):
            details.append(prop["description"].replace("\n", " "))
        cells = [f"`{name}`", schema_type(prop), "yes" if name in required else "no",
                 f"`{default}`", "; ".join(details) or "—"]
        lines.append("| " + " | ".join(cell.replace("|", "&#124;") for cell in cells) + " |")
    return "\n".join(lines)


#: Human-readable meaning of every region-contract error detail, keyed by code.
#:
#: The keys are not authored here: generation checks them against
#: ``templates.REGION_ERROR_DETAIL_KEYS`` and the live validation payloads, so a
#: changed detail key fails generation instead of shipping stale documentation.
_DETAIL_MEANINGS: Dict[str, Dict[str, str]] = {
    "template.region_too_small": {
        "template": "`[width, height]` of the support (template)",
        "region": "`[width, height]` of the applied window (the requested region "
                  "or the derived expect window)",
        "minimum": "`[width, height]`; equal to `template`",
    },
    "template.region_outside": {
        "image": "`[width, height]` of the inspection image",
        "region": "`[x, y, width, height]` of the applied window (always the "
                  "requested region: a derived window is clamped inside the image)",
        "maximum": "`[max(0, image_width - x), max(0, image_height - y)]`; the "
                   "window that still fits at that origin (0 = no room)",
        "legacy_code": 'the deprecated alias `"template.search_outside"`',
    },
    "template.region_clipped": {
        "center": "`{x, y}` centre of the located support, in full image pixels",
        "region": "`{x, y, width, height}` of the applied window",
        "half_extent": "the larger of the two projected half-axes of the support's "
                       "axis-aligned bounding box at the located pose",
    },
}

_SUMMARIES: Dict[str, str] = {
    "template.region_too_small":
        "An explicit or derived window is smaller than the support in at least one axis.",
    "template.region_outside":
        "The window leaves the image. `maximum` is the window that still fits at that "
        "origin and is clamped to zero: `0` means no room remains in that axis.",
    "template.region_clipped":
        "With `on_clipped` at its default `\"reject\"`, a located support touches the "
        "applied window edge and the result is rejected as untrustworthy. "
        "`search.on_clipped=\"flag\"` keeps the HTTP 200 result and reports "
        "`diagnostics.search_plan.region_clipped=true`.",
}


def _payload_keys(trigger) -> Tuple[str, ...]:
    """Return one validation error's detail keys, proving the documented shape.

    Args:
        trigger: Callable expected to raise a region-contract ``ServiceError``.

    Returns:
        The detail keys in payload order.

    Raises:
        RuntimeError: The callable did not raise a region-contract error.
    """
    try:
        trigger()
    except ServiceError as error:
        return tuple(error.details)
    raise RuntimeError("Expected a region-contract ServiceError")


def _verified_detail_keys() -> Dict[str, Tuple[str, ...]]:
    """Return the declared detail keys after checking them against the code.

    Returns:
        ``{code: detail keys}`` exactly as declared by
        ``templates.REGION_ERROR_DETAIL_KEYS``.

    Raises:
        RuntimeError: The declared keys, the live validation payloads, or the
            documented meanings have drifted apart.
    """
    declared = dict(template_family.REGION_ERROR_DETAIL_KEYS)
    live = {
        "template.region_too_small": _payload_keys(
            lambda: template_family._validate_region(
                template_family.SearchRegion(x=0, y=0, width=1, height=1),
                100, 100, 10, 10)),
        "template.region_outside": _payload_keys(
            lambda: template_family._validate_region(
                template_family.SearchRegion(x=99, y=0, width=10, height=10),
                100, 100, 10, 10)),
    }
    for code, keys in live.items():
        if tuple(declared[code]) != keys:
            raise RuntimeError(
                f"{code}: declared detail keys {tuple(declared[code])} do not match "
                f"the live payload {keys}")
    implementation = (inspect.getsource(template_family._validate_region)
                      + inspect.getsource(template_family.match_template))
    for code, keys in declared.items():
        if f'"{code}"' not in implementation:
            raise RuntimeError(f"{code} is not raised by measure_api.v2.families.templates")
        documented = _DETAIL_MEANINGS.get(code)
        if documented is None or tuple(documented) != tuple(keys):
            raise RuntimeError(
                f"{code}: documented details "
                f"{None if documented is None else tuple(documented)} do not match "
                f"the implementation {tuple(keys)}")
    return declared


def error_catalogue_md() -> str:
    """Render the region-contract error catalogue from the implementation.

    Returns:
        Markdown section whose codes come from the templates constants and whose
        detail keys are validated against the live error payloads.
    """
    declared = _verified_detail_keys()
    lines = [
        "## Error catalogue: template search region contract",
        "",
        "Generated from `measure_api.v2.families.templates`: the codes and detail keys",
        "come from `REGION_ERROR_DETAIL_KEYS` and the live error payloads, so generation",
        "fails when the documentation drifts from the implementation. It documents the",
        "region contract from `docs/parameter-simplification-20261209.md` §2.5.",
        "",
        "| Code | HTTP | Details | Meaning |",
        "|---|---|---|---|",
    ]
    for code, keys in declared.items():
        details = "; ".join(f"`{key}`: {_DETAIL_MEANINGS[code][key]}" for key in keys)
        lines.append(f"| `{code}` | 422 | {details} | {_SUMMARIES[code]} |")
    legacy = template_family.REGION_OUTSIDE_LEGACY_CODE
    lines.append(
        f"| `{legacy}` | — | — | **Deprecated alias** of `template.region_outside`. "
        "The service emits only `template.region_outside`; it never sends two codes. "
        "Clients that still key on the historical token can discover it as "
        "`details.legacy_code` and should migrate to the new code or fall back to "
        "that field during the deprecation window. |")
    lines.extend([
        "",
        "`half_extent` is the **larger of the two projected half-axes of the support's",
        "axis-aligned bounding box at the located pose**. At zero rotation it equals",
        "`max(template_width, template_height) / 2`; under rotation it is larger and more",
        "conservative than that literal bound. The guard compares each axis separately,",
        "so a rotated support is covered conservatively and a support that is fully",
        "inside the window is not rejected.",
        "",
        "A window equal to the whole image is the unwindowed path: this holds both when",
        "`search.region` and `search.expect` are omitted and when a region equal to the",
        "whole image is supplied explicitly (the two are bit-for-bit equivalent, §3.6).",
        "It is never rejected by these size checks: when the support is larger than the",
        "image the engine answers HTTP 200 with `valid=false` and",
        "`reason=\"support_exceeds_search_area\"`, exactly as before the region contract.",
        "",
    ])
    return "\n".join(lines)


def render() -> Dict[str, str]:
    """Return the generated file texts keyed by repository-relative path.

    Returns:
        ``docs/v2-openapi.json`` and ``docs/v2-api-reference.md`` contents.
    """
    with TemporaryDirectory() as folder:
        app = create_app(ServiceSettings(shared_roots={"exchange": Path(folder)}))
        document = app.openapi()
    destination = REPOSITORY / "docs"
    schemas = document["components"]["schemas"]
    manifest = json.loads((destination / "v2-required-routes.json").read_text())
    registry = {"/api/v2" + op.path: op for op in operations().values()}
    lines = [
        "# V2 API field reference", "",
        "Generated by `python docs/v2/generate_reference.py` from the executable FastAPI contract.",
        "Use [the upstream integration guide](v2-upstream-api.md) for lifecycle, file ownership,",
        "semantic rules and runnable examples. The [OpenAPI snapshot](v2-openapi.json) contains",
        "complete nested schemas; fetch `/api/v2/openapi.json` from the deployed service to verify",
        "its version. Model validators impose additional rules described in the guide/family docs.",
        "A nullable field can still be required. `not declared` means the schema has no literal",
        "default, including fields initialized by server-side factories; it is not a sent value.",
        "Defaults and constraints below come directly from the schema rather than inferred values.",
        "Calculation responses wrap their result in OperationResponse;",
        "inspect both state and validity.",
        "", "## Route index", "",
        f"{len(manifest)} required routes, including {len(registry)} calculation operations.",
        "Documentation/schema endpoints are served by FastAPI but excluded from its paths list.",
        "", "| Family | Method | Route | Calculation ID |", "|---|---|---|---|",
    ]
    for item in manifest:
        op = registry.get(item["path"])
        link = "route-" + re.sub(r"[^a-z0-9]+", "-", item["path"].lower()).strip("-")
        lines.append(f"| {item['family']} | {item['method']} | "
                     f"[`{item['path']}`](#{link}) | `{op.operation_id if op else '—'}` |")
    lines.extend(["", "## Endpoint contracts", ""])
    for item in manifest:
        path = item["path"]
        link = "route-" + re.sub(r"[^a-z0-9]+", "-", path.lower()).strip("-")
        lines.extend([f'<a id="{link}"></a>', "", f"### {item['method']} `{path}`", ""])
        if path in registry:
            op = registry[path]
            api = document["paths"][path]["post"]
            request = api["requestBody"]["content"]["application/json"]["schema"]
            response = api["responses"]["200"]["content"]["application/json"]["schema"]
            lines.extend([op.summary + ".", "", f"Calculation ID: `{op.operation_id}`.", "",
                          f"Request: {schema_type(request)}. Response: {schema_type(response)}.",
                          "", "Named output ports (for recipe bindings):", "",
                          "```json", json.dumps(op.output_ports, indent=2), "```", "",
                          "Scheduling, errors and 200/202 behavior follow the shared guide.", ""])
        elif path.endswith("/docs"):
            lines.extend(["Returns Swagger UI HTML, not an operation or JSON result.", ""])
        elif path.endswith("/openapi.json"):
            lines.extend(["Returns the OpenAPI 3.1 schema without an operation envelope.", ""])
        else:
            normalized = path.replace("{id}", "{identity}")
            api = document["paths"][normalized][item["method"].lower()]
            lines.extend(["Control/discovery route; see the shared guide for semantics.", ""])
            if api.get("parameters"):
                lines.extend(["| Parameter | In | Type | Required | Default |",
                              "|---|---|---|---|---|"])
                for param in api["parameters"]:
                    prop = param["schema"]
                    lines.append(f"| `{param['name']}` | {param['in']} | {schema_type(prop)} | "
                                 f"{param.get('required', False)} | "
                                 f"`{json.dumps(prop.get('default'))}` |")
                lines.append("")
            response = api["responses"]["200"]["content"]["application/json"]["schema"]
            lines.extend([f"HTTP 200 schema: {schema_type(response)}.", ""])
    lines.extend(["## Schema catalog", "",
                  "Fields are immediate JSON properties; linked models describe nested values.",
                  "Strict typed models reject unknown fields and non-finite numeric values.", ""])
    for name, schema in sorted(schemas.items()):
        lines.extend([f'<a id="{anchor(name)}"></a>', "", f"### {name}", ""])
        if schema.get("description"):
            lines.extend([schema["description"], ""])
        if schema.get("properties"):
            lines.extend([field_table(schema), ""])
        else:
            lines.extend([schema_type(schema), ""])
    lines.append(error_catalogue_md())
    return {
        "docs/v2-openapi.json": json.dumps(
            document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        "docs/v2-api-reference.md": "\n".join(lines),
    }


def main(argv: List[str] | None = None) -> int:
    """Export schemas and a linked reference without starting workers or accessing assets.

    Args:
        argv: Optional command-line arguments; process arguments are used when omitted.

    Returns:
        ``0`` on success, or ``1`` with ``--check`` when a checked-in file is stale.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true",
        help="exit 1 if the checked-in generated files differ from this run",
    )
    args = parser.parse_args(argv)
    rendered = render()
    stale = []
    for name, text in rendered.items():
        path = REPOSITORY / name
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == text:
            continue
        if args.check:
            stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
    if args.check:
        if stale:
            print("Generated docs are STALE: " + ", ".join(stale), file=sys.stderr)
            return 1
        print("Generated docs are up to date.")
        return 0
    print("Regenerated " + ", ".join(rendered) + ".")
    return 0


if __name__ == "__main__":
    sys.exit(main())