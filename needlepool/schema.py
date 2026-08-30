"""Flatten JSON Schema into the narrow dialect Needle's grammar compiles.

Needle builds a byte-level grammar from the declared schema. That grammar is
deliberately simple, and two very common JSON-Schema idioms defeat it:

  * Pydantic renders `Optional[str]` as `anyOf: [{type: string}, {type: null}]`
    and hangs the constraints off the *inner* branch. A grammar built from the
    outer node sees no pattern and no enum, so every constraint you carefully
    declared is silently lost.
  * `title` and `default` keys are pure overhead. On a 224-token budget,
    `"title": "Has Attachment"` on every field is the difference between a
    toolset that fits and one that does not.

So everything -- contracts and MCP tools alike -- goes through here first.
Measured on the shipped contracts, flattening alone cuts `MailQuery` from 380
tokens to well under half that, which is what makes a five-tool role possible
at all.
"""

from __future__ import annotations

from typing import Any

# Keys the grammar can act on. Everything else is dropped.
_KEEP = {
    "string": ("type", "description", "enum", "const", "pattern", "format",
               "minLength", "maxLength"),
    "integer": ("type", "description", "enum", "const", "minimum", "maximum",
                "exclusiveMinimum", "exclusiveMaximum", "multipleOf"),
    "number": ("type", "description", "enum", "const", "minimum", "maximum",
               "exclusiveMinimum", "exclusiveMaximum", "multipleOf"),
    "boolean": ("type", "description", "const"),
    "array": ("type", "description", "items", "minItems", "maxItems", "uniqueItems"),
    "object": ("type", "description", "properties", "required"),
}

_DROP_ALWAYS = ("title", "default", "$schema", "additionalProperties", "examples",
                "deprecated", "readOnly", "writeOnly")


def flatten_property(spec: Any, defs: dict | None = None, depth: int = 0,
                     max_depth: int = 1) -> dict:
    """One property node -> a flat, grammar-friendly spec."""
    if not isinstance(spec, dict):
        return {"type": "string"}
    defs = defs or {}
    spec = _resolve(spec, defs)

    # Optional[X] / Union: keep the single non-null branch and hoist its keys.
    for combinator in ("anyOf", "oneOf", "allOf"):
        if combinator in spec:
            branches = [_resolve(b, defs) for b in spec[combinator]
                        if isinstance(b, dict) and b.get("type") != "null"]
            outer = {k: v for k, v in spec.items() if k != combinator}
            spec = {**(branches[0] if branches else {"type": "string"}), **outer}
            spec.pop(combinator, None)

    kind = spec.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    if not kind:
        if "enum" in spec and spec["enum"]:
            kind = {str: "string", int: "integer", float: "number",
                    bool: "boolean"}.get(type(spec["enum"][0]), "string")
        else:
            kind = "string"

    keep = _KEEP.get(kind, _KEEP["string"])
    out: dict[str, Any] = {}
    for key in keep:
        if key in spec:
            out[key] = spec[key]
    out["type"] = kind

    if kind == "array":
        items = spec.get("items")
        out["items"] = (flatten_property(items, defs, depth + 1, max_depth)
                        if isinstance(items, dict) else {"type": "string"})
    elif kind == "object":
        if depth >= max_depth:
            return {"type": "object"} | ({"description": out["description"]}
                                         if "description" in out else {})
        props = {k: flatten_property(v, defs, depth + 1, max_depth)
                 for k, v in (spec.get("properties") or {}).items()}
        out["properties"] = props
        required = [r for r in (spec.get("required") or []) if r in props]
        if required:
            out["required"] = required
        else:
            out.pop("required", None)

    # type first reads better in the rendered prompt and costs nothing.
    ordered = {"type": out.pop("type")}
    ordered.update(out)
    return ordered


def flatten_parameters(raw: dict, *, max_depth: int = 1) -> dict:
    """A whole `parameters` object, with `$defs` inlined and dropped."""
    defs = raw.get("$defs") or raw.get("definitions") or {}
    props = {name: flatten_property(spec, defs, 0, max_depth)
             for name, spec in (raw.get("properties") or {}).items()}
    out: dict[str, Any] = {"type": "object", "properties": props}
    required = [r for r in (raw.get("required") or []) if r in props]
    if required:
        out["required"] = required
    return out


def _resolve(spec: dict, defs: dict) -> dict:
    ref = spec.get("$ref")
    if not isinstance(ref, str):
        return {k: v for k, v in spec.items() if k not in _DROP_ALWAYS}
    target = defs.get(ref.rsplit("/", 1)[-1])
    merged = dict(target) if isinstance(target, dict) else {}
    merged.update({k: v for k, v in spec.items() if k != "$ref"})
    return {k: v for k, v in merged.items() if k not in _DROP_ALWAYS}
