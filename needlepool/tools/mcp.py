"""MCP bridge: expose Model Context Protocol servers as Needle tools.

The hard part is not the transport, it is the *schema*. MCP tool definitions
are written for frontier models with 100k-token contexts: long prose
descriptions, deep `$ref` chains, unions, `additionalProperties`. Needle has a
224-token working budget and a byte-level grammar compiled from the schema.
Handing an MCP schema to Needle unmodified either blows the window or produces
a grammar the model cannot navigate.

So `narrow_schema()` does a deliberate, lossy translation:

  * flattens `$ref` / `$defs` one level and drops deeper nesting,
  * keeps every constraint the grammar can enforce (enum, pattern, bounds,
    lengths) because those are free accuracy,
  * discards constraints it cannot (oneOf, allOf, additionalProperties),
  * clips descriptions to a token budget, longest-first,
  * reports exactly what it dropped, so the loss is visible rather than silent.

Anything dropped is re-checked in the driver after decoding, against the
original schema -- the grammar narrows, validation restores.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..budget import count_tokens
from .registry import Tool, ToolError

# --------------------------------------------------------------------------
# Schema narrowing
# --------------------------------------------------------------------------

_KEEP_STRING = ("enum", "const", "pattern", "format", "minLength", "maxLength")
_KEEP_NUMBER = ("enum", "const", "minimum", "maximum", "exclusiveMinimum",
                "exclusiveMaximum", "multipleOf")
_KEEP_ARRAY = ("minItems", "maxItems", "uniqueItems")


@dataclass
class NarrowResult:
    schema: dict
    dropped: list[str] = field(default_factory=list)
    tokens: int = 0

    @property
    def lossy(self) -> bool:
        return bool(self.dropped)


def narrow_schema(mcp_tool: dict, *, max_tokens: int = 90,
                  max_desc_chars: int = 90, max_properties: int = 8) -> NarrowResult:
    """MCP tool definition -> a Needle-safe tool schema."""
    name = mcp_tool.get("name") or "tool"
    raw_params = mcp_tool.get("inputSchema") or mcp_tool.get("input_schema") or {}
    defs = raw_params.get("$defs") or raw_params.get("definitions") or {}
    dropped: list[str] = []

    props_in: dict[str, Any] = raw_params.get("properties", {}) or {}
    required_in: list[str] = list(raw_params.get("required", []) or [])

    props: dict[str, Any] = {}
    for key, spec in props_in.items():
        narrowed = _narrow_property(spec, defs, dropped, key, max_desc_chars)
        if narrowed is not None:
            props[key] = narrowed
        else:
            dropped.append(f"{key}: unsupported shape")

    # Required fields win the budget; optional ones are trimmed first.
    if len(props) > max_properties:
        ordered = ([k for k in props if k in required_in]
                   + [k for k in props if k not in required_in])
        for key in ordered[max_properties:]:
            props.pop(key, None)
            dropped.append(f"{key}: over property budget")

    schema: dict[str, Any] = {"name": name}
    desc = _clip(mcp_tool.get("description", ""), max_desc_chars * 2)
    if desc:
        schema["description"] = desc
    params: dict[str, Any] = {"type": "object", "properties": props}
    required = [r for r in required_in if r in props]
    if required:
        params["required"] = required
    schema["parameters"] = params

    # Fit the window in three escalating steps. Descriptions go first because
    # they cost the most and the tool name usually carries the meaning; then
    # optional properties, because an argument the model cannot see is at least
    # an argument it cannot get wrong; required properties are never dropped.
    def size() -> int:
        return count_tokens(json.dumps(schema, separators=(",", ":")))

    tokens = size()
    while tokens > max_tokens:
        target = _longest_description(schema)
        if target is None:
            break
        holder, key, text = target
        if len(text) <= 24:
            holder.pop(key)
            dropped.append("dropped a description entirely to fit the window")
        else:
            holder[key] = _clip(text, max(24, int(len(text) * 0.6)))
        tokens = size()

    while tokens > max_tokens:
        optional = [k for k in schema["parameters"]["properties"]
                    if k not in schema["parameters"].get("required", [])]
        if not optional:
            dropped.append(
                f"still {tokens} tokens with only required fields left; this tool "
                f"cannot fit a {max_tokens}-token budget -- give it its own role "
                f"or wrap it behind a narrower one")
            break
        victim = max(optional, key=lambda k: count_tokens(
            json.dumps(schema["parameters"]["properties"][k], separators=(",", ":"))))
        schema["parameters"]["properties"].pop(victim)
        dropped.append(f"{victim}: dropped to fit the window")
        tokens = size()

    return NarrowResult(schema, dropped, tokens)


def _narrow_property(spec: Any, defs: dict, dropped: list[str], key: str,
                     max_desc: int, depth: int = 0) -> dict | None:
    if not isinstance(spec, dict):
        return None
    spec = _resolve_ref(spec, defs)

    for combinator in ("oneOf", "allOf", "anyOf"):
        if combinator in spec:
            branches = [b for b in spec[combinator] if isinstance(b, dict)]
            non_null = [b for b in branches if b.get("type") != "null"]
            if len(non_null) == 1:
                spec = {**{k: v for k, v in spec.items() if k != combinator},
                        **_resolve_ref(non_null[0], defs)}
            else:
                dropped.append(f"{key}: {combinator} collapsed to first branch")
                spec = {**{k: v for k, v in spec.items() if k != combinator},
                        **(_resolve_ref(non_null[0], defs) if non_null else {"type": "string"})}

    kind = spec.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    if kind is None:
        kind = "string" if "enum" not in spec else type(spec["enum"][0]).__name__
        kind = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}.get(kind, kind)

    out: dict[str, Any] = {"type": kind}
    desc = _clip(spec.get("description", ""), max_desc)
    if desc:
        out["description"] = desc

    if kind == "string":
        keep = _KEEP_STRING
    elif kind in ("integer", "number"):
        keep = _KEEP_NUMBER
    elif kind == "array":
        keep = _KEEP_ARRAY
    elif kind == "boolean":
        keep = ("const",)
    elif kind == "object":
        if depth >= 1:
            dropped.append(f"{key}: nested object flattened to free-form object")
            return {"type": "object"}
        sub_props = {}
        for sk, sv in (spec.get("properties") or {}).items():
            narrowed = _narrow_property(sv, defs, dropped, f"{key}.{sk}", max_desc, depth + 1)
            if narrowed is not None:
                sub_props[sk] = narrowed
        out["properties"] = sub_props
        sub_req = [r for r in (spec.get("required") or []) if r in sub_props]
        if sub_req:
            out["required"] = sub_req
        return out
    else:
        keep = ()

    for k in keep:
        if k in spec:
            out[k] = spec[k]

    if kind == "array":
        items = spec.get("items")
        narrowed = _narrow_property(items, defs, dropped, f"{key}[]", max_desc, depth + 1) \
            if isinstance(items, dict) else None
        out["items"] = narrowed or {"type": "string"}

    for unsupported in ("additionalProperties", "patternProperties", "not", "if", "then"):
        if unsupported in spec:
            dropped.append(f"{key}: dropped {unsupported}")
    return out


def _resolve_ref(spec: dict, defs: dict) -> dict:
    ref = spec.get("$ref")
    if not ref or not isinstance(ref, str):
        return spec
    name = ref.rsplit("/", 1)[-1]
    target = defs.get(name)
    if not isinstance(target, dict):
        return {k: v for k, v in spec.items() if k != "$ref"}
    merged = dict(target)
    merged.update({k: v for k, v in spec.items() if k != "$ref"})
    return merged


def _longest_description(schema: dict) -> tuple[dict, str, str] | None:
    best: tuple[dict, str, str] | None = None
    stack: list[Any] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            text = node.get("description")
            if isinstance(text, str) and (best is None or len(text) > len(best[2])):
                best = (node, "description", text)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return best


def _clip(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= n:
        return text
    cut = text[:n]
    if " " in cut[int(n * 0.6):]:
        cut = cut[:cut.rfind(" ")]
    return cut.rstrip(" ,.;:") + "."


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------


@dataclass
class MCPServerSpec:
    """How to reach one MCP server.

    stdio:  command + args (a local process, e.g. an Obsidian or filesystem server)
    http:   url (a streamable-HTTP server)
    """

    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    include: tuple[str, ...] = ()        # allowlist of tool names; empty = all
    exclude: tuple[str, ...] = ()
    side_effect_tools: tuple[str, ...] = ()
    max_tool_tokens: int = 90

    @property
    def transport(self) -> str:
        return "http" if self.url else "stdio"


class MCPBridge:
    """Connects to MCP servers, narrows their tools, and exposes them as Tools.

    One bridge instance owns its own asyncio sessions. Tool invocation is
    async; the registry awaits it, and the driver's deadline still applies --
    an MCP server that hangs must not hold a voice turn open.
    """

    def __init__(self, servers: Iterable[MCPServerSpec] = (), *, timeout_s: float = 20.0):
        self.servers = list(servers)
        self.timeout_s = timeout_s
        self._sessions: dict[str, Any] = {}
        self._stack = None
        self._raw_schemas: dict[str, dict] = {}     # tool name -> original MCP schema
        self.narrowing: dict[str, NarrowResult] = {}

    # -- lifecycle

    async def connect(self) -> None:
        try:
            from contextlib import AsyncExitStack

            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover
            raise ToolError(
                "MCP support needs the `mcp` package: pip install 'needlepool[mcp]'") from exc

        from contextlib import AsyncExitStack

        self._stack = AsyncExitStack()
        await self._stack.__aenter__()

        for spec in self.servers:
            if spec.transport == "http":
                from mcp.client.streamable_http import streamablehttp_client

                read, write, _ = await self._stack.enter_async_context(
                    streamablehttp_client(spec.url))
            else:
                from mcp import StdioServerParameters
                from mcp.client.stdio import stdio_client

                params = StdioServerParameters(command=spec.command, args=spec.args,
                                               env=spec.env or None)
                read, write = await self._stack.enter_async_context(stdio_client(params))
            from mcp import ClientSession

            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._sessions[spec.name] = session

    async def close(self) -> None:
        if self._stack is not None:
            await self._stack.__aexit__(None, None, None)
            self._stack = None
        self._sessions.clear()

    async def __aenter__(self) -> "MCPBridge":
        await self.connect()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    # -- discovery

    async def tools(self) -> list[Tool]:
        out: list[Tool] = []
        for spec in self.servers:
            session = self._sessions.get(spec.name)
            if session is None:
                continue
            listing = await session.list_tools()
            for item in listing.tools:
                if spec.include and item.name not in spec.include:
                    continue
                if item.name in spec.exclude:
                    continue
                raw = {"name": item.name, "description": item.description or "",
                       "inputSchema": item.inputSchema or {}}
                qualified = f"{spec.name}_{item.name}"[:48]
                narrowed = narrow_schema(raw, max_tokens=spec.max_tool_tokens)
                narrowed.schema["name"] = qualified
                self._raw_schemas[qualified] = raw
                self.narrowing[qualified] = narrowed
                out.append(Tool(
                    name=qualified,
                    schema=narrowed.schema,
                    invoke=self._invoker(spec.name, item.name),
                    origin=f"mcp:{spec.name}",
                    side_effects=item.name in spec.side_effect_tools,
                    tags=("mcp", spec.name),
                ))
        return out

    def raw_schema(self, qualified_name: str) -> dict:
        """The original, un-narrowed MCP schema -- used by the driver to
        re-validate a decoded call against constraints the grammar dropped."""
        return self._raw_schemas.get(qualified_name, {})

    def loss_report(self) -> list[tuple[str, int, list[str]]]:
        return sorted(
            ((name, r.tokens, r.dropped) for name, r in self.narrowing.items() if r.lossy),
            key=lambda row: -len(row[2]),
        )

    # -- invocation

    def _invoker(self, server: str, tool_name: str):
        async def call(**arguments):
            session = self._sessions.get(server)
            if session is None:
                raise ToolError(f"MCP server {server!r} is not connected")
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments), timeout=self.timeout_s)
            return _flatten_mcp_result(result)

        return call


def _flatten_mcp_result(result: Any) -> Any:
    """MCP returns content blocks; the driver wants something digestible."""
    content = getattr(result, "content", None)
    if content is None:
        return result
    parts: list[Any] = []
    for block in content:
        text = getattr(block, "text", None)
        if text is not None:
            try:
                parts.append(json.loads(text))
            except (ValueError, TypeError):
                parts.append(text)
            continue
        data = getattr(block, "data", None)
        if data is not None:
            parts.append({"type": getattr(block, "type", "blob"),
                          "bytes": len(data) if isinstance(data, (bytes, str)) else None})
    if getattr(result, "isError", False):
        return {"error": parts[0] if parts else "mcp tool reported an error"}
    if len(parts) == 1:
        return parts[0]
    return parts
