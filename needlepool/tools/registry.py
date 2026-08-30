"""One catalogue for local Python tools, contracts and MCP tools.

Needle renders at most five tools per turn; above five it silently switches to
top-5 retrieval and an unselected tool becomes *unreachable*, not merely
unlikely. So the registry's job is not "hold everything" -- it is to hold
everything and then hand each role a small, budgeted, deliberately chosen
subset, failing loudly when that subset does not fit the window.

Every tool, whatever its origin, ends up as the same triple:
    (needle schema, async invoke, side-effect flag)
"""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable

from ..budget import Budget, BudgetError, count_tokens


class ToolError(RuntimeError):
    pass


Invoke = Callable[..., Any] | Callable[..., Awaitable[Any]]


@dataclass
class Tool:
    name: str
    schema: dict                       # needle tool schema: {name, description, parameters}
    invoke: Invoke | None = None
    origin: str = "local"              # local | mcp:<server> | contract
    side_effects: bool = False         # requires an idempotency key
    digest_keys: tuple[str, ...] = ()  # fields worth feeding back into the loop
    tags: tuple[str, ...] = ()

    @property
    def tokens(self) -> int:
        return count_tokens(json.dumps(self.schema, separators=(",", ":")))

    async def __call__(self, **kwargs) -> Any:
        if self.invoke is None:
            raise ToolError(f"tool {self.name!r} has no implementation bound")
        result = self.invoke(**kwargs)
        if inspect.isawaitable(result):
            return await result
        return result


def tool(*, name: str | None = None, side_effects: bool = False,
         digest_keys: Iterable[str] = (), tags: Iterable[str] = ()):
    """Decorate a plain Python function into a Tool.

    The signature gives argument types, the Google-style docstring gives the
    description and per-argument help -- the same contract `needle.tool` uses,
    reimplemented here so the registry does not need the engine installed.
    """

    def wrap(fn: Callable) -> Tool:
        schema = build_schema(fn, name=name)
        return Tool(schema["name"], schema, fn, "local", side_effects,
                    tuple(digest_keys), tuple(tags))

    return wrap


# --------------------------------------------------------------------------
# Schema building (mirrors needle.agent.tools, minus the engine dependency)
# --------------------------------------------------------------------------

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean",
               list: "array", dict: "object"}


def build_schema(fn: Callable, name: str | None = None) -> dict:
    import typing
    import enum as _enum

    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}
    description, arg_docs = _parse_doc(fn.__doc__)

    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls") or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = hints.get(pname, param.annotation)
        spec = _json_type(annotation, typing, _enum)
        if pname in arg_docs:
            spec.setdefault("description", arg_docs[pname])
        props[pname] = spec
        optional = param.default is not param.empty or _is_optional(annotation, typing)
        if not optional:
            required.append(pname)

    parameters: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        parameters["required"] = required
    out = {"name": name or fn.__name__}
    if description:
        out["description"] = description
    out["parameters"] = parameters
    return out


def _is_optional(annotation, typing) -> bool:
    import types as _t

    origins = (typing.Union, getattr(_t, "UnionType", typing.Union))
    return (typing.get_origin(annotation) in origins
            and type(None) in typing.get_args(annotation))


def _json_type(annotation, typing, _enum) -> dict:
    import types as _t

    origins = (typing.Union, getattr(_t, "UnionType", typing.Union))
    if annotation is inspect.Parameter.empty or annotation is None:
        return {"type": "string"}
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        args = typing.get_args(annotation)
        base = _json_type(args[0], typing, _enum)
        for meta in args[1:]:
            if isinstance(meta, dict):
                base.update(meta)
            for attr, key in (("description", "description"), ("pattern", "pattern"),
                              ("ge", "minimum"), ("le", "maximum"),
                              ("min_length", "minLength"), ("max_length", "maxLength")):
                val = getattr(meta, attr, None)
                if val is not None:
                    base[key] = val
        return base
    if origin is None:
        if annotation in _JSON_TYPES:
            return {"type": _JSON_TYPES[annotation]}
        if isinstance(annotation, type) and issubclass(annotation, _enum.Enum):
            values = [e.value for e in annotation]
            return {"type": _JSON_TYPES.get(type(values[0]), "string") if values else "string",
                    "enum": values}
        return {"type": "string"}
    if origin is typing.Literal:
        args = list(typing.get_args(annotation))
        return {"type": _JSON_TYPES.get(type(args[0]), "string") if args else "string",
                "enum": args}
    if origin in (list, typing.List):
        args = typing.get_args(annotation)
        return {"type": "array",
                "items": _json_type(args[0], typing, _enum) if args else {"type": "string"}}
    if origin in (dict, typing.Dict):
        return {"type": "object"}
    if origin in origins:
        rest = [a for a in typing.get_args(annotation) if a is not type(None)]
        if rest:
            return _json_type(rest[0], typing, _enum)
    return {"type": "string"}


def _parse_doc(doc: str | None) -> tuple[str, dict[str, str]]:
    import re

    if not doc:
        return "", {}
    lines = doc.strip("\n").splitlines()
    heads = ("args:", "arguments:", "parameters:", "params:")
    desc: list[str] = []
    args: dict[str, str] = {}
    i = 0
    while i < len(lines) and lines[i].strip().lower() not in heads:
        desc.append(lines[i].strip())
        i += 1
    for line in lines[i + 1:]:
        m = re.match(r"\s+(\w+)\s*(?:\([^)]*\))?\s*:\s*(.+)", line)
        if m:
            args[m.group(1)] = m.group(2).strip()
    return " ".join(w for w in desc if w).strip(), args


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


@dataclass
class ToolRegistry:
    budget: Budget = field(default_factory=Budget)
    _tools: dict[str, Tool] = field(default_factory=dict)

    # ---- population

    def add(self, t: Tool) -> Tool:
        if t.name in self._tools:
            raise ToolError(f"duplicate tool name: {t.name}")
        self._tools[t.name] = t
        return t

    def add_function(self, fn: Callable, **kw) -> Tool:
        return self.add(tool(**kw)(fn))

    def add_contract(self, cls, invoke: Invoke | None = None, **kw) -> Tool:
        """Register a `contracts.Contract` as a tool.

        Extraction and action are the same operation in Needle -- the only
        difference is whether the call has a side effect -- so a contract with
        no `invoke` is an extraction target and one with an `invoke` is an
        action.
        """
        from ..contracts import to_needle_schema

        schema = to_needle_schema(cls)
        return self.add(Tool(schema["name"], schema, invoke, "contract", **kw))

    def extend(self, tools: Iterable[Tool]) -> None:
        for t in tools:
            self.add(t)

    # ---- lookup

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def by_tag(self, tag: str) -> list[Tool]:
        return [t for t in self._tools.values() if tag in t.tags]

    # ---- rendering for a role

    def render(self, names: list[str], *, role: str, system: str = "",
               allow_retrieval: bool = False) -> list[dict]:
        """Return the schemas for a role, asserting they fit the window.

        `allow_retrieval=True` permits more than five tools, accepting that
        Needle will then select the top five per turn and the rest become
        unreachable for that turn. Default is to refuse, because for business
        workflows an unreachable action is a silent failure.
        """
        selected = [self.get(n) for n in names]
        schemas = [t.schema for t in selected]
        if len(schemas) > 5 and allow_retrieval:
            rendered = system + "\n" + "\n".join(
                json.dumps(s, separators=(",", ":")) for s in schemas[:5])
            if count_tokens(rendered) > self.budget.usable:
                raise BudgetError(f"role {role!r}: even the top-5 subset exceeds the window")
            return schemas
        self.budget.check_role(role=role, system=system, tools=schemas)
        return schemas

    def cost_report(self) -> list[tuple[str, int, str]]:
        """(name, tokens, origin) sorted by cost -- what to shrink first."""
        rows = [(t.name, t.tokens, t.origin) for t in self._tools.values()]
        return sorted(rows, key=lambda r: -r[1])

    # ---- invocation

    async def invoke(self, name: str, arguments: dict, *,
                     allowlist: Iterable[str] | None = None) -> Any:
        if allowlist is not None and name not in set(allowlist):
            raise ToolError(f"tool {name!r} is not on this role's allowlist")
        return await self.get(name)(**arguments)

    def invoke_sync(self, name: str, arguments: dict, **kw) -> Any:
        return asyncio.run(self.invoke(name, arguments, **kw))
