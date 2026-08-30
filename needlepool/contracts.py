"""Contracts-first: one Pydantic model per business object, four consumers.

A single declaration generates
  1. the Needle tool schema (grammar-constrained decoding),
  2. the storage columns / validators,
  3. the fine-tuning JSONL `tools` block,
  4. the voice narration template binding.

The point is that every closed set becomes a `Literal`, every date a
`pattern`, every number bounded -- so the byte-level grammar makes an invalid
value *unemittable* rather than merely unlikely. That is the cheapest accuracy
in the whole system and it works on base weights, before any fine-tuning.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Callable, ClassVar, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

__all__ = [
    "Contract", "registry", "register", "to_needle_schema", "finetune_example",
    "MailQuery", "MailRef", "NoteWrite", "Verdict", "Route", "Commitment", "InvoiceRecord",
]


# --------------------------------------------------------------------------
# Base
# --------------------------------------------------------------------------


class Contract(BaseModel):
    """Base for every business object Needle may emit.

    Subclasses set `__tool_name__` (what the model calls) and may implement
    `check()` for business predicates the grammar cannot express -- a date that
    parses but does not exist, a range whose end precedes its start, a sender
    that resolves to nobody. The grammar guarantees *shape*; `check()`
    guarantees *meaning*.
    """

    __tool_name__: ClassVar[str] = ""
    __narration__: ClassVar[str] = ""   # template rendered by voice.narration
    __hidden__: ClassVar[tuple[str, ...]] = ()
    """Fields the model must never see. Retrieval knobs the application sets
    itself do not belong in a 256-token window: every one of them costs
    tokens that the query and the emitted call need more."""

    model_config = {"extra": "forbid"}

    def check(self, ctx: dict | None = None) -> list[str]:
        """Return a list of human-readable problems. Empty means valid."""
        return []


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

registry: dict[str, type[Contract]] = {}


def register(cls: type[Contract]) -> type[Contract]:
    name = cls.__tool_name__ or cls.__name__
    if name in registry and registry[name] is not cls:
        raise ValueError(f"contract name collision: {name}")
    registry[name] = cls
    return cls


def to_needle_schema(cls: type[Contract], *, describe: bool = True) -> dict:
    """Pydantic model -> the flat schema shape Needle's grammar compiles.

    `needle.agent.tools.pydantic_schema` passes Pydantic's output through
    unchanged, which means `Optional[str]` arrives as an `anyOf` with the
    pattern buried in a branch the grammar never reads -- so the constraint is
    declared and then silently ignored. `schema.flatten_parameters` fixes that
    and drops `title`/`default`, which together roughly halve the token cost.

    `describe=False` strips descriptions for roles that are tight on window;
    use it only when the field names are self-explanatory.
    """
    from .schema import flatten_parameters

    parameters = flatten_parameters(cls.model_json_schema())
    for name in getattr(cls, "__hidden__", ()):
        parameters["properties"].pop(name, None)
        if name in parameters.get("required", []):
            parameters["required"].remove(name)
    if not describe:
        for spec in parameters["properties"].values():
            spec.pop("description", None)
    out: dict[str, Any] = {"name": cls.__tool_name__ or cls.__name__}
    doc = (cls.__doc__ or "").strip().split("\n")[0]
    if doc and describe:
        out["description"] = doc
    out["parameters"] = parameters
    return out


def parse_call(cls: type[Contract], arguments: dict, ctx: dict | None = None) -> tuple[Contract | None, list[str]]:
    """Validate a decoded call against the contract. Returns (obj, problems)."""
    try:
        obj = cls(**arguments)
    except ValidationError as err:
        return None, [f"{e['loc'][0] if e['loc'] else '?'}: {e['msg']}" for e in err.errors()]
    return obj, obj.check(ctx)


def finetune_example(query: str, cls: type[Contract], answer: dict,
                     reasoning: str = "", system: str | None = None) -> str:
    """One JSONL line in the format `needle finetune` expects."""
    row: dict[str, Any] = {
        "query": query,
        "tools": [to_needle_schema(cls)],
        "answers": [{"name": cls.__tool_name__ or cls.__name__, "arguments": answer}] if answer else [],
    }
    if reasoning:
        row["reasoning"] = reasoning
    if system:
        row["system"] = system
    return json.dumps(row, ensure_ascii=False)


# --------------------------------------------------------------------------
# The shipped contracts
# --------------------------------------------------------------------------

_DATE = r"^\d{4}-\d{2}-\d{2}$"

Folder = Literal["inbox", "sent", "finance", "legal", "any"]


@register
class MailQuery(Contract):
    """Find emails."""

    __tool_name__ = "mail_query"
    __narration__ = "searching for {terms}{from_clause}{range_clause}."
    __hidden__ = ("top_k",)

    terms: Annotated[str, Field(min_length=1, max_length=120)]
    sender: Optional[Annotated[str, Field(max_length=60)]] = None
    folder: Optional[Folder] = None
    after: Optional[Annotated[str, Field(pattern=_DATE)]] = None
    before: Optional[Annotated[str, Field(pattern=_DATE)]] = None
    has_attachment: Optional[bool] = None
    top_k: Annotated[int, Field(ge=1, le=50)] = 10

    def check(self, ctx: dict | None = None) -> list[str]:
        problems: list[str] = []
        import datetime as _dt

        def parsed(value: str | None, label: str) -> _dt.date | None:
            if value is None:
                return None
            try:
                return _dt.date.fromisoformat(value)
            except ValueError:
                problems.append(f"{label} is not a real date: {value}")
                return None

        a, b = parsed(self.after, "after"), parsed(self.before, "before")
        if a and b and a > b:
            problems.append("date range is empty: after > before")
        today = (ctx or {}).get("today")
        if today and a and a > today:
            problems.append("date range starts in the future")
        known = (ctx or {}).get("known_senders")
        if self.sender and known is not None and self.sender.lower() not in known:
            problems.append(f"sender does not resolve to a known contact: {self.sender}")
        return problems


@register
class MailRef(Contract):
    """Point at one specific message the user referred to."""

    __tool_name__ = "mail_ref"
    __narration__ = "the message from {sender}{subject_clause}."

    message_id: Annotated[str, Field(min_length=1, max_length=200)]
    sender: Optional[Annotated[str, Field(max_length=60)]] = None
    subject: Optional[Annotated[str, Field(max_length=160)]] = None


@register
class NoteWrite(Contract):
    """Write a note."""

    __tool_name__ = "note_write"
    __narration__ = "{mode} the note {title}."

    title: Annotated[str, Field(min_length=1, max_length=100)]
    body: Annotated[str, Field(min_length=1, max_length=4000)]
    mode: Literal["create", "append", "daily"] = "create"
    folder: Optional[Annotated[str, Field(max_length=100)]] = None
    tags: Optional[list[Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9\-/]{0,40}$")]]] = None

    # Wikilinks are parsed out of `body` in Python rather than asked of the
    # model: it costs ~20 tokens of window to declare, and a link the model
    # invents does not resolve anyway. Deterministic beats generated here.
    @property
    def links(self) -> list[str]:
        import re

        return sorted({m.strip() for m in re.findall(r"\[\[([^\]|#]+)", self.body or "")})

    def check(self, ctx: dict | None = None) -> list[str]:
        if self.mode == "daily" and self.folder:
            return ["daily notes go to the configured daily folder; do not set folder"]
        return []


@register
class Verdict(Contract):
    """Judge whether the call is supported by the evidence."""

    __tool_name__ = "verdict"
    __narration__ = ""

    supported: bool = Field(description="true only if every argument is evidenced")
    problem: Optional[Annotated[str, Field(max_length=120)]] = None


@register
class Route(Contract):
    """Route this request."""

    __tool_name__ = "route"
    __narration__ = ""

    destination: Literal["mail", "notes", "action", "chitchat", "unknown"]
    urgency: Literal["normal", "high"] = "normal"


@register
class Commitment(Contract):
    """A promise: who, what, by when."""

    __tool_name__ = "commitment"
    __narration__ = "{who} committed to {what}{due_clause}."

    who: Annotated[str, Field(min_length=1, max_length=60, description="verbatim")]
    what: Annotated[str, Field(min_length=1, max_length=200, description="verbatim")]
    due: Optional[Annotated[str, Field(pattern=_DATE)]] = None


@register
class InvoiceRecord(Contract):
    """An invoice."""

    __tool_name__ = "invoice"
    __narration__ = "an invoice from {vendor} for {currency} {total}{due_clause}."

    vendor: Annotated[str, Field(min_length=1, max_length=80, description="verbatim")]
    total: Annotated[float, Field(ge=0, le=1e9, description="as stated")]
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "INR"
    number: Optional[Annotated[str, Field(max_length=60)]] = None
    due: Optional[Annotated[str, Field(pattern=_DATE)]] = None


CONTRACT_HELP: dict[str, Callable[[], str]] = {
    name: (lambda c=cls: json.dumps(to_needle_schema(c), indent=2))
    for name, cls in registry.items()
}
