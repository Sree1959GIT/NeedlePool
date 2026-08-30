"""Shared vocabulary for every knowledge source.

Needle never reads the corpus -- its window is 256 tokens with the tools
pinned. It produces a typed *plan* (a `MailQuery`) and later *verifies* a
candidate answer against a digested view of the evidence. Everything in this
package is therefore ordinary retrieval code with no model in it, which is
also why it is fast and why it can be tested exhaustively.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Iterable, Protocol, runtime_checkable


def stable_id(*parts: Any) -> str:
    digest = hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8"))
    return digest.hexdigest()[:20]


@dataclass
class Document:
    """One retrievable thing: an email, a note, an attachment's text."""

    id: str
    source: str                      # "mail" | "vault" | ...
    title: str = ""
    body: str = ""
    sender: str = ""
    recipients: list[str] = field(default_factory=list)
    folder: str = ""
    sent_at: datetime | None = None
    has_attachment: bool = False
    path: str = ""                   # vault path or PST folder path
    tags: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def day(self) -> date | None:
        return self.sent_at.date() if self.sent_at else None

    def digest(self) -> dict:
        """The small view that is safe to show a 256-token model."""
        out = {"id": self.id, "from": self.sender or None,
               "subject": (self.title or "")[:70] or None,
               "date": self.sent_at.date().isoformat() if self.sent_at else None}
        return {k: v for k, v in out.items() if v is not None}


@dataclass
class Chunk:
    id: str
    doc_id: str
    ordinal: int
    text: str
    heading: str = ""

    @classmethod
    def make(cls, doc_id: str, ordinal: int, text: str, heading: str = "") -> "Chunk":
        return cls(stable_id(doc_id, ordinal), doc_id, ordinal, text, heading)


@dataclass
class SearchHit:
    doc: Document
    score: float
    chunk: Chunk | None = None
    why: str = ""                   # "fts" | "vector" | "hybrid"

    def digest(self) -> dict:
        out = self.doc.digest()
        out["score"] = round(self.score, 3)
        return out


@runtime_checkable
class KnowledgeBase(Protocol):
    name: str

    def upsert(self, docs: Iterable[Document]) -> int: ...
    def search(self, *, terms: str, sender: str | None = None, folder: str | None = None,
               after: str | None = None, before: str | None = None,
               has_attachment: bool | None = None, top_k: int = 10,
               source: str | None = None) -> list[SearchHit]: ...
    def get(self, doc_id: str) -> Document | None: ...
    def count(self) -> int: ...


def plan_matches_hit(plan, hit: SearchHit) -> bool:
    """Retrieval-agreement signal for the gate: does the top hit actually
    satisfy the filters the model asked for? A plan whose own top result
    contradicts it is a plan worth escalating."""
    if getattr(plan, "sender", None):
        if plan.sender.lower() not in (hit.doc.sender or "").lower():
            return False
    if getattr(plan, "folder", None) and plan.folder != "any":
        if plan.folder.lower() != (hit.doc.folder or "").lower():
            return False
    if getattr(plan, "has_attachment", None) is not None:
        if bool(plan.has_attachment) != bool(hit.doc.has_attachment):
            return False
    day = hit.doc.day
    if day:
        if getattr(plan, "after", None) and day < date.fromisoformat(plan.after):
            return False
        if getattr(plan, "before", None) and day > date.fromisoformat(plan.before):
            return False
    return True
