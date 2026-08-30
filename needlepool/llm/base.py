"""The heavy tier behind a narrow interface.

Everything the gate escalates ends up here. Keeping the surface to one
streaming method means the backend -- Ollama with or without DFlash2, a
llama.cpp server, or a cloud API -- is a configuration swap rather than a
refactor, and the orchestrator never learns which one it got.

Streaming is not a nicety. The voice agent starts speaking on the first
sentence, so time-to-first-token is the number the user feels, not total
generation time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol, runtime_checkable


@dataclass
class GuardReply:
    text: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    first_token_ms: float = 0.0
    total_ms: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def decode_tps(self) -> float:
        seconds = max(self.total_ms - self.first_token_ms, 1.0) / 1000
        return round(self.completion_tokens / seconds, 1) if self.completion_tokens else 0.0


@runtime_checkable
class GuardModel(Protocol):
    name: str

    async def available(self) -> bool: ...
    async def generate(self, prompt: str, *, system: str = "",
                       max_tokens: int = 400, temperature: float = 0.2) -> GuardReply: ...
    def stream(self, prompt: str, *, system: str = "", max_tokens: int = 400,
               temperature: float = 0.2) -> AsyncIterator[str]: ...


class NullGuard:
    """No heavy tier configured. Escalation becomes an honest refusal rather
    than a silent wrong answer -- which is the correct failure mode here."""

    name = "null"

    async def available(self) -> bool:
        return False

    async def generate(self, prompt: str, **kw) -> GuardReply:
        return GuardReply(
            text="I could not answer this confidently, and no larger model is configured "
                 "to take it over.",
            model=self.name,
        )

    async def stream(self, prompt: str, **kw) -> AsyncIterator[str]:
        reply = await self.generate(prompt)
        yield reply.text


ANSWER_SYSTEM = (
    "You answer questions about the user's own email and notes. "
    "Use only the supplied excerpts. If the excerpts do not contain the answer, "
    "say so plainly rather than guessing. Cite the message id in square brackets "
    "after each claim. Be brief and concrete."
)


def build_answer_prompt(question: str, hits, *, max_chars: int = 6000) -> str:
    """Assemble retrieved evidence into a prompt for the heavy tier.

    Note the asymmetry with Needle: this tier reads the corpus and Needle never
    does. That is the whole division of labour -- Needle plans and checks in a
    256-token window; the guard model reads.
    """
    blocks, used = [], 0
    for hit in hits:
        doc = hit.doc
        header = f"[{doc.id}] {doc.sender or 'unknown'} · {doc.day or 'undated'} · {doc.title}"
        body = (doc.body or "").strip()
        room = max_chars - used - len(header) - 8
        if room < 200:
            break
        block = header + "\n" + body[:room]
        blocks.append(block)
        used += len(block)
    evidence = "\n\n---\n\n".join(blocks) if blocks else "(no matching messages)"
    return f"QUESTION\n{question}\n\nEXCERPTS\n{evidence}\n\nANSWER"
