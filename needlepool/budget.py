"""Window discipline.

Needle runs a 256-token sliding window with the declared tools pinned as KV
sinks. Two consequences drive everything here:

*  A rendered toolset plus the system turn plus the query has to fit, or the
   window silently evicts the part you needed. So budgets are asserted at
   *build* time and the test suite fails when a schema grows past them.
*  Tool results fed back into the loop must be digested to a handful of
   tokens. `needle.run()` feeds `json.dumps(results)` straight back, which is
   how one email body corrupts the next turn.

Token counting uses Needle's own tokenizer when the engine is installed and a
deliberately pessimistic heuristic otherwise, so a machine without the engine
still fails a budget that a machine with it would fail.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable

_TOKENIZER = None
_TOKENIZER_TRIED = False


def _tokenizer():
    global _TOKENIZER, _TOKENIZER_TRIED
    if not _TOKENIZER_TRIED:
        _TOKENIZER_TRIED = True
        try:
            from needle.model.tokenizer import Tokenizer  # type: ignore

            _TOKENIZER = Tokenizer()
        except Exception:
            _TOKENIZER = None
    return _TOKENIZER


def count_tokens(text: str) -> int:
    """Token count, exact when the engine is present, pessimistic otherwise.

    The fallback deliberately over-counts: 1 token per 3.2 characters plus a
    penalty for non-ASCII, because Needle's tokenizer fragments non-English
    text into roughly 1.7x more tokens than English.
    """
    tok = _tokenizer()
    if tok is not None:
        try:
            return len(tok.encode(text))
        except Exception:
            pass
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    other = len(text) - ascii_chars
    return math.ceil(ascii_chars / 3.2) + math.ceil(other / 1.9)


class BudgetError(AssertionError):
    """Raised at build time when a prompt cannot fit the window."""


@dataclass
class Budget:
    """A sub-budget per part of the window, not one number.

    Needle's 256 tokens are not all available to the toolset. The tools are
    pinned as KV sinks, so they occupy their share permanently -- and the
    query, the reasoning line and the emitted call all have to fit in what is
    left, on every turn, forever. A single "usable = window - reserve" figure
    hides that and lets a schema grow until quality quietly degrades.

    Defaults, measured against the shipped roles:
        tools   150   pinned; paid once at init, held for the session
        query    34   the user's sentence, or a digested tool result
        output   72   the reasoning line plus the JSON call
                      (a filled mail_query call is ~45 tokens on its own)
    """

    window: int = 256
    tools_max: int = 150
    query_max: int = 34
    output_reserve: int = 72
    max_digest: int = 40
    max_chunk: int = 180

    # Kept for callers that only care about the static half.
    @property
    def usable(self) -> int:
        return self.tools_max + self.query_max

    @property
    def reserve(self) -> int:
        return self.output_reserve

    # ---------------- build-time assertions ----------------

    def check_role(self, *, role: str, system: str, tools: list[dict],
                   sample_query: str = "", query_max: int | None = None) -> int:
        """Assert a role's *static* prompt fits, and return the tokens used.

        Call this from CI for every role. Tools are pinned as KV sinks so they
        are paid once, but they still occupy the window for the whole session.
        """
        if len(tools) > 5:
            raise BudgetError(
                f"role {role!r} declares {len(tools)} tools; above 5 Needle switches to "
                f"top-5 retrieval and an unselected tool becomes unreachable. "
                f"Split the role into two workers instead."
            )
        rendered = system + "\n" + "\n".join(json.dumps(t, separators=(",", ":")) for t in tools)
        pinned = count_tokens(rendered)
        if pinned > self.tools_max:
            raise BudgetError(
                f"role {role!r} pins {pinned} tokens of tools and system facts; the cap "
                f"is {self.tools_max}. These stay resident as KV sinks for the whole "
                f"session, so the query and the emitted call have to fit in the "
                f"remaining {self.window - pinned}. Shorten descriptions, drop optional "
                f"fields, or split the role across two workers."
            )
        # A role that pins little may spend the slack on a longer input. The
        # verifier is the case in point: `verdict` is a small schema, and its
        # turn carries the candidate call plus the evidence.
        allowance = query_max if query_max is not None else self.query_max
        allowance = min(allowance, self.window - pinned - self.output_reserve)
        query = count_tokens(sample_query)
        if query > allowance:
            raise BudgetError(
                f"role {role!r}: input is {query} tokens; with {pinned} pinned and "
                f"{self.output_reserve} reserved for the call, only {allowance} remain")
        total = pinned + query + self.output_reserve
        if total > self.window:  # pragma: no cover - the allowance check catches this
            raise BudgetError(
                f"role {role!r} needs {total} tokens against a {self.window} window "
                f"(tools {pinned} + query {query} + {self.output_reserve} for the "
                f"reasoning line and the call)")
        return pinned

    def check_chunk(self, text: str) -> None:
        n = count_tokens(text)
        if n > self.max_chunk:
            raise BudgetError(f"chunk is {n} tokens, max is {self.max_chunk}")

    # ---------------- runtime ----------------

    def fits(self, text: str) -> bool:
        return count_tokens(text) <= self.usable

    def chunk(self, text: str, overlap_tokens: int = 20) -> list[str]:
        """Split prose into window-safe chunks on sentence-ish boundaries."""
        target = self.max_chunk - overlap_tokens
        parts, current, current_n = [], [], 0
        for piece in _sentences(text):
            n = count_tokens(piece)
            if n > target:                       # a single monster sentence
                for word_run in _hard_split(piece, target):
                    parts.append(word_run)
                continue
            if current_n + n > target and current:
                parts.append(" ".join(current))
                tail = current[-1:] if overlap_tokens else []
                current, current_n = tail, count_tokens(" ".join(tail))
            current.append(piece)
            current_n += n
        if current:
            parts.append(" ".join(current))
        return [p.strip() for p in parts if p.strip()]

    def digest(self, result: Any, keep: Iterable[str] = ()) -> str:
        """Compress a tool result to something safe to feed back into the loop.

        This is the single most important runtime guard in the package. Never
        put raw content on the wire back to the model: ids, counts and the two
        or three fields the next step actually needs, and nothing else.
        """
        keep = tuple(keep)
        summary = _summarize(result, keep)
        text = json.dumps(summary, separators=(",", ":"), default=str, ensure_ascii=False)
        if count_tokens(text) <= self.max_digest:
            return text

        # Still too large: degrade to shape-only.
        if isinstance(result, list):
            fallback: dict[str, Any] = {"n": len(result)}
            if result and isinstance(result[0], dict):
                for k in keep:
                    if k in result[0]:
                        fallback[k] = result[0][k]
        elif isinstance(result, dict):
            fallback = {"keys": sorted(result)[:6]}
            for k in keep:
                if k in result:
                    fallback[k] = result[k]
        else:
            fallback = {"type": type(result).__name__}
        text = json.dumps(fallback, separators=(",", ":"), default=str, ensure_ascii=False)
        return _truncate_to(text, self.max_digest)


def _summarize(result: Any, keep: tuple[str, ...]) -> Any:
    if isinstance(result, list):
        head = [_summarize(r, keep) for r in result[:3]]
        return {"n": len(result), "head": head} if len(result) > 3 else head
    if isinstance(result, dict):
        if keep:
            picked = {k: result[k] for k in keep if k in result}
            if picked:
                return picked
        out = {}
        for k, v in list(result.items())[:6]:
            out[k] = v if isinstance(v, (int, float, bool)) or v is None else _clip(str(v), 40)
        return out
    if isinstance(result, str):
        return _clip(result, 60)
    return result


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _truncate_to(text: str, max_tokens: int) -> str:
    while count_tokens(text) > max_tokens and len(text) > 8:
        text = text[: int(len(text) * 0.8)]
    return text


def _sentences(text: str) -> list[str]:
    import re

    parts = re.split(r"(?<=[.!?\n])\s+", " ".join(text.split()))
    return [p for p in parts if p]


def _hard_split(text: str, target: int) -> list[str]:
    words, out, cur, n = text.split(), [], [], 0
    for w in words:
        wn = count_tokens(w + " ")
        if n + wn > target and cur:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(w)
        n += wn
    if cur:
        out.append(" ".join(cur))
    return out


DEFAULT = Budget()
