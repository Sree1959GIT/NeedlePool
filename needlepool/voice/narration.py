"""Say what happened, don't read out the answer.

Because Needle returns typed JSON rather than prose, the spoken update can be
*templated from the structure*. That has three properties no model gives you:
it is instant (no generation, no TTS synthesis latency when the audio is
pre-cached), it is deterministic, and it cannot hallucinate -- it can only
describe fields that exist.

This is the direct implementation of the requirement that the agent "tell the
user what it has generated, not read the inference". The full prose is read
only on request, and then it streams from the heavy tier.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Sequence

from .events import JobEvent, JobState

# Pre-rendered lines. Cache the TTS audio for these at install time and the
# acknowledgement costs nothing at speech time.
ACKS = (
    "Let me look through your mail.",
    "One moment, checking.",
    "Looking that up now.",
)
HEARTBEATS = (
    "Still working on it.",
    "Nearly there.",
    "Still reading through the thread.",
)
ESCALATIONS = (
    "This one needs a closer look, so it will take a few seconds longer.",
    "Handing this to the bigger model — give me a moment.",
)
REFUSALS = (
    "I could not find anything that matches that.",
    "Nothing in your mail or notes answers that.",
)
UNCERTAIN_PREFIX = (
    "I think you mean",
    "My best read is",
)


def _ordinal(n: int) -> str:
    if 11 <= n % 100 <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _spoken_date(value: str | date | datetime | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            return value
    if isinstance(value, datetime):
        value = value.date()
    today = date.today()
    delta = (today - value).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "yesterday"
    if 0 < delta < 7:
        return f"last {value.strftime('%A')}"
    if value.year == today.year:
        return f"the {_ordinal(value.day)} of {value.strftime('%B')}"
    return f"{_ordinal(value.day)} of {value.strftime('%B %Y')}"


def _count(n: int, singular: str, plural: str | None = None) -> str:
    words = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
             6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
             11: "eleven", 12: "twelve"}
    word = words.get(n, str(n))
    return f"{word} {singular if n == 1 else (plural or singular + 's')}"


@dataclass
class Narrator:
    """Turns job events into short spoken lines."""

    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._last_heartbeat = -1

    def pick(self, options: Sequence[str]) -> str:
        return self._rng.choice(list(options))

    def for_event(self, event: JobEvent) -> str | None:
        state, p = event.state, event.payload

        if state is JobState.ACCEPTED:
            return self.pick(ACKS)

        if state is JobState.RETRIEVED:
            return self.retrieved(p.get("hits") or [], p.get("plan"))

        if state is JobState.ESCALATED:
            return self.pick(ESCALATIONS)

        if state is JobState.HEARTBEAT:
            self._last_heartbeat = (self._last_heartbeat + 1) % len(HEARTBEATS)
            return HEARTBEATS[self._last_heartbeat]

        if state is JobState.REFUSED:
            return self.pick(REFUSALS)

        if state is JobState.ANSWERED:
            return self.answered(p.get("result"), flagged=bool(p.get("flagged")),
                                 summary=p.get("summary"),
                                 has_detail=bool(p.get("prose") or p.get("summary")))

        if state is JobState.FAILED:
            return "Something went wrong on my side. Nothing was changed."

        if state is JobState.CANCELLED:
            return None          # the user interrupted; do not talk over them

        return None

    # ------------------------------------------------------------- specifics

    def retrieved(self, hits: Sequence[Any], plan: Any = None) -> str:
        n = len(hits)
        if n == 0:
            return "Nothing matched that."
        parts = [_count(n, "message").capitalize()]
        senders = {getattr(h.doc, "sender", "") for h in hits if getattr(h, "doc", None)}
        senders.discard("")
        if len(senders) == 1:
            parts.append(f"from {next(iter(senders))}")
        elif 1 < len(senders) <= 3:
            listed = sorted(senders)
            parts.append("from " + ", ".join(listed[:-1]) + f" and {listed[-1]}")
        days = sorted(d for d in (getattr(h.doc, "day", None) for h in hits) if d)
        if days:
            if days[0] == days[-1]:
                parts.append(f"on {_spoken_date(days[0])}")
            else:
                parts.append(f"between {_spoken_date(days[0])} and {_spoken_date(days[-1])}")
        line = " ".join(parts) + "."
        attachments = sum(1 for h in hits if getattr(h.doc, "has_attachment", False))
        if attachments == 1:
            line += " One has an attachment."
        elif attachments > 1:
            line += f" {_count(attachments, 'of them', 'of them').capitalize()} have attachments."
        return line

    def answered(self, result: Any, *, flagged: bool = False,
                 summary: str | None = None, has_detail: bool = True) -> str:
        body = summary or narrate(result)
        if not body:
            body = "I have the answer ready."
        if flagged:
            body = f"{self.pick(UNCERTAIN_PREFIX)}: {body}"
        # Only offer the read-out when there is prose behind it. Offering detail
        # that does not exist is the kind of small lie that makes a voice agent
        # feel untrustworthy.
        return f"{body} Say 'read it out' if you want the detail." if has_detail else body


def narrate_lookup(result: dict) -> str:
    """A structured-lookup answer -- the fast path, spoken from fields alone."""
    count = result.get("count") or 0
    parts = [_count(count, "message").capitalize()]
    if result.get("sender"):
        parts.append(f"the most recent from {result['sender']}")
    if result.get("date"):
        parts.append(f"on {_spoken_date(result['date'])}")
    line = ", ".join(parts) + "."
    if result.get("subject"):
        line += f" Subject: {result['subject']}."
    return line


def narrate(obj: Any) -> str:
    """Render a contract instance -- or a plain dict -- as one spoken clause.

    Contracts carry a `__narration__` template; anything else falls back to a
    readable field listing. Never returns raw JSON: the point is that a person
    hears a sentence, not a payload.
    """
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj

    if isinstance(obj, dict) and "count" in obj and "message_id" in obj:
        return narrate_lookup(obj)
    if isinstance(obj, list):
        if not obj:
            return ""
        if len(obj) == 1:
            return narrate(obj[0])
        return f"{_count(len(obj), 'item')}: " + "; ".join(narrate(o) for o in obj[:3])

    template = getattr(type(obj), "__narration__", "") if not isinstance(obj, dict) else ""
    data = obj if isinstance(obj, dict) else _as_dict(obj)

    if template:
        try:
            return template.format(**_narration_fields(data))
        except (KeyError, IndexError, ValueError):
            pass

    if isinstance(data, dict):
        pairs = [f"{k.replace('_', ' ')} {_speak_value(v)}"
                 for k, v in data.items() if v not in (None, "", [], {})]
        if not pairs:
            return ""
        if len(pairs) == 1:
            return pairs[0].capitalize() + "."
        return (", ".join(pairs[:-1]) + f" and {pairs[-1]}").capitalize() + "."
    return str(data)


def _as_dict(obj: Any) -> dict:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return {"value": obj}


def _narration_fields(data: dict) -> dict:
    fields = dict(data)
    fields.setdefault("count", data.get("count", ""))
    fields["from_clause"] = f" from {data['sender']}" if data.get("sender") else ""
    fields["subject_clause"] = f" about {data['subject']}" if data.get("subject") else ""
    fields["due_clause"] = f", due {_spoken_date(data['due'])}" if data.get("due") else ""
    if data.get("after") or data.get("before"):
        a, b = _spoken_date(data.get("after")), _spoken_date(data.get("before"))
        fields["range_clause"] = (f" between {a} and {b}" if a and b
                                  else f" since {a}" if a else f" up to {b}")
    else:
        fields["range_clause"] = ""
    return fields


def _speak_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value][:3]
        return ", ".join(items) if items else "nothing"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)
    if len(text) > 90:
        text = text[:87].rsplit(" ", 1)[0] + "…"
    return text
