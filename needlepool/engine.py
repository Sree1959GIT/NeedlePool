"""The only place that touches `needle` directly.

Needle's C surface has no context handle -- `needle_init` and `needle_complete`
operate on process-global state, and once a tuned `.cact` is loaded the engine
cannot unload it. So the unit of isolation is an OS process, and this adapter
is deliberately dumb: construct once, complete many times, never rebind.

`StubEngine` is a deterministic stand-in so the pool, driver, gate, KB and
voice layers are all testable on a machine with no engine binary. It is not a
model; it pattern-matches, and it exists so CI can run.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Envelope:
    """One turn of output, normalised across engines."""

    type: str                      # "call" | "respond"
    function_calls: list[dict]
    reasoning: str = ""
    confidence: float | None = None
    success: bool = True
    error: str | None = None
    prefill_tps: float | None = None
    decode_tps: float | None = None
    peak_ram_mb: float | None = None
    latency_ms: float = 0.0

    @classmethod
    def from_needle(cls, raw: dict, latency_ms: float) -> "Envelope":
        return cls(
            type=raw.get("type", "respond"),
            function_calls=raw.get("function_calls") or [],
            reasoning=raw.get("reasoning") or "",
            confidence=raw.get("confidence"),
            success=bool(raw.get("success", True)),
            error=raw.get("error"),
            prefill_tps=raw.get("prefill_tps"),
            decode_tps=raw.get("decode_tps"),
            peak_ram_mb=raw.get("peak_ram_mb"),
            latency_ms=latency_ms,
        )

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @property
    def call(self) -> dict | None:
        return self.function_calls[0] if self.function_calls else None

    @property
    def refused(self) -> bool:
        """Needle's contract: a request no declared tool can serve returns []."""
        return not self.function_calls


class Engine(Protocol):
    def complete(self, text: str, max_new_tokens: int = 256) -> Envelope: ...
    def reset(self) -> None: ...
    @property
    def calibrated(self) -> bool: ...


class NeedleEngine:
    """One `needle.Needle`, constructed once, for the life of the process."""

    def __init__(self, tools: list[dict], system: str = "", weights: str | None = None,
                 tool_index_path: str | None = None, buffer_size: int = 262144):
        from .config import assert_offline

        assert_offline()
        import needle  # imported after enforce_offline()

        self._tuned = bool(weights)
        self._agent = needle.Needle(
            tools=json.dumps(tools),
            system=system,
            weights=weights,
            tool_index_path=tool_index_path,
            buffer_size=buffer_size,
        )
        self._buffer_size = buffer_size

    @property
    def calibrated(self) -> bool:
        """Fine-tuning does not update the confidence head, so tuned weights
        report confidence as None. Only base weights carry a usable score."""
        return not self._tuned

    def complete(self, text: str, max_new_tokens: int = 256) -> Envelope:
        started = time.perf_counter()
        raw = self._agent.complete(text, max_new_tokens=max_new_tokens)
        latency = (time.perf_counter() - started) * 1000
        env = Envelope.from_needle(raw, latency)
        # Upstream returns a truncated envelope silently if the buffer fills.
        if len(json.dumps(raw)) >= self._buffer_size - 2:
            env.success = False
            env.error = "engine response filled the output buffer; raise buffer_size"
        return env

    def reset(self) -> None:
        self._agent.reset()


class StubEngine:
    """Deterministic stand-in. Enough behaviour to exercise every code path:
    it fills required string fields from the query, honours enums, refuses
    off-topic input with `[]`, and produces a plausible confidence."""

    def __init__(self, tools: list[dict], system: str = "", weights: str | None = None,
                 tool_index_path: str | None = None, buffer_size: int = 262144):
        self._tools = tools
        self._system = system
        self._tuned = bool(weights)
        self._turn = 0

    @property
    def calibrated(self) -> bool:
        return not self._tuned

    def reset(self) -> None:
        self._turn = 0

    SLOW_MARKER = "__slow__"

    def complete(self, text: str, max_new_tokens: int = 256) -> Envelope:
        started = time.perf_counter()
        self._turn += 1
        if text.startswith(self.SLOW_MARKER):
            # Lets the pool's deadline-and-respawn path be exercised without a
            # real engine. A hung needle_complete cannot be interrupted from the
            # parent, so this simulates exactly that: uninterruptible work.
            time.sleep(float(text[len(self.SLOW_MARKER):].split()[0] or 2))
        tool = self._pick(text)
        if tool is None:
            return Envelope("respond", [], "no declared tool serves this",
                            None if self._tuned else 0.05,
                            latency_ms=(time.perf_counter() - started) * 1000)
        args = self._fill(tool, text)
        conf = None if self._tuned else min(0.97, 0.55 + 0.12 * len(args))
        return Envelope(
            type="call",
            function_calls=[{"name": tool["name"], "arguments": args}],
            reasoning=f"stub: matched {tool['name']} on '{text[:40]}'",
            confidence=conf,
            prefill_tps=8200.0,
            decode_tps=1250.0,
            peak_ram_mb=28.4,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    # -- internals ---------------------------------------------------------

    # Words that no declared tool can serve. Needle's real contract is to
    # return the empty call `[]` for these; the stub imitates it so the refusal
    # path is exercised in tests and examples.
    OFF_TOPIC = ("sing", "joke", "poem", "weather", "how are you", "thank you")

    def _pick(self, text: str) -> dict | None:
        if not self._tools:
            return None
        low = text.lower()
        if any(w in low for w in self.OFF_TOPIC):
            return None
        best, score = self._tools[0], -1
        for tool in self._tools:
            words = set(re.findall(r"[a-z]{3,}", tool["name"] + " " + tool.get("description", "")))
            s = len(words & set(re.findall(r"[a-z]{3,}", low)))
            if s > score:
                best, score = tool, s
        return best

    def _fill(self, tool: dict, text: str) -> dict:
        params = tool.get("parameters", {})
        props: dict[str, Any] = params.get("properties", {})
        required = params.get("required", [])
        args: dict[str, Any] = {}
        for name in required:
            spec = props.get(name, {})
            args[name] = self._value(spec, text, name)
        for name, spec in props.items():
            if name in args:
                continue
            if "enum" in spec and any(str(v).lower() in text.lower() for v in spec["enum"]):
                args[name] = next(v for v in spec["enum"] if str(v).lower() in text.lower())
        return args

    def _value(self, spec: dict, text: str, name: str) -> Any:
        kind = spec.get("type", "string")
        if "enum" in spec:
            for v in spec["enum"]:
                if str(v).lower() in text.lower():
                    return v
            return spec["enum"][0]
        if kind in ("integer", "number"):
            found = re.findall(r"\d+(?:\.\d+)?", text)
            value = float(found[0]) if found else float(spec.get("minimum", 1) or 1)
            lo, hi = spec.get("minimum"), spec.get("maximum")
            if lo is not None:
                value = max(value, lo)
            if hi is not None:
                value = min(value, hi)
            return int(value) if kind == "integer" else value
        if kind == "boolean":
            # A required boolean with no evidence either way reads as the
            # affirmative case (`supported`, `ok`); an optional one is only set
            # when the text actually mentions it.
            if any(w in text.lower() for w in ("not supported", "no ", "false", "unsupported")):
                return False
            return True
        if kind == "array":
            return []
        pattern = spec.get("pattern", "")
        if pattern == r"^\d{4}-\d{2}-\d{2}$":
            found = re.findall(r"\d{4}-\d{2}-\d{2}", text)
            return found[0] if found else "2026-01-01"
        if pattern == r"^[A-Z]{3}$":
            return "INR"
        clipped = " ".join(text.split())[: spec.get("maxLength", 120)]
        return clipped or name


def build_engine(impl: str, **kwargs) -> Engine:
    """impl: 'needle' | 'stub' | 'auto' (needle when importable, else stub)."""
    if impl == "stub":
        return StubEngine(**kwargs)
    if impl == "needle":
        return NeedleEngine(**kwargs)
    try:
        import needle  # noqa: F401

        return NeedleEngine(**kwargs)
    except Exception:
        return StubEngine(**kwargs)
