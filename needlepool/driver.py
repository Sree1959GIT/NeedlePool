"""The agentic loop, owned by the parent process.

This replaces `needle.run()`, which feeds `json.dumps(tool_results)` straight
back into a 256-token window with no size bound, no timeout, no retry and no
way to cancel. In a voice app all four of those are required, so the loop
lives here where it can:

  * digest every tool result to ~40 tokens before it goes back to the model,
  * re-validate a decoded call semantically (the grammar guarantees shape, not
    meaning -- `2026-02-31` is perfectly grammatical),
  * enforce a per-step deadline and kill a hung worker,
  * refuse tools that are not on the role's allowlist,
  * attach idempotency keys to side-effecting calls, because a barge-in *will*
    cause replays,
  * write an audit line for every step.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from .audit import AuditLog, NullAudit, Step, content_hash
from .budget import Budget, count_tokens
from .engine import Envelope
from .gate import Gate, Signals, score_in_distribution, score_self_consistency
from .pool import CircuitOpen, DeadlineExceeded, NeedlePool, PoolError
from .tools.registry import ToolError, ToolRegistry


class Cancelled(RuntimeError):
    pass


class CancellationToken:
    """One per job. Barge-in cancels it; every await point checks it."""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self.reason = ""

    def cancel(self, reason: str = "cancelled") -> None:
        self.reason = reason
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise Cancelled(self.reason or "cancelled")

    async def wait(self) -> None:
        await self._event.wait()


@dataclass
class StepResult:
    envelope: Envelope
    call: dict | None
    parsed: Any = None
    problems: list[str] = field(default_factory=list)
    tool_result: Any = None
    digest: str = ""
    latency_ms: float = 0.0


@dataclass
class LoopResult:
    job_id: str
    steps: list[StepResult] = field(default_factory=list)
    results: list[Any] = field(default_factory=list)
    finished: str = "done"                 # done | max_steps | refused | error | cancelled
    error: str | None = None

    @property
    def last(self) -> StepResult | None:
        return self.steps[-1] if self.steps else None

    @property
    def total_ms(self) -> float:
        return round(sum(s.latency_ms for s in self.steps), 1)


class Driver:
    """Runs one role's turns and, when asked, a bounded multi-step loop."""

    def __init__(self, pool: NeedlePool, registry: ToolRegistry, *,
                 gate: Gate | None = None, budget: Budget | None = None,
                 audit: AuditLog | NullAudit | None = None,
                 contracts: dict[str, type] | None = None,
                 deadline_ms: int = 400):
        self.pool = pool
        self.registry = registry
        self.gate = gate or Gate()
        self.budget = budget or Budget()
        self.audit = audit or NullAudit()
        self.deadline_ms = deadline_ms
        if contracts is None:
            from .contracts import registry as contract_registry

            contracts = dict(contract_registry)
        self.contracts = contracts

    # ------------------------------------------------------------ single turn

    async def turn(self, role: str, text: str, *, job_id: str | None = None,
                   allowlist: Sequence[str] | None = None,
                   ctx: dict | None = None,
                   token: CancellationToken | None = None,
                   max_new_tokens: int | None = None,
                   samples: int = 1) -> StepResult:
        """One `complete`, validated. `samples>1` adds the self-consistency
        signal by re-running the same turn -- ~120 ms for a real accuracy
        signal on any decision that is about to have a side effect."""
        job_id = job_id or uuid.uuid4().hex[:12]
        if token:
            token.raise_if_cancelled()

        started = time.perf_counter()
        envelopes: list[Envelope] = []
        for i in range(max(1, samples)):
            if token:
                token.raise_if_cancelled()
            if i:
                await asyncio.to_thread(self.pool.reset, role)
            envelopes.append(await self.pool.acomplete(
                role, text, max_new_tokens=max_new_tokens, deadline_ms=self.deadline_ms))
        env = envelopes[0]
        latency = (time.perf_counter() - started) * 1000

        call = env.call
        parsed, problems = None, []
        if call:
            parsed, problems = self._validate(call, ctx)
            if allowlist is not None and call.get("name") not in set(allowlist):
                problems.append(f"tool {call.get('name')!r} is not on this role's allowlist")

        result = StepResult(env, call, parsed, problems, latency_ms=latency)
        if samples > 1:
            result.digest = json.dumps(
                {"self_consistency": score_self_consistency([e.call for e in envelopes])})

        self.audit.write(Step(
            job_id=job_id, role=role, action="complete", latency_ms=round(latency, 2),
            input_hash=content_hash(text), input_tokens=count_tokens(text),
            call=call, confidence=env.confidence, problems=problems,
            decode_tps=env.decode_tps, error=env.error,
        ))
        return result

    # ------------------------------------------------------------- the loop

    async def run(self, role: str, query: str, *, max_steps: int = 6,
                  allowlist: Sequence[str] | None = None,
                  ctx: dict | None = None,
                  token: CancellationToken | None = None,
                  digest_keys: dict[str, Iterable[str]] | None = None,
                  on_step: Callable[[StepResult], None] | None = None) -> LoopResult:
        job_id = uuid.uuid4().hex[:12]
        out = LoopResult(job_id)
        digest_keys = digest_keys or {}
        text = query

        try:
            for _ in range(max_steps):
                if token:
                    token.raise_if_cancelled()

                step = await self.turn(role, text, job_id=job_id, allowlist=allowlist,
                                       ctx=ctx, token=token)
                out.steps.append(step)
                if on_step:
                    on_step(step)

                if step.envelope.refused:
                    out.finished = "refused" if len(out.steps) == 1 else "done"
                    break
                if step.problems:
                    out.finished = "error"
                    out.error = "; ".join(step.problems[:3])
                    break

                call = step.call or {}
                name = call.get("name", "")
                tool = self._tool_or_none(name)
                if tool is None or tool.invoke is None:
                    # An extraction target, not an action: the call *is* the answer.
                    out.results.append(step.parsed if step.parsed is not None
                                       else call.get("arguments"))
                    out.finished = "done"
                    break

                arguments = dict(call.get("arguments") or {})
                if tool.side_effects:
                    arguments.setdefault("_idempotency_key",
                                         _idempotency_key(job_id, name, arguments))
                    arguments.pop("_idempotency_key")   # passed out-of-band below

                tool_started = time.perf_counter()
                try:
                    if tool.side_effects:
                        result = await self._invoke_side_effecting(
                            tool, arguments, job_id, name)
                    else:
                        result = await asyncio.wait_for(
                            self.registry.invoke(name, arguments,
                                                 allowlist=allowlist),
                            timeout=self.deadline_ms * 10 / 1000)
                except asyncio.TimeoutError:
                    result = {"error": "tool timed out"}
                except (ToolError, Exception) as exc:      # noqa: BLE001 - surfaced, not swallowed
                    result = {"error": _short(str(exc))}
                tool_ms = (time.perf_counter() - tool_started) * 1000

                step.tool_result = result
                out.results.append(result)

                # THE critical line: never feed raw output back into a
                # 256-token window. Digest first, always.
                step.digest = self.budget.digest(result, digest_keys.get(name, tool.digest_keys))
                text = step.digest

                self.audit.write(Step(
                    job_id=job_id, role=role, action="tool", latency_ms=round(tool_ms, 2),
                    call={"name": name}, tier="tool",
                    signals={"digest_tokens": count_tokens(step.digest)},
                    error=result.get("error") if isinstance(result, dict) else None,
                ))
                step.latency_ms += tool_ms

            else:
                out.finished = "max_steps"

        except Cancelled as exc:
            out.finished, out.error = "cancelled", str(exc)
        except DeadlineExceeded as exc:
            out.finished, out.error = "error", f"deadline: {exc}"
        except CircuitOpen as exc:
            out.finished, out.error = "error", f"circuit open: {exc}"
        except PoolError as exc:
            out.finished, out.error = "error", str(exc)
        return out

    # -------------------------------------------------------------- helpers

    def _tool_or_none(self, name: str):
        try:
            return self.registry.get(name)
        except ToolError:
            return None

    def _validate(self, call: dict, ctx: dict | None) -> tuple[Any, list[str]]:
        """Grammar guarantees shape; this restores meaning.

        Also the place where an MCP tool's dropped constraints are re-checked:
        `tools.mcp.narrow_schema` deliberately discards what the grammar cannot
        express, and the original schema is authoritative here.
        """
        name = call.get("name", "")
        arguments = call.get("arguments") or {}
        cls = self.contracts.get(name)
        if cls is not None:
            from .contracts import parse_call

            obj, problems = parse_call(cls, arguments, ctx)
            return obj, problems
        tool = self._tool_or_none(name)
        if tool is None:
            return None, [f"unknown tool: {name}"]
        return arguments, _check_against_schema(arguments, tool.schema)

    async def _invoke_side_effecting(self, tool, arguments: dict, job_id: str,
                                     name: str) -> Any:
        key = _idempotency_key(job_id, name, arguments)
        try:
            return await asyncio.wait_for(
                tool.invoke(**arguments, idempotency_key=key)  # type: ignore[misc]
                if _accepts_key(tool.invoke) else tool(**arguments),
                timeout=self.deadline_ms * 20 / 1000)
        except TypeError:
            return await tool(**arguments)


def _accepts_key(fn) -> bool:
    import inspect

    try:
        return "idempotency_key" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _idempotency_key(job_id: str, name: str, arguments: dict) -> str:
    payload = json.dumps({"j": job_id, "n": name, "a": arguments}, sort_keys=True)
    return content_hash(payload).split(":", 1)[1]


def _short(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _check_against_schema(arguments: dict, schema: dict) -> list[str]:
    """Minimal JSON-schema check for tools with no Pydantic contract.

    Only the constraints the grammar might have dropped: required fields,
    enums, bounds, patterns and lengths.
    """
    import re

    params = schema.get("parameters", {})
    props: dict[str, Any] = params.get("properties", {})
    problems: list[str] = []

    for name in params.get("required", []):
        if name not in arguments:
            problems.append(f"missing required argument: {name}")

    for name, value in arguments.items():
        spec = props.get(name)
        if spec is None:
            problems.append(f"unexpected argument: {name}")
            continue
        kind = spec.get("type")
        if kind == "integer" and not isinstance(value, int):
            problems.append(f"{name}: expected integer")
        elif kind == "number" and not isinstance(value, (int, float)):
            problems.append(f"{name}: expected number")
        elif kind == "boolean" and not isinstance(value, bool):
            problems.append(f"{name}: expected boolean")
        elif kind == "string" and not isinstance(value, str):
            problems.append(f"{name}: expected string")
        elif kind == "array" and not isinstance(value, list):
            problems.append(f"{name}: expected array")

        if "enum" in spec and value not in spec["enum"]:
            problems.append(f"{name}: {value!r} not in {spec['enum']}")
        if isinstance(value, str):
            if "pattern" in spec and not re.match(spec["pattern"], value):
                problems.append(f"{name}: does not match {spec['pattern']}")
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                problems.append(f"{name}: longer than {spec['maxLength']}")
            if "minLength" in spec and len(value) < spec["minLength"]:
                problems.append(f"{name}: shorter than {spec['minLength']}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                problems.append(f"{name}: below minimum {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                problems.append(f"{name}: above maximum {spec['maximum']}")
    return problems


def build_signals(*, route: Envelope | None = None, verify: Envelope | None = None,
                  verify_parsed: Any = None, validation: bool | None = None,
                  problems: Sequence[str] = (), retrieval_agreement: float | None = None,
                  self_consistency: float | None = None,
                  query: str = "", english_only: bool = True) -> Signals:
    """Assemble the gate's inputs from what the pipeline produced.

    Note the care with `confidence`: a tuned worker returns None, and None must
    stay None rather than becoming a zero the calibrator reads as 'certainly
    wrong'.
    """
    return Signals(
        route_confidence=route.confidence if route else None,
        verify_confidence=verify.confidence if verify else None,
        verify_supported=(getattr(verify_parsed, "supported", None)
                          if verify_parsed is not None else None),
        validation=validation,
        retrieval_agreement=retrieval_agreement,
        self_consistency=self_consistency,
        in_distribution=score_in_distribution(query, english_only=english_only) if query else None,
        problems=list(problems),
    )
