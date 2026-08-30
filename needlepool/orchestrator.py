"""The assistant: route → plan → retrieve → verify → gate → answer or escalate.

Everything above this file is a mechanism; this is the policy that uses them.
The shape of one turn:

    N-ROUTE (base, calibrated)      ~60 ms   what kind of request is this
    N-PLAN  (tuned, no confidence) ~120 ms   a typed MailQuery
    retrieval (no model)            ~80 ms   FTS5 + vectors
    N-VERIFY (base, calibrated)     ~70 ms   is that plan supported by what came back
    gate                             ~1 ms   act / act-and-say-so / escalate
    → answer from structure, or hand to the heavy tier

Two thirds of real queries never get past the retrieval step, which is the
entire point: those finish in well under a second, and the escalation rate --
not raw model accuracy -- is the number worth optimising.

Every stage publishes an event. The voice agent listens; it never waits.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any, AsyncIterator, Callable

from .audit import AuditLog, NullAudit, Step, content_hash
from .budget import Budget
from .contracts import MailQuery, NoteWrite, Route, Verdict
from .driver import CancellationToken, Driver, build_signals
from .gate import Gate, score_retrieval_agreement
from .kb.base import SearchHit
from .llm.base import ANSWER_SYSTEM, GuardModel, NullGuard, build_answer_prompt
from .pool import CircuitOpen, DeadlineExceeded, NeedlePool, PoolError
from .roles import ACT, EXTRACT_COMMITMENT, EXTRACT_INVOICE, PLAN, ROUTE, VERIFY, verify_prompt
from .tools.registry import ToolRegistry
from .voice.events import EventBus, JobState


@dataclass
class Answer:
    job_id: str
    kind: str                       # lookup | extraction | action | synthesis | refusal | error
    result: Any = None
    hits: list[SearchHit] = field(default_factory=list)
    prose: str = ""
    tier: str = "needle"            # needle | ollama | cloud | none
    p: float = 0.0
    decision: str = ""
    flagged: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return round(sum(self.timings.values()), 1)


class Orchestrator:
    def __init__(self, pool: NeedlePool, index, registry: ToolRegistry, *,
                 gate: Gate | None = None, guard: GuardModel | None = None,
                 bus: EventBus | None = None, audit: AuditLog | NullAudit | None = None,
                 budget: Budget | None = None, vault=None,
                 english_only: bool = True, max_answer_tokens: int = 400):
        self.pool = pool
        self.index = index
        self.registry = registry
        self.gate = gate or Gate()
        self.guard = guard or NullGuard()
        self.bus = bus or EventBus()
        self.audit = audit or NullAudit()
        self.budget = budget or Budget()
        self.vault = vault
        self.english_only = english_only
        self.max_answer_tokens = max_answer_tokens
        self.driver = Driver(pool, registry, gate=self.gate, budget=self.budget,
                             audit=self.audit)
        self._senders: set[str] | None = None

    # ---------------------------------------------------------------- public

    async def ask(self, query: str, *, token: CancellationToken | None = None) -> Answer:
        job = uuid.uuid4().hex[:12]
        token = token or CancellationToken()
        answer = Answer(job, "error")
        clock: dict[str, float] = {}
        self.bus.emit(job, JobState.ACCEPTED, query_hash=content_hash(query))

        try:
            # ---- 1. route (base weights: this is a calibrated gate signal)
            t0 = time.perf_counter()
            route_step = await self.driver.turn(ROUTE, query, job_id=job, token=token,
                                                ctx=self._ctx())
            clock["route"] = _ms(t0)
            route = route_step.parsed if isinstance(route_step.parsed, Route) else None
            destination = route.destination if route else "mail"
            self.bus.emit(job, JobState.ROUTED, destination=destination)

            if destination == "chitchat":
                answer = Answer(job, "refusal", prose="", tier="none",
                                decision="refuse", timings=clock)
                self.bus.emit(job, JobState.REFUSED, reason="conversational")
                return answer

            if destination in ("notes", "action") and self.vault is not None:
                return await self._action_turn(job, query, route_step, clock, token)

            # ---- 2. plan (tuned: no confidence here, by construction)
            t0 = time.perf_counter()
            plan_step = await self.driver.turn(
                PLAN, query, job_id=job, token=token, ctx=self._ctx(),
                samples=2 if self.gate.config.tau_high > 0 else 1)
            clock["plan"] = _ms(t0)
            plan = plan_step.parsed if isinstance(plan_step.parsed, MailQuery) else None

            if plan is None or plan_step.envelope.refused:
                self.bus.emit(job, JobState.REFUSED, reason="no plan")
                return Answer(job, "refusal", tier="none", decision="refuse",
                              problems=plan_step.problems, timings=clock)

            consistency = _consistency_of(plan_step)

            # ---- 3. retrieval (no model at all)
            t0 = time.perf_counter()
            hits = await asyncio.to_thread(self._search, plan, destination)
            clock["retrieve"] = _ms(t0)
            self.bus.emit(job, JobState.RETRIEVED, hits=hits, plan=plan, n=len(hits))
            token.raise_if_cancelled()

            # ---- 4. verify (base weights: the only calibrated head left)
            t0 = time.perf_counter()
            verify_step = await self.driver.turn(
                VERIFY, verify_prompt(query, plan_step.call or {},
                                      [h.digest() for h in hits]),
                job_id=job, token=token)
            clock["verify"] = _ms(t0)
            verdict = verify_step.parsed if isinstance(verify_step.parsed, Verdict) else None

            # ---- 5. gate
            signals = build_signals(
                route=route_step.envelope, verify=verify_step.envelope,
                verify_parsed=verdict,
                validation=not plan_step.problems,
                problems=plan_step.problems,
                retrieval_agreement=score_retrieval_agreement(plan, hits),
                self_consistency=consistency,
                query=query, english_only=self.english_only)
            decision = self.gate.decide(signals)
            self.bus.emit(job, JobState.VERIFIED, p=decision.p, decision=decision.action)
            self.audit.write(Step(
                job_id=job, role="gate", action="gate", gate_p=decision.p,
                decision=decision.action, signals=_signal_dict(signals),
                problems=signals.problems, call=plan_step.call,
                latency_ms=sum(clock.values())))

            answer = Answer(job, "lookup", result=plan, hits=hits, p=decision.p,
                            decision=decision.action,
                            flagged=decision.action == "act_flagged", timings=clock)

            # ---- 6. act, or escalate
            if decision.acted and hits and _is_lookup(query):
                answer.result = _lookup_result(plan, hits)
                self.bus.emit(job, JobState.ANSWERED, result=answer.result,
                              flagged=answer.flagged,
                              prose=self._prose_factory(query, hits))
                return answer

            if decision.acted and hits:
                return await self._synthesise(job, query, hits, answer, token)

            if not decision.acted:
                self.bus.emit(job, JobState.ESCALATED, reason=decision.reason)
                answer.problems.append(decision.reason)
                return await self._synthesise(job, query, hits, answer, token,
                                              escalated=True)

            self.bus.emit(job, JobState.REFUSED, reason="nothing matched")
            answer.kind = "refusal"
            return answer

        except asyncio.CancelledError:
            self.bus.emit(job, JobState.CANCELLED)
            raise
        except (DeadlineExceeded, CircuitOpen, PoolError) as exc:
            # The Needle tier is unwell; fall through to the heavy tier rather
            # than failing the user's question.
            self.bus.emit(job, JobState.ESCALATED, reason=str(exc))
            answer.problems.append(str(exc))
            hits = await asyncio.to_thread(
                self.index.search, terms=query, top_k=8)
            return await self._synthesise(job, query, hits, answer, token, escalated=True)
        except Exception as exc:  # noqa: BLE001
            self.bus.emit(job, JobState.FAILED, error=str(exc))
            answer.kind = "error"
            answer.problems.append(str(exc))
            return answer

    async def extract(self, text: str, *, kind: str = "commitment",
                      token: CancellationToken | None = None) -> Answer:
        """Structured capture from one passage.

        Extraction and tool calling are the same operation in Needle -- the only
        difference is the schema -- so this is the same machinery as `ask`, run
        one chunk at a time because the window is 256 tokens.
        """
        role = {"commitment": EXTRACT_COMMITMENT, "invoice": EXTRACT_INVOICE}[kind]
        job = uuid.uuid4().hex[:12]
        self.bus.emit(job, JobState.ACCEPTED)
        chunks = self.budget.chunk(text)
        results: list[Any] = []
        clock: dict[str, float] = {}
        for i, chunk in enumerate(chunks[:8]):
            t0 = time.perf_counter()
            step = await self.driver.turn(role, chunk, job_id=job, token=token)
            clock[f"chunk{i}"] = _ms(t0)
            if step.parsed is not None and not step.problems:
                results.append(step.parsed)
        answer = Answer(job, "extraction", result=results, timings=clock,
                        decision="act" if results else "refuse")
        self.bus.emit(job, JobState.ANSWERED if results else JobState.REFUSED,
                      result=results)
        return answer

    # --------------------------------------------------------------- helpers

    def _ctx(self) -> dict:
        if self._senders is None:
            try:
                self._senders = self.index.senders()
            except Exception:
                self._senders = set()
        return {"today": date.today(), "known_senders": self._senders}

    def _search(self, plan: MailQuery, destination: str) -> list[SearchHit]:
        source = "vault" if destination == "notes" else None
        return self.index.search(
            terms=plan.terms, sender=plan.sender,
            folder=plan.folder, after=plan.after, before=plan.before,
            has_attachment=plan.has_attachment, top_k=plan.top_k, source=source)

    async def _action_turn(self, job: str, query: str, route_step, clock, token) -> Answer:
        """Notes and actions go through N-ACT with the full side-effect
        discipline: two-of-two agreement, validation, and an idempotency key."""
        t0 = time.perf_counter()
        step = await self.driver.turn(ACT, query, job_id=job, token=token,
                                      ctx=self._ctx(), samples=2)
        clock["act"] = _ms(t0)
        action = step.parsed if isinstance(step.parsed, NoteWrite) else None
        if action is None:
            self.bus.emit(job, JobState.REFUSED, reason="no action understood")
            return Answer(job, "refusal", decision="refuse", timings=clock,
                          problems=step.problems)

        t0 = time.perf_counter()
        verify_step = await self.driver.turn(
            VERIFY, verify_prompt(query, step.call or {}, []), job_id=job, token=token)
        clock["verify"] = _ms(t0)
        verdict = verify_step.parsed if isinstance(verify_step.parsed, Verdict) else None

        signals = build_signals(
            route=route_step.envelope, verify=verify_step.envelope, verify_parsed=verdict,
            validation=not step.problems, problems=step.problems,
            self_consistency=_consistency_of(step), query=query,
            english_only=self.english_only)
        decision = self.gate.decide(signals, side_effects=True)
        self.audit.write(Step(job_id=job, role=ACT, action="gate", gate_p=decision.p,
                              decision=decision.action, call=step.call,
                              signals=_signal_dict(signals)))

        if not decision.acted:
            self.bus.emit(job, JobState.ESCALATED, reason=decision.reason)
            return Answer(job, "action", result=action, p=decision.p,
                          decision=decision.action, timings=clock,
                          problems=[decision.reason])

        t0 = time.perf_counter()
        written = await asyncio.to_thread(
            self.vault.write, action, idempotency_key=job)
        clock["write"] = _ms(t0)
        answer = Answer(job, "action", result=written, p=decision.p,
                        decision=decision.action,
                        flagged=decision.action == "act_flagged", timings=clock)
        self.bus.emit(job, JobState.ANSWERED, result=written, flagged=answer.flagged)
        return answer

    async def _synthesise(self, job: str, query: str, hits: list[SearchHit],
                          answer: Answer, token, escalated: bool = False) -> Answer:
        if not await self.guard.available():
            # No heavy tier configured. An escalation becomes an honest refusal
            # rather than a confident wrong answer, which is the right failure
            # mode for a business process.
            answer.tier = "none"
            if escalated:
                answer.kind = "refusal"
                self.bus.emit(job, JobState.REFUSED, reason="no guard model configured")
                return answer
            # No synthesis available, but the retrieval succeeded -- answer from
            # the structure rather than pretending there is nothing. A plan is
            # not an answer, so convert it to one.
            if hits and isinstance(answer.result, MailQuery):
                answer.result = _lookup_result(answer.result, hits)
            self.bus.emit(job, JobState.ANSWERED, result=answer.result,
                          flagged=answer.flagged)
            return answer

        self.bus.emit(job, JobState.ESCALATED, reason="synthesis")
        t0 = time.perf_counter()
        prompt = build_answer_prompt(query, hits)
        reply = await self.guard.generate(prompt, system=ANSWER_SYSTEM,
                                          max_tokens=self.max_answer_tokens)
        answer.timings["synthesis"] = _ms(t0)
        answer.kind = "synthesis"
        answer.tier = "ollama"
        answer.prose = reply.text
        answer.result = answer.result or {"summary": reply.text[:200]}
        self.audit.write(Step(job_id=job, role="guard", action="escalate", tier="ollama",
                              latency_ms=answer.timings["synthesis"],
                              signals={"decode_tps": reply.decode_tps,
                                       "first_token_ms": reply.first_token_ms}))
        self.bus.emit(job, JobState.ANSWERED, result=answer.result,
                      flagged=answer.flagged,
                      summary=_one_line(reply.text),
                      prose=self._prose_factory(query, hits, cached=reply.text))
        return answer

    def _prose_factory(self, query: str, hits: list[SearchHit],
                       cached: str | None = None) -> Callable[[], AsyncIterator[str]]:
        """Deferred prose. Nothing is generated unless the user says 'read it
        out' -- which is why the fast path stays fast."""
        guard, budget = self.guard, self.max_answer_tokens

        async def stream() -> AsyncIterator[str]:
            if cached:
                for sentence in cached.split(". "):
                    yield sentence + ". "
                return
            if not await guard.available():
                yield "There is no larger model configured to write that out."
                return
            async for piece in guard.stream(build_answer_prompt(query, hits),
                                            system=ANSWER_SYSTEM, max_tokens=budget):
                yield piece

        return stream


# --------------------------------------------------------------------------


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _is_lookup(query: str) -> bool:
    """Structured-lookup questions are answered from the index alone -- no
    generation, no heavy tier, ~340 ms. This is the class that makes the whole
    architecture worth building."""
    low = query.lower()
    starts = ("when ", "who ", "which ", "did ", "do i have", "is there",
              "how many", "what time", "where is", "find ", "show me", "list ")
    return low.startswith(starts) or " how many " in low


def _lookup_result(plan: MailQuery, hits: list[SearchHit]) -> dict:
    top = hits[0]
    return {
        "count": len(hits),
        "sender": top.doc.sender or None,
        "subject": top.doc.title or None,
        "date": top.doc.day.isoformat() if top.doc.day else None,
        "message_id": top.doc.id,
        "after": plan.after, "before": plan.before,
        "others": [h.digest() for h in hits[1:4]],
    }


def _consistency_of(step) -> float | None:
    if not step.digest:
        return None
    import json

    try:
        return json.loads(step.digest).get("self_consistency")
    except ValueError:
        return None


def _signal_dict(signals) -> dict:
    from dataclasses import asdict

    data = asdict(signals)
    data.pop("notes", None)
    return data


def _one_line(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    cut = text[:n]
    return cut[: cut.rfind(" ")] + "…"
