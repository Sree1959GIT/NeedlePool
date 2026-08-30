"""The event bus that keeps the voice agent out of the inference loop.

The rule the whole voice design rests on: **the voice agent subscribes, it
never awaits a job**. The orchestrator publishes state transitions; the agent
reacts to them. That is what makes perceived latency ~700 ms regardless of
whether the answer came from a 45M model in 300 ms or a cloud call in 5 s.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable


class JobState(str, Enum):
    ACCEPTED = "accepted"          # heard and understood enough to start
    ROUTED = "routed"              # intent known
    PLANNED = "planned"            # retrieval plan produced
    RETRIEVED = "retrieved"        # hits in hand
    VERIFIED = "verified"          # gate has decided
    ESCALATED = "escalated"        # handed to the heavy tier
    PARTIAL = "partial"            # streaming tokens are arriving
    ANSWERED = "answered"          # final structured result
    REFUSED = "refused"
    FAILED = "failed"
    CANCELLED = "cancelled"
    HEARTBEAT = "heartbeat"        # still working, ~6 s cadence


@dataclass
class JobEvent:
    job_id: str
    state: JobState
    payload: dict[str, Any] = field(default_factory=dict)
    at: float = field(default_factory=time.time)

    @property
    def terminal(self) -> bool:
        return self.state in (JobState.ANSWERED, JobState.REFUSED,
                              JobState.FAILED, JobState.CANCELLED)


Handler = Callable[[JobEvent], Awaitable[None] | None]


class EventBus:
    """Fan-out with no back-pressure onto the publisher.

    A slow subscriber (TTS, a UI websocket) must never slow down inference, so
    publish is fire-and-forget into per-subscriber queues, and a subscriber
    that falls behind drops its oldest non-terminal events rather than
    blocking the pipeline.
    """

    def __init__(self, queue_size: int = 64):
        self._queues: list[asyncio.Queue] = []
        self._handlers: list[Handler] = []
        self._queue_size = queue_size

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        self._queues.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._queues:
            self._queues.remove(q)

    def on(self, handler: Handler) -> Handler:
        self._handlers.append(handler)
        return handler

    def publish(self, event: JobEvent) -> None:
        for q in self._queues:
            while True:
                try:
                    q.put_nowait(event)
                    break
                except asyncio.QueueFull:
                    try:
                        dropped = q.get_nowait()
                        if dropped.terminal:      # never drop a terminal event
                            q.put_nowait(dropped)
                            break
                    except asyncio.QueueEmpty:
                        break
        for handler in self._handlers:
            result = handler(event)
            if asyncio.iscoroutine(result):
                asyncio.ensure_future(result)

    def emit(self, job_id: str, state: JobState, **payload: Any) -> JobEvent:
        event = JobEvent(job_id, state, payload)
        self.publish(event)
        return event
