"""The voice agent: a state machine that never blocks on inference.

The requirement was explicit -- while an inference is running the agent must
stay conversational and must not get locked in the loop; when the answer
arrives it should *describe* what it produced rather than read it out, and only
read the detail when asked.

So the agent:

  * runs as its own asyncio task and only ever *subscribes* to job events,
  * dispatches new work with `create_task` and immediately goes back to
    listening,
  * cancels the in-flight job the moment the user starts speaking (barge-in),
    stopping TTS within ~150 ms,
  * emits a heartbeat line every few seconds while a job is open, from a
    rotating pool so it does not repeat itself,
  * narrates from the structured result, and streams the prose only on an
    explicit "read it out".
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable

from .events import EventBus, JobEvent, JobState
from .io import NullSpeechIn, NullSpeechOut, SpeechIn, SpeechOut
from .narration import Narrator

READ_OUT_PHRASES = ("read it out", "read that out", "read it", "read the detail",
                    "go on", "full answer", "read them out")
STOP_PHRASES = ("stop", "cancel", "never mind", "nevermind", "forget it", "quiet")


class VoiceState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    WORKING = "working"
    SPEAKING = "speaking"


@dataclass
class VoiceAgent:
    bus: EventBus
    submit: Callable[[str], Awaitable[Any]]          # hands a query to the orchestrator
    stt: SpeechIn = field(default_factory=NullSpeechIn)
    tts: SpeechOut = field(default_factory=NullSpeechOut)
    narrator: Narrator = field(default_factory=Narrator)
    heartbeat_s: float = 6.0
    barge_in_ms: int = 150

    state: VoiceState = VoiceState.IDLE
    _job: asyncio.Task | None = None
    _job_id: str | None = None
    _last_answer: Any = None
    _last_prose: Callable[[], AsyncIterator[str]] | None = None
    _speaking_task: asyncio.Task | None = None
    _stop = None
    _queue = None

    def __post_init__(self) -> None:
        self._stop = asyncio.Event()
        # Subscribe now, not inside run(). A job dispatched before run()'s first
        # await would otherwise publish into a bus nobody is listening to, and
        # the answer would be silently dropped.
        self._queue = self.bus.subscribe()

    # ------------------------------------------------------------- lifecycle

    async def run(self) -> None:
        """Two independent loops: ears and events. Neither awaits a job."""
        await self.stt.start()
        listener = asyncio.create_task(self._listen_loop(), name="voice-listen")
        events = asyncio.create_task(self._event_loop(), name="voice-events")
        beats = asyncio.create_task(self._heartbeat_loop(), name="voice-heartbeat")
        try:
            await self._stop.wait()
        finally:
            for task in (listener, events, beats):
                task.cancel()
            await self.stt.stop()
            await self.tts.stop()

    async def shutdown(self) -> None:
        self._stop.set()

    # ----------------------------------------------------------------- ears

    async def _listen_loop(self) -> None:
        async for utterance in self.stt.listen():
            text = utterance.strip()
            if not text:
                continue
            await self.on_utterance(text)

    async def on_utterance(self, text: str) -> None:
        """Every inbound utterance, from the mic or from a text UI."""
        lowered = text.lower().strip(" .!?")

        # Barge-in: the user talking always wins over the agent talking.
        if self.tts.busy:
            await self._interrupt()

        if any(p in lowered for p in STOP_PHRASES):
            await self.cancel_current("user asked to stop")
            await self._say("Stopped.")
            return

        if any(p in lowered for p in READ_OUT_PHRASES):
            await self._read_out()
            return

        # A new request supersedes whatever is running.
        if self._job and not self._job.done():
            await self.cancel_current("superseded by a new request")

        self.state = VoiceState.WORKING
        self._job = asyncio.create_task(self._dispatch(text), name="voice-job")
        # Deliberately NOT awaited: the loop goes straight back to listening.

    async def _dispatch(self, text: str) -> None:
        try:
            await self.submit(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - narrated, not swallowed
            await self._say("Something went wrong on my side. Nothing was changed.")
            self.state = VoiceState.IDLE
            raise exc from None

    async def cancel_current(self, reason: str = "cancelled") -> None:
        if self._job and not self._job.done():
            self._job.cancel()
            try:
                await asyncio.wait_for(self._job, timeout=0.5)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        self._job = None
        self._job_id = None
        self.state = VoiceState.IDLE

    async def _interrupt(self) -> None:
        """Stop speaking fast. The budget is ~150 ms end to end."""
        started = time.perf_counter()
        await self.tts.stop()
        if self._speaking_task and not self._speaking_task.done():
            self._speaking_task.cancel()
        elapsed = (time.perf_counter() - started) * 1000
        if elapsed > self.barge_in_ms:
            # Not fatal, but worth knowing: a slow TTS backend makes the agent
            # feel like it is talking over the user.
            self.bus.emit(self._job_id or "-", JobState.HEARTBEAT,
                          slow_barge_in_ms=round(elapsed, 1))

    # --------------------------------------------------------------- events

    async def _event_loop(self) -> None:
        try:
            while True:
                event: JobEvent = await self._queue.get()
                await self._handle(event)
        finally:
            self.bus.unsubscribe(self._queue)

    async def _handle(self, event: JobEvent) -> None:
        if event.state is JobState.ACCEPTED:
            self._job_id = event.job_id
            self._last_answer = None
            self._last_prose = None

        if event.state is JobState.ANSWERED:
            self._last_answer = event.payload.get("result")
            self._last_prose = event.payload.get("prose")
            self.state = VoiceState.IDLE
        elif event.terminal:
            self.state = VoiceState.IDLE

        line = self.narrator.for_event(event)
        if line:
            await self._say(line)

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_s)
            if self.state is VoiceState.WORKING and self._job and not self._job.done():
                if not self.tts.busy:
                    self.bus.emit(self._job_id or "-", JobState.HEARTBEAT)

    # --------------------------------------------------------------- speech

    async def _say(self, text: str) -> None:
        self.state = VoiceState.SPEAKING if self.state is not VoiceState.WORKING else self.state
        self._speaking_task = asyncio.create_task(self.tts.speak(text))
        try:
            await self._speaking_task
        except asyncio.CancelledError:
            pass
        if self.state is VoiceState.SPEAKING:
            self.state = VoiceState.IDLE

    async def _read_out(self) -> None:
        """Only now do we read the prose, and it streams sentence by sentence
        so the first word lands about a second before the last one is written."""
        if self._last_prose is not None:
            self._speaking_task = asyncio.create_task(
                self.tts.speak_stream(self._last_prose()))
            try:
                await self._speaking_task
            except asyncio.CancelledError:
                pass
            return
        if self._last_answer is not None:
            await self._say(
                "That is all I have -- there is no longer version to read. "
                "No larger model was needed for this one.")
            return
        await self._say("There is nothing to read out yet.")
