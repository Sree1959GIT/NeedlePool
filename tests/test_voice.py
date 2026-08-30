"""The voice contract: never blocks, always interruptible, describes rather
than reads out."""

import asyncio
from datetime import date, datetime, timedelta

import pytest

from needlepool.contracts import Commitment, InvoiceRecord
from needlepool.kb.base import Document, SearchHit
from needlepool.voice.agent import VoiceAgent, VoiceState
from needlepool.voice.events import EventBus, JobState
from needlepool.voice.io import NullSpeechOut
from needlepool.voice.narration import Narrator, narrate


def hit(sender, day, subject="Chennai lease", attach=False):
    return SearchHit(Document(id=f"m{day}", source="mail", title=subject, sender=sender,
                              sent_at=datetime.combine(day, datetime.min.time()),
                              has_attachment=attach), 0.9)


def test_narrates_retrieval_from_structure_not_prose():
    today = date.today()
    hits = [hit("Ramesh", today - timedelta(days=20)),
            hit("Ramesh", today - timedelta(days=4), attach=True)]
    line = Narrator(seed=1).retrieved(hits)
    assert line.startswith("Two messages from Ramesh")
    assert "attachment" in line
    assert "{" not in line and "[" not in line     # never a payload


def test_narrates_a_contract_via_its_template():
    line = narrate(Commitment(who="Asha", what="review the lease", due="2026-09-04"))
    assert line.startswith("Asha committed to review the lease")
    assert "due" in line


def test_narrates_an_unknown_dict_readably():
    line = narrate({"count": 3, "sender": "Ramesh", "subject": None})
    assert "count 3" in line.lower()
    assert "None" not in line


def test_answered_offers_the_readout_rather_than_doing_it():
    line = Narrator(seed=2).answered(InvoiceRecord(vendor="Acme", total=1200, currency="INR"))
    assert "read it out" in line.lower()


def test_no_readout_offer_when_there_is_no_detail():
    """Offering detail that does not exist is a small lie that makes a voice
    agent feel untrustworthy."""
    line = Narrator(seed=2).answered({"count": 1}, has_detail=False)
    assert "read it out" not in line.lower()


def test_lookup_result_is_spoken_from_fields():
    line = Narrator(seed=3).answered(
        {"count": 3, "sender": "Ramesh", "date": "2026-03-12",
         "subject": "Chennai lease draft", "message_id": "m1"}, has_detail=False)
    assert line.startswith("Three messages")
    assert "Ramesh" in line and "March" in line


def test_flagged_answers_say_so():
    line = Narrator(seed=2).answered({"count": 1}, flagged=True)
    assert any(p.lower() in line.lower() for p in ("i think you mean", "my best read is"))


@pytest.mark.asyncio
async def test_agent_does_not_block_on_a_slow_job():
    """The core requirement: a five-second inference must not stop the agent
    from talking or from hearing the next utterance."""
    bus = EventBus()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_submit(query: str):
        started.set()
        await release.wait()
        bus.emit("job1", JobState.ANSWERED,
                 result={"count": 1, "message_id": "m1", "sender": "Ramesh"})

    tts = NullSpeechOut()
    agent = VoiceAgent(bus=bus, submit=slow_submit, tts=tts, heartbeat_s=0.05)
    runner = asyncio.create_task(agent.run())
    try:
        await agent.on_utterance("what did Ramesh send")
        await asyncio.wait_for(started.wait(), timeout=1)
        assert agent.state is VoiceState.WORKING

        # The agent is still responsive while the job runs.
        await asyncio.sleep(0.2)
        assert any("still" in s.lower() or "moment" in s.lower() or "look" in s.lower()
                   for s in tts.said)

        release.set()
        await asyncio.sleep(0.2)
        # The answer is described from the structured result, not read out.
        assert any("message" in s.lower() for s in tts.said)
    finally:
        await agent.shutdown()
        runner.cancel()


@pytest.mark.asyncio
async def test_barge_in_cancels_the_running_job():
    bus = EventBus()
    cancelled = asyncio.Event()

    async def never_finishes(query: str):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    agent = VoiceAgent(bus=bus, submit=never_finishes, tts=NullSpeechOut())
    runner = asyncio.create_task(agent.run())
    try:
        await agent.on_utterance("summarise the lease thread")
        await asyncio.sleep(0.05)
        await agent.on_utterance("stop")
        await asyncio.wait_for(cancelled.wait(), timeout=1)
        assert agent.state is VoiceState.IDLE
    finally:
        await agent.shutdown()
        runner.cancel()


@pytest.mark.asyncio
async def test_read_out_streams_only_on_request():
    bus = EventBus()

    async def prose():
        for piece in ("The lease was sent on the twelfth. ", "Asha replied two days later."):
            yield piece

    async def submit(query: str):
        bus.emit("j", JobState.ANSWERED, result={"count": 2}, prose=lambda: prose())

    tts = NullSpeechOut()
    agent = VoiceAgent(bus=bus, submit=submit, tts=tts)
    runner = asyncio.create_task(agent.run())
    try:
        await agent.on_utterance("what happened with the lease")
        await asyncio.sleep(0.15)
        before = list(tts.said)
        assert not any("twelfth" in s for s in before)   # not read out yet

        await agent.on_utterance("read it out")
        await asyncio.sleep(0.15)
        assert any("twelfth" in s for s in tts.said)
    finally:
        await agent.shutdown()
        runner.cancel()


@pytest.mark.asyncio
async def test_bus_never_drops_a_terminal_event():
    bus = EventBus(queue_size=2)
    q = bus.subscribe()
    for i in range(10):
        bus.emit("j", JobState.HEARTBEAT, i=i)
    bus.emit("j", JobState.ANSWERED, result={})
    seen = []
    while not q.empty():
        seen.append(q.get_nowait().state)
    assert JobState.ANSWERED in seen


@pytest.mark.asyncio
async def test_new_request_supersedes_the_old_one():
    bus = EventBus()
    running = []

    async def submit(query: str):
        running.append(query)
        await asyncio.sleep(5)

    agent = VoiceAgent(bus=bus, submit=submit, tts=NullSpeechOut())
    runner = asyncio.create_task(agent.run())
    try:
        await agent.on_utterance("first question")
        await asyncio.sleep(0.05)
        await agent.on_utterance("actually, second question")
        await asyncio.sleep(0.05)
        assert running == ["first question", "actually, second question"]
    finally:
        await agent.shutdown()
        runner.cancel()
