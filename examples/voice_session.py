"""The voice contract, demonstrated without a microphone.

Watch for three things in the output:

  1. the acknowledgement lands immediately, long before the answer;
  2. "still working" lines keep arriving while a slow tier runs -- the agent is
     never locked inside the inference;
  3. the answer is *described* from the structured result. The prose is only
     spoken after an explicit "read it out".

    python examples/voice_session.py
"""

import asyncio
from datetime import datetime

from needlepool import Assistant, Settings
from needlepool.kb.base import Document
from needlepool.voice.io import NullSpeechOut


class PrintingVoice(NullSpeechOut):
    """A SpeechOut that prints instead of synthesising, with timestamps so the
    ordering is visible."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    async def speak(self, text: str) -> None:
        elapsed = asyncio.get_running_loop().time() - self.clock
        print(f"  [{elapsed:5.2f}s] 🔊 {text}")
        await super().speak(text)


async def main() -> None:
    settings = Settings()
    settings.engine_impl = "stub"
    settings.request_deadline_ms = 5000

    async with await Assistant.create(settings=settings) as app:
        app.index.upsert([
            Document(id="m1", source="mail", title="Chennai lease draft",
                     body="Attaching the revised lease for the Chennai office.",
                     sender="Ramesh", folder="legal",
                     sent_at=datetime(2026, 3, 12), has_attachment=True),
            Document(id="m2", source="mail", title="Re: Chennai lease draft",
                     body="Noted, reviewing by Friday.", sender="Asha",
                     folder="legal", sent_at=datetime(2026, 3, 14)),
        ])

        clock = asyncio.get_running_loop().time()
        voice = app.voice(tts=PrintingVoice(clock), heartbeat_s=0.4)
        runner = asyncio.create_task(voice.run())

        print("user: what did Ramesh send about the lease")
        await voice.on_utterance("what did Ramesh send about the lease")

        # The agent is responsive the entire time this sleep runs.
        await asyncio.sleep(1.2)

        print("\nuser: read it out")
        await voice.on_utterance("read it out")
        await asyncio.sleep(0.6)

        print("\nuser: (interrupting) stop")
        await voice.on_utterance("stop")
        await asyncio.sleep(0.2)

        await voice.shutdown()
        runner.cancel()


if __name__ == "__main__":
    asyncio.run(main())
