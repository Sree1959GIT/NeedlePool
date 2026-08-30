"""Smallest useful thing: index a few messages, ask a question, watch the gate.

Runs with no engine binary and no models -- `engine_impl="stub"` substitutes a
deterministic stand-in so you can see the whole pipeline before installing
anything. Drop that line once `cactus-needle` is installed.

    python examples/quickstart.py
"""

import asyncio
from datetime import datetime

from needlepool import Assistant, Settings
from needlepool.kb.base import Document


SAMPLE = [
    Document(id="m1", source="mail", title="Chennai lease draft",
             body="Attaching the revised lease for the Chennai office. "
                  "Please review clause 7 on the renewal option.",
             sender="Ramesh", folder="legal",
             sent_at=datetime(2026, 3, 12, 9, 30), has_attachment=True),
    Document(id="m2", source="mail", title="Re: Chennai lease draft",
             body="Noted. I will review by Friday and revert with comments.",
             sender="Asha", folder="legal", sent_at=datetime(2026, 3, 14, 11, 0)),
    Document(id="m3", source="mail", title="Invoice 4471",
             body="Invoice from Acme Corp for 120000 INR, due 2026-04-01.",
             sender="accounts@acme.example", folder="finance",
             sent_at=datetime(2026, 6, 1, 8, 0), has_attachment=True),
]

QUESTIONS = [
    "who sent the Chennai lease draft",
    "anything from Ramesh in March about the lease",
    "sing me a song",                       # nothing serves this: expect a refusal
]


async def main() -> None:
    settings = Settings()
    settings.engine_impl = "stub"           # remove once the engine is installed
    settings.request_deadline_ms = 5000     # the stub is slower than the real thing

    async with await Assistant.create(settings=settings) as app:
        app.index.upsert(SAMPLE)

        for question in QUESTIONS:
            answer = await app.ask(question)
            print(f"\n> {question}")
            print(f"  decision   {answer.decision}  p={answer.p:.2f}  "
                  f"tier={answer.tier}  {answer.total_ms:.0f} ms")
            for stage, ms in answer.timings.items():
                print(f"    {stage:<10} {ms:6.1f} ms")
            if answer.hits:
                print(f"  hits       {[h.doc.id for h in answer.hits]}")
            if answer.problems:
                print(f"  problems   {answer.problems}")

        print("\nhealth:")
        health = app.health()
        for role, info in health["workers"].items():
            worker = info["workers"][0]
            print(f"  {role:<20} pid {worker['pid']}  boot {worker['boot_ms']:.0f} ms  "
                  f"calibrated={worker['calibrated']}")
        print(f"  gate calibrated: {health['gate']['calibrated']} "
              f"(heuristic until you fit it on labelled data)")


if __name__ == "__main__":
    asyncio.run(main())
