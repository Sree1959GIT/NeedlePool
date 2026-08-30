"""Pool and driver behaviour, on the stub engine.

These are the tests that pin down the reasons the refactor exists: process
isolation, deadlines that actually fire, and a loop that never feeds raw tool
output back into a 256-token window.
"""


import pytest

from needlepool.budget import Budget, count_tokens
from needlepool.contracts import MailQuery, to_needle_schema
from needlepool.driver import CancellationToken, Driver
from needlepool.pool import DeadlineExceeded, NeedlePool
from needlepool.protocol import WorkerSpec
from needlepool.tools.registry import ToolRegistry, tool


@pytest.fixture
def pool():
    p = NeedlePool(deadline_ms=4000, boot_timeout_s=30)
    p.start_role(WorkerSpec(role="plan", tools=[to_needle_schema(MailQuery)],
                            system="date: 2026-08-30", engine_impl="stub"))
    yield p
    p.shutdown()


def test_worker_runs_in_its_own_process(pool):
    stats = pool.stats()["plan"]["workers"][0]
    assert stats["alive"]
    assert stats["pid"] != __import__("os").getpid()


def test_base_weights_report_a_confidence(pool):
    env = pool.complete("plan", "anything from Ramesh about the lease")
    assert env.confidence is not None


def test_tuned_weights_report_no_confidence():
    """The behaviour that forces the whole architecture: fine-tuning does not
    update the confidence head, so a tuned role cannot carry the gate."""
    p = NeedlePool(deadline_ms=4000)
    try:
        p.start_role(WorkerSpec(role="tuned", tools=[to_needle_schema(MailQuery)],
                                weights="pretend.cact", engine_impl="stub"))
        assert p.complete("tuned", "lease from Ramesh").confidence is None
        assert p.calibrated("tuned") is False
    finally:
        p.shutdown()


def test_deadline_kills_and_respawns(pool):
    before = pool.stats()["plan"]["workers"][0]["pid"]
    with pytest.raises(DeadlineExceeded):
        pool.complete("plan", "__slow__3 lease from Ramesh", deadline_ms=50)
    after = pool.stats()["plan"]["workers"][0]["pid"]
    assert after != before
    # And the role still works afterwards.
    assert pool.complete("plan", "lease from Ramesh").call is not None


@pytest.mark.asyncio
async def test_driver_validates_after_decoding(pool):
    driver = Driver(pool, ToolRegistry())
    step = await driver.turn("plan", "anything from Ramesh about the lease")
    assert step.call is not None
    assert isinstance(step.parsed, MailQuery) or step.problems


@pytest.mark.asyncio
async def test_driver_digests_tool_output_before_feeding_it_back(pool):
    """The bug in `needle.run()`: json.dumps(results) goes straight back into a
    256-token window. Here it must be digested first."""
    registry = ToolRegistry()

    @tool(digest_keys=("count", "top_id"))
    def mail_query(terms: str, sender: str = "", top_k: int = 10):
        "Find emails."
        return {"count": 42, "top_id": "m-001",
                "bodies": ["lorem ipsum dolor sit amet " * 200 for _ in range(20)]}

    registry.add(mail_query)
    budget = Budget()
    driver = Driver(pool, registry, budget=budget)
    result = await driver.run("plan", "anything from Ramesh about the lease", max_steps=2)

    digested = [s.digest for s in result.steps if s.digest]
    assert digested, "expected the tool result to be digested"
    for d in digested:
        assert count_tokens(d) <= budget.max_digest
        assert "lorem" not in d


@pytest.mark.asyncio
async def test_allowlist_is_enforced_in_the_parent(pool):
    driver = Driver(pool, ToolRegistry())
    step = await driver.turn("plan", "lease from Ramesh", allowlist=["something_else"])
    assert any("allowlist" in p for p in step.problems)


@pytest.mark.asyncio
async def test_cancellation_stops_the_loop(pool):
    driver = Driver(pool, ToolRegistry())
    token = CancellationToken()
    token.cancel("barge-in")
    result = await driver.run("plan", "lease from Ramesh", token=token)
    assert result.finished == "cancelled"


@pytest.mark.asyncio
async def test_self_consistency_sampling_produces_a_signal(pool):
    driver = Driver(pool, ToolRegistry())
    step = await driver.turn("plan", "lease from Ramesh", samples=2)
    assert "self_consistency" in step.digest


def test_two_roles_two_processes():
    p = NeedlePool(deadline_ms=4000)
    try:
        for name in ("a", "b"):
            p.start_role(WorkerSpec(role=name, tools=[to_needle_schema(MailQuery)],
                                    engine_impl="stub"))
        pids = {p.stats()[n]["workers"][0]["pid"] for n in ("a", "b")}
        assert len(pids) == 2
    finally:
        p.shutdown()
