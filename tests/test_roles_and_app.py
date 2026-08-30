"""Build-time guarantees and one end-to-end pass on the stub engine."""

from datetime import datetime

import pytest

from needlepool.budget import Budget
from needlepool.config import Settings, enforce_offline, assert_offline
from needlepool.roles import default_roles, system_facts, verify_prompt


def test_no_role_pins_more_than_its_share():
    """This is the CI gate for R6. If a schema grows, this fails here rather
    than degrading quality silently in production."""
    budget = Budget()
    roles = default_roles(today="2026-08-30")
    for name, role in roles.items():
        pinned = budget.check_role(
            role=name, system=role.system, tools=role.schemas(),
            sample_query="anything from Ramesh about the lease",
            query_max=role.query_max)
        assert pinned <= budget.tools_max, name


def test_no_role_declares_more_than_five_tools():
    for name, role in default_roles(today="2026-08-30").items():
        assert len(role.contracts) <= 5, name


def test_gate_carrying_roles_are_never_tuned():
    """Fine-tuning removes the confidence head. The router and verifier are the
    gate, so they must stay on base weights."""
    roles = default_roles(today="2026-08-30", tuned=True, models_dir="/nonexistent")
    assert roles["route"].weights is None and roles["route"].calibrated
    assert roles["verify"].weights is None and roles["verify"].calibrated


def test_system_turn_carries_facts_not_instructions():
    facts = system_facts(today="2026-08-30", locale="en-IN")
    assert facts.startswith("date: 2026-08-30")
    for word in ("you should", "please", "must", "always"):
        assert word not in facts.lower()


def test_verify_prompt_stays_inside_the_window():
    prompt = verify_prompt(
        "what did Ramesh send about the Chennai lease renewal terms last March",
        {"name": "mail_query", "arguments": {"terms": "Chennai lease renewal",
                                             "sender": "Ramesh", "after": "2026-03-01",
                                             "before": "2026-03-31", "top_k": 10}},
        [{"from": "Ramesh", "date": "2026-03-12", "subject": "Chennai lease draft"}] * 5)

    from needlepool.roles import VERIFY, default_roles

    budget = Budget()
    role = default_roles(today="2026-08-30")[VERIFY]
    budget.check_role(role=VERIFY, system=role.system, tools=role.schemas(),
                      sample_query=prompt, query_max=role.query_max)


def test_offline_is_enforced():
    enforce_offline(strict=False)
    assert_offline()


@pytest.mark.asyncio
async def test_end_to_end_on_the_stub_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("NEEDLEPOOL_DATA", str(tmp_path))
    from needlepool.app import Assistant
    from needlepool.kb.base import Document

    settings = Settings()
    settings.engine_impl = "stub"
    settings.request_deadline_ms = 5000

    async with await Assistant.create(settings=settings) as app:
        app.index.upsert([
            Document(id="m1", source="mail", title="Chennai lease draft",
                     body="Attaching the revised lease for the Chennai office.",
                     sender="Ramesh", folder="legal",
                     sent_at=datetime(2026, 3, 12), has_attachment=True),
        ])
        answer = await app.ask("who sent the Chennai lease draft")
        assert answer.decision in ("act", "act_flagged", "escalate")
        assert answer.timings           # every stage is measured
        assert answer.job_id

        health = app.health()
        assert health["documents"] == 1
        assert set(health["workers"]) == {"route", "plan", "extract_commitment",
                                          "extract_invoice", "verify", "act"}
