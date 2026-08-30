import json

from needlepool.contracts import (MailQuery, NoteWrite, finetune_example, parse_call,
                                  registry, to_needle_schema)


def test_every_contract_produces_a_needle_schema():
    for name, cls in registry.items():
        schema = to_needle_schema(cls)
        assert schema["name"] == name
        assert schema["parameters"]["type"] == "object"


def test_constraints_reach_the_schema_so_the_grammar_can_enforce_them():
    props = to_needle_schema(MailQuery)["parameters"]["properties"]
    assert props["after"]["pattern"] == r"^\d{4}-\d{2}-\d{2}$"
    assert props["terms"]["maxLength"] == 120
    assert set(props["folder"]["enum"]) >= {"inbox", "sent", "legal"}
    assert "anyOf" not in props["after"], "Optional[] must be flattened for the grammar"
    assert "title" not in props["after"], "title/default are pure window overhead"


def test_hidden_fields_never_reach_the_model():
    """top_k is a retrieval knob the app sets. Declaring it costs ~20 tokens of
    a 150-token pinned budget and invites the model to invent a value."""
    props = to_needle_schema(MailQuery)["parameters"]["properties"]
    assert "top_k" not in props
    assert MailQuery(terms="lease").top_k == 10


def test_grammar_valid_but_impossible_date_is_caught_by_check():
    """2026-02-31 matches the pattern perfectly. Validation is what catches it."""
    obj, problems = parse_call(MailQuery, {"terms": "lease", "after": "2026-02-31"})
    assert problems and "not a real date" in problems[0]


def test_empty_date_range_is_caught():
    obj, problems = parse_call(
        MailQuery, {"terms": "lease", "after": "2026-05-01", "before": "2026-04-01"})
    assert any("empty" in p for p in problems)


def test_unknown_sender_is_flagged_when_context_supplies_the_roster():
    _, problems = parse_call(MailQuery, {"terms": "lease", "sender": "nobody"},
                             {"known_senders": {"ramesh", "asha"}})
    assert any("does not resolve" in p for p in problems)
    _, ok = parse_call(MailQuery, {"terms": "lease", "sender": "Ramesh"},
                       {"known_senders": {"ramesh"}})
    assert ok == []


def test_daily_note_refuses_an_explicit_folder():
    _, problems = parse_call(NoteWrite, {"title": "t", "body": "b", "mode": "daily",
                                         "folder": "Projects"})
    assert problems


def test_finetune_line_is_valid_jsonl():
    line = finetune_example(
        "anything from Ramesh in March about the lease",
        MailQuery,
        {"terms": "lease", "sender": "Ramesh", "after": "2026-03-01",
         "before": "2026-03-31"},
        reasoning="'Ramesh' -> sender; 'March' -> after/before",
    )
    row = json.loads(line)
    assert row["tools"][0]["name"] == "mail_query"
    assert row["answers"][0]["arguments"]["sender"] == "Ramesh"
    assert row["reasoning"]


def test_off_topic_example_has_an_empty_answer_list():
    """The docs are blunt about this: without ~1-in-8 off-topic examples the
    tuned model calls a tool on everything."""
    row = json.loads(finetune_example("sing me a song", MailQuery, {}))
    assert row["answers"] == []
