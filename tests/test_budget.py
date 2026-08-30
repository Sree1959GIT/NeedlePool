import pytest

from needlepool.budget import Budget, BudgetError, count_tokens


def test_counts_non_english_as_more_expensive():
    """Needle's tokenizer fragments non-English into ~1.7x more tokens; the
    fallback heuristic must not pretend otherwise."""
    english = "the quarterly lease payment is due on the first"
    other = "త్రైమాసిక లీజు చెల్లింపు మొదటి తేదీన చెల్లించాలి"
    assert count_tokens(other) > count_tokens(english)


def test_role_over_five_tools_is_refused():
    budget = Budget()
    tools = [{"name": f"t{i}", "parameters": {"type": "object", "properties": {}}}
             for i in range(6)]
    with pytest.raises(BudgetError, match="unreachable"):
        budget.check_role(role="wide", system="", tools=tools)


def test_role_that_pins_too_much_is_refused():
    """Tools are KV sinks: they hold their share of the 256 tokens for the whole
    session, so an oversized schema is a build error, not a runtime surprise."""
    budget = Budget()
    fat = {"name": "fat", "description": "x " * 400,
           "parameters": {"type": "object", "properties": {}}}
    with pytest.raises(BudgetError, match="pins"):
        budget.check_role(role="fat", system="", tools=[fat])


def test_window_split_adds_up():
    b = Budget()
    assert b.tools_max + b.query_max + b.output_reserve == b.window


def test_digest_bounds_a_huge_result():
    """The whole point: one email body must never go back into a 256-token
    window as-is."""
    budget = Budget()
    result = [{"id": f"m{i}", "sender": "ramesh@example.com",
               "body": "lorem ipsum " * 400} for i in range(50)]
    digest = budget.digest(result, keep=("id", "sender"))
    assert count_tokens(digest) <= budget.max_digest


def test_digest_keeps_the_useful_keys():
    budget = Budget()
    digest = budget.digest({"message_id": "abc123", "count": 12, "body": "x" * 5000},
                           keep=("message_id", "count"))
    assert "abc123" in digest and "12" in digest
    assert "xxxx" not in digest


def test_chunks_respect_the_cap():
    budget = Budget(max_chunk=60)
    text = ("This is a sentence about the lease. " * 40)
    chunks = budget.chunk(text)
    assert chunks
    assert all(count_tokens(c) <= budget.max_chunk for c in chunks)


def test_chunk_splits_a_single_monster_sentence():
    budget = Budget(max_chunk=40)
    text = "word " * 300
    assert all(count_tokens(c) <= budget.max_chunk for c in budget.chunk(text))
