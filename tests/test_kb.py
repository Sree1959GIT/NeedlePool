from datetime import datetime

import pytest

from needlepool.contracts import MailQuery, NoteWrite
from needlepool.kb.base import Document, plan_matches_hit
from needlepool.kb.index import HybridIndex
from needlepool.kb.obsidian import ObsidianVault
from needlepool.kb.pst import clean_body


@pytest.fixture
def index(tmp_path):
    idx = HybridIndex(tmp_path / "kb.sqlite3")
    idx.upsert([
        Document(id="m1", source="mail", title="Chennai lease draft",
                 body="Attaching the revised lease for the Chennai office.",
                 sender="Ramesh", folder="legal",
                 sent_at=datetime(2026, 3, 12, 9, 30), has_attachment=True),
        Document(id="m2", source="mail", title="Re: Chennai lease draft",
                 body="Noted, I will review by Friday.", sender="Asha",
                 folder="legal", sent_at=datetime(2026, 3, 14, 11, 0)),
        Document(id="m3", source="mail", title="Invoice 4471",
                 body="Invoice from Acme Corp for 120000 INR due 2026-04-01.",
                 sender="accounts@acme.example", folder="finance",
                 sent_at=datetime(2026, 6, 1, 8, 0), has_attachment=True),
    ])
    yield idx
    idx.close()


def test_search_finds_by_terms(index):
    hits = index.search(terms="Chennai lease", top_k=5)
    assert {h.doc.id for h in hits} >= {"m1", "m2"}


def test_filters_apply(index):
    assert [h.doc.id for h in index.search(terms="lease", sender="Ramesh")] == ["m1"]
    assert [h.doc.id for h in index.search(terms="lease", folder="finance")] == []
    ids = {h.doc.id for h in index.search(terms="invoice lease", has_attachment=True)}
    assert ids == {"m1", "m3"}


def test_date_range_filters(index):
    hits = index.search(terms="lease", after="2026-03-13", before="2026-03-31")
    assert [h.doc.id for h in hits] == ["m2"]


def test_apostrophes_do_not_break_fts(index):
    """User text is not a query language. An unescaped quote used to raise."""
    assert index.search(terms="Ramesh's lease -- \"draft\" OR (x", top_k=3) is not None


def test_senders_roster_backs_the_grounding_check(index):
    assert "ramesh" in index.senders()


def test_plan_agreement_detects_a_contradicting_top_hit(index):
    hits = index.search(terms="lease", top_k=3)
    good = MailQuery(terms="lease", sender="Ramesh")
    bad = MailQuery(terms="lease", sender="Nobody")
    assert plan_matches_hit(good, [h for h in hits if h.doc.id == "m1"][0])
    assert not plan_matches_hit(bad, hits[0])


def test_incremental_ledger(index):
    assert not index.seen("mail", "entry-1", "v1")
    index.mark_seen("mail", "entry-1", "v1")
    assert index.seen("mail", "entry-1", "v1")
    assert not index.seen("mail", "entry-1", "v2")


def test_clean_body_strips_quoted_history():
    raw = ("Yes, that works for me.\n\n"
           "On Tue, 3 Mar 2026, Ramesh wrote:\n"
           "> Can we meet on Thursday?\n> Regards\n")
    cleaned = clean_body(raw)
    assert cleaned == "Yes, that works for me."


def test_clean_body_strips_html():
    assert "Hello" in clean_body("<p>Hello <b>there</b></p>")
    assert "<p>" not in clean_body("<p>Hello</p>")


# --------------------------------------------------------------- obsidian


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "Vault"
    (root / "Projects").mkdir(parents=True)
    (root / "Projects" / "Chennai Lease.md").write_text(
        "---\ntitle: Chennai Lease\ntags: [legal, property]\n---\n"
        "# Chennai Lease\n\n## Status\nAwaiting signature from [[Ramesh]].\n\n"
        "## Terms\nThree year term, #renewal in 2029.\n", encoding="utf-8")
    (root / "Ramesh.md").write_text("# Ramesh\nLandlord contact.\n", encoding="utf-8")
    return ObsidianVault(root)


def test_reads_frontmatter_tags_and_links(vault):
    note = next(n for n in vault.notes() if n.title == "Chennai Lease")
    assert "legal" in note.tags and "renewal" in note.tags
    assert "Ramesh" in note.links


def test_chunks_on_headings(vault):
    doc = next(d for d in vault.documents() if d.title == "Chennai Lease")
    headings = {c.heading for c in vault.chunks_for(doc)}
    assert {"Status", "Terms"} <= headings


def test_wikilink_resolution_is_a_lookup_not_a_guess(vault):
    assert vault.resolve_link("Ramesh").name == "Ramesh.md"
    assert vault.resolve_link("Nonexistent Note") is None


def test_backlinks(vault):
    assert any("Chennai Lease" in b for b in vault.backlinks("Ramesh"))


def test_write_creates_a_note(vault):
    result = vault.write(NoteWrite(title="Meeting notes", body="Discussed renewal.",
                                   folder="Projects", tags=["legal"]))
    assert result["created"]
    path = vault.root / "Projects" / "Meeting notes.md"
    assert "Discussed renewal." in path.read_text(encoding="utf-8")


def test_write_never_silently_overwrites(vault):
    action = NoteWrite(title="Dup", body="first")
    vault.write(action)
    vault.write(NoteWrite(title="Dup", body="second"))
    assert (vault.root / "Dup.md").exists()
    assert (vault.root / "Dup (2).md").exists()
    assert "first" in (vault.root / "Dup.md").read_text(encoding="utf-8")


def test_idempotency_key_prevents_a_replay(vault):
    action = NoteWrite(title="Once", body="only once")
    first = vault.write(action, idempotency_key="abc123")
    second = vault.write(action, idempotency_key="abc123")
    assert first.get("created")
    assert second.get("deduped")
    assert not (vault.root / "Once (2).md").exists()


def test_append_mode(vault):
    vault.write(NoteWrite(title="Log", body="one"))
    vault.write(NoteWrite(title="Log", body="two", mode="append"))
    text = (vault.root / "Log.md").read_text(encoding="utf-8")
    assert "one" in text and "two" in text


def test_refuses_to_escape_the_vault(vault):
    with pytest.raises(ValueError, match="outside the vault"):
        vault.write(NoteWrite(title="evil", body="x", folder="../../etc"))


def test_sync_is_incremental(vault, index):
    first = vault.sync_into(index)
    assert first["added"] == 2
    second = vault.sync_into(index)
    assert second["skipped"] == 2 and second["added"] == 0
