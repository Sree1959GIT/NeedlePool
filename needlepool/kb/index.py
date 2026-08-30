"""Hybrid index: SQLite FTS5 for lexical search, optional HNSW for semantic.

FTS5 ships with CPython, needs no server, and answers in single-digit
milliseconds over a few hundred thousand messages. The vector half is optional
and degrades to lexical-only if `hnswlib` or an embedder is unavailable, so
the app installs and runs before the user has downloaded anything.

Everything here is deterministic and model-free. It is the tier the plan calls
"retrieval": no LLM, ~50-200 ms, and the part of the pipeline that actually
touches the user's mail.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .base import Chunk, Document, SearchHit

_SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT, body TEXT, sender TEXT, recipients TEXT,
    folder TEXT, sent_at TEXT, has_attachment INTEGER DEFAULT 0,
    path TEXT, tags TEXT, links TEXT, meta TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS docs_source ON docs(source);
CREATE INDEX IF NOT EXISTS docs_sender ON docs(sender);
CREATE INDEX IF NOT EXISTS docs_sent ON docs(sent_at);

-- Standalone, not external-content: a plain DELETE on an external-content
-- FTS5 table corrupts the index ("database disk image is malformed"), and the
-- special INSERT('delete', ...) form needs every original column value on
-- hand. The duplicated text costs disk, which is the cheap resource here.
CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
    doc_id UNINDEXED, title, body, sender, folder, tags,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ordinal INTEGER,
    heading TEXT, text TEXT,
    FOREIGN KEY(doc_id) REFERENCES docs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS sync_ledger (
    source TEXT NOT NULL, external_id TEXT NOT NULL,
    change_key TEXT, seen_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (source, external_id)
);
"""

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


class HybridIndex:
    name = "hybrid"

    def __init__(self, db_path: str | Path, embedder: Embedder | None = None,
                 vector_dim: int = 384):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._embedder = embedder
        self._dim = vector_dim
        self._vec = None
        self._vec_ids: list[str] = []
        with self._conn() as c:
            c.executescript(_SCHEMA)
        self._load_vectors()

    # ---------------------------------------------------------------- sqlite

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ---------------------------------------------------------------- writing

    def upsert(self, docs: Iterable[Document], chunks_for: Callable[[Document], list[Chunk]] | None = None) -> int:
        conn = self._conn()
        n = 0
        with conn:
            for doc in docs:
                conn.execute(
                    """INSERT INTO docs (id, source, title, body, sender, recipients, folder,
                                         sent_at, has_attachment, path, tags, links, meta)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET
                         title=excluded.title, body=excluded.body, sender=excluded.sender,
                         recipients=excluded.recipients, folder=excluded.folder,
                         sent_at=excluded.sent_at, has_attachment=excluded.has_attachment,
                         path=excluded.path, tags=excluded.tags, links=excluded.links,
                         meta=excluded.meta, updated_at=CURRENT_TIMESTAMP""",
                    (doc.id, doc.source, doc.title, doc.body, doc.sender,
                     json.dumps(doc.recipients), doc.folder,
                     doc.sent_at.isoformat() if doc.sent_at else None,
                     int(doc.has_attachment), doc.path,
                     json.dumps(doc.tags), json.dumps(doc.links), json.dumps(doc.meta)),
                )
                conn.execute("DELETE FROM docs_fts WHERE doc_id=?", (doc.id,))
                conn.execute(
                    "INSERT INTO docs_fts (doc_id, title, body, sender, folder, tags) "
                    "VALUES (?,?,?,?,?,?)",
                    (doc.id, doc.title, doc.body, doc.sender, doc.folder,
                     " ".join(doc.tags)),
                )
                if chunks_for is not None:
                    conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc.id,))
                    for ch in chunks_for(doc):
                        conn.execute(
                            "INSERT OR REPLACE INTO chunks (id, doc_id, ordinal, heading, text) "
                            "VALUES (?,?,?,?,?)",
                            (ch.id, ch.doc_id, ch.ordinal, ch.heading, ch.text))
                n += 1
        return n

    def delete(self, doc_ids: Iterable[str]) -> int:
        conn = self._conn()
        n = 0
        with conn:
            for did in doc_ids:
                conn.execute("DELETE FROM docs_fts WHERE doc_id=?", (did,))
                cur = conn.execute("DELETE FROM docs WHERE id=?", (did,))
                n += cur.rowcount or 0
        return n

    # ---------------------------------------------------- incremental sync

    def seen(self, source: str, external_id: str, change_key: str | None) -> bool:
        """True when this item is already indexed at this version.

        The nightly sync walks the PST or the vault and calls this per item;
        only misses are parsed and embedded.
        """
        row = self._conn().execute(
            "SELECT change_key FROM sync_ledger WHERE source=? AND external_id=?",
            (source, external_id)).fetchone()
        return bool(row) and row["change_key"] == change_key

    def mark_seen(self, source: str, external_id: str, change_key: str | None) -> None:
        conn = self._conn()
        with conn:
            conn.execute(
                "INSERT INTO sync_ledger (source, external_id, change_key) VALUES (?,?,?) "
                "ON CONFLICT(source, external_id) DO UPDATE SET "
                "change_key=excluded.change_key, seen_at=CURRENT_TIMESTAMP",
                (source, external_id, change_key))

    # ---------------------------------------------------------------- reading

    def get(self, doc_id: str) -> Document | None:
        row = self._conn().execute("SELECT * FROM docs WHERE id=?", (doc_id,)).fetchone()
        return _row_to_doc(row) if row else None

    def chunks(self, doc_id: str) -> list[Chunk]:
        rows = self._conn().execute(
            "SELECT * FROM chunks WHERE doc_id=? ORDER BY ordinal", (doc_id,)).fetchall()
        return [Chunk(r["id"], r["doc_id"], r["ordinal"], r["text"], r["heading"]) for r in rows]

    def count(self, source: str | None = None) -> int:
        if source:
            return self._conn().execute(
                "SELECT COUNT(*) n FROM docs WHERE source=?", (source,)).fetchone()["n"]
        return self._conn().execute("SELECT COUNT(*) n FROM docs").fetchone()["n"]

    def senders(self) -> set[str]:
        """Used by the gate: a plan naming a sender nobody has ever mailed is
        a grounding failure, not a retrieval miss."""
        rows = self._conn().execute(
            "SELECT DISTINCT sender FROM docs WHERE sender IS NOT NULL AND sender != ''").fetchall()
        return {r["sender"].lower() for r in rows}

    # ---------------------------------------------------------------- search

    def search(self, *, terms: str, sender: str | None = None, folder: str | None = None,
               after: str | None = None, before: str | None = None,
               has_attachment: bool | None = None, top_k: int = 10,
               source: str | None = None) -> list[SearchHit]:
        lexical = self._fts(terms, sender, folder, after, before, has_attachment, top_k * 3, source)
        if self._vec is None or not terms.strip():
            return lexical[:top_k]
        semantic = self._vector(terms, top_k * 3)
        return self._fuse(lexical, semantic, top_k,
                          keep=lambda h: self._passes(h.doc, sender, folder, after,
                                                      before, has_attachment, source))

    def _fts(self, terms: str, sender, folder, after, before, has_attachment,
             limit: int, source) -> list[SearchHit]:
        where: list[str] = []
        params: list[Any] = []
        match = _fts_query(terms)
        if match:
            sql = ("SELECT d.*, bm25(docs_fts) AS rank FROM docs_fts "
                   "JOIN docs d ON d.id = docs_fts.doc_id WHERE docs_fts MATCH ?")
            params.append(match)
        else:
            sql = "SELECT d.*, 0.0 AS rank FROM docs d WHERE 1=1"
        if sender:
            where.append("LOWER(d.sender) LIKE ?")
            params.append(f"%{sender.lower()}%")
        if folder and folder != "any":
            where.append("LOWER(d.folder)=?")
            params.append(folder.lower())
        if after:
            where.append("d.sent_at >= ?")
            params.append(after)
        if before:
            where.append("d.sent_at <= ?")
            params.append(before + "T23:59:59")
        if has_attachment is not None:
            where.append("d.has_attachment = ?")
            params.append(int(has_attachment))
        if source:
            where.append("d.source = ?")
            params.append(source)
        if where:
            sql += " AND " + " AND ".join(where)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        rows = self._conn().execute(sql, params).fetchall()
        out = []
        for r in rows:
            score = 1.0 / (1.0 + abs(r["rank"])) if r["rank"] else 0.5
            out.append(SearchHit(_row_to_doc(r), score, why="fts"))
        return out

    # ---------------------------------------------------------------- vectors

    def _load_vectors(self) -> None:
        if self._embedder is None:
            return
        try:
            import hnswlib  # type: ignore
        except ImportError:
            return
        idx_path = self.path.with_suffix(".hnsw")
        ids_path = self.path.with_suffix(".hnsw.ids")
        index = hnswlib.Index(space="cosine", dim=self._dim)
        if idx_path.exists() and ids_path.exists():
            index.load_index(str(idx_path))
            self._vec_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        else:
            index.init_index(max_elements=10000, ef_construction=200, M=16)
            self._vec_ids = []
        index.set_ef(64)
        self._vec = index

    def build_vectors(self, batch: int = 256) -> int:
        """(Re)embed every chunk. Run after a bulk ingest, off the hot path."""
        if self._embedder is None or self._vec is None:
            return 0
        rows = self._conn().execute("SELECT id, doc_id, text FROM chunks").fetchall()
        if not rows:
            return 0
        self._vec.resize_index(max(len(rows) + 1000, 10000))
        self._vec_ids = []
        for start in range(0, len(rows), batch):
            window = rows[start:start + batch]
            vectors = self._embedder([r["text"] for r in window])
            self._vec.add_items(vectors, list(range(start, start + len(window))))
            self._vec_ids.extend(r["doc_id"] for r in window)
        self._vec.save_index(str(self.path.with_suffix(".hnsw")))
        self.path.with_suffix(".hnsw.ids").write_text(json.dumps(self._vec_ids), encoding="utf-8")
        return len(rows)

    def _vector(self, query: str, limit: int) -> list[SearchHit]:
        if self._vec is None or not self._vec_ids:
            return []
        vec = self._embedder([query])[0]  # type: ignore[misc]
        labels, distances = self._vec.knn_query([vec], k=min(limit, len(self._vec_ids)))
        out: list[SearchHit] = []
        seen: set[str] = set()
        for label, dist in zip(labels[0], distances[0]):
            doc_id = self._vec_ids[int(label)]
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc = self.get(doc_id)
            if doc:
                out.append(SearchHit(doc, float(1.0 - dist), why="vector"))
        return out

    @staticmethod
    def _fuse(lexical: list[SearchHit], semantic: list[SearchHit], top_k: int,
              keep: Callable[[SearchHit], bool]) -> list[SearchHit]:
        """Reciprocal rank fusion -- robust and needs no score calibration."""
        scores: dict[str, float] = {}
        docs: dict[str, SearchHit] = {}
        for ranking in (lexical, semantic):
            for rank, hit in enumerate(ranking):
                if not keep(hit):
                    continue
                scores[hit.doc.id] = scores.get(hit.doc.id, 0.0) + 1.0 / (60 + rank)
                docs.setdefault(hit.doc.id, hit)
        ordered = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        out = []
        for doc_id, score in ordered:
            hit = docs[doc_id]
            out.append(SearchHit(hit.doc, score, hit.chunk, "hybrid"))
        return out

    @staticmethod
    def _passes(doc: Document, sender, folder, after, before, has_attachment, source) -> bool:
        if sender and sender.lower() not in (doc.sender or "").lower():
            return False
        if folder and folder != "any" and folder.lower() != (doc.folder or "").lower():
            return False
        if source and doc.source != source:
            return False
        if has_attachment is not None and bool(has_attachment) != bool(doc.has_attachment):
            return False
        if doc.sent_at:
            iso = doc.sent_at.isoformat()
            if after and iso < after:
                return False
            if before and iso > before + "T23:59:59":
                return False
        return True


# --------------------------------------------------------------------------


def _row_to_doc(row: sqlite3.Row) -> Document:
    return Document(
        id=row["id"], source=row["source"], title=row["title"] or "",
        body=row["body"] or "", sender=row["sender"] or "",
        recipients=json.loads(row["recipients"] or "[]"),
        folder=row["folder"] or "",
        sent_at=datetime.fromisoformat(row["sent_at"]) if row["sent_at"] else None,
        has_attachment=bool(row["has_attachment"]), path=row["path"] or "",
        tags=json.loads(row["tags"] or "[]"), links=json.loads(row["links"] or "[]"),
        meta=json.loads(row["meta"] or "{}"),
    )


_FTS_SAFE = re.compile(r"[A-Za-z0-9_]+")


def _fts_query(terms: str) -> str:
    """FTS5 MATCH is a query language, and user text is not. Tokenise, quote,
    and OR -- an unescaped apostrophe otherwise raises mid-query."""
    words = _FTS_SAFE.findall(terms or "")
    words = [w for w in words if len(w) > 1][:12]
    if not words:
        return ""
    return " OR ".join(f'"{w}"' for w in words)
