"""Obsidian vault as a first-class, evolving knowledge base.

Reading: markdown files with YAML frontmatter, chunked on headings so a chunk
is a section rather than an arbitrary window -- which matters because Needle
extracts from one chunk at a time inside a 180-token budget.

Writing: `NoteWrite` is an *action*, so it goes through the driver with an
idempotency key. Two rules keep it safe:
  * new notes never silently overwrite an existing file (a suffix is added),
  * appends are atomic, so a barge-in mid-write cannot truncate a note.

Wikilink resolution is a lookup against the vault's own filenames. It is not a
model's job, and doing it in Python removes a whole class of hallucination.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator

from ..budget import Budget
from .base import Chunk, Document, stable_id

_FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:[#|][^\]]*)?\]\]")
_TAG = re.compile(r"(?:^|\s)#([a-zA-Z0-9][\w/-]*)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@dataclass
class VaultNote:
    path: Path
    title: str
    body: str
    frontmatter: dict
    tags: list[str]
    links: list[str]
    mtime: float

    def to_document(self, vault_root: Path) -> Document:
        rel = str(self.path.relative_to(vault_root)).replace(os.sep, "/")
        return Document(
            id=stable_id("vault", rel),
            source="vault",
            title=self.title,
            body=self.body,
            folder=str(Path(rel).parent).replace(".", "") or "",
            path=rel,
            sent_at=datetime.fromtimestamp(self.mtime),
            tags=self.tags,
            links=self.links,
            meta={"frontmatter": self.frontmatter},
        )


class ObsidianVault:
    """Read, chunk, watch and write an Obsidian vault."""

    name = "obsidian"

    def __init__(self, root: str | Path, *, daily_folder: str = "Daily",
                 budget: Budget | None = None, exclude: Iterable[str] = (".obsidian", ".trash")):
        self.root = Path(root).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"vault not found: {self.root}")
        self.daily_folder = daily_folder
        self.budget = budget or Budget()
        self.exclude = tuple(exclude)

    # ------------------------------------------------------------- reading

    def notes(self) -> Iterator[VaultNote]:
        for path in self.root.rglob("*.md"):
            rel = path.relative_to(self.root)
            if any(part in self.exclude for part in rel.parts):
                continue
            note = self.read(path)
            if note is not None:
                yield note

    def read(self, path: str | Path) -> VaultNote | None:
        path = Path(path)
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        frontmatter, body = _split_frontmatter(raw)
        title = str(frontmatter.get("title") or path.stem)
        tags = sorted(set(_TAG.findall(body)) | set(_as_list(frontmatter.get("tags"))))
        links = sorted({m.strip() for m in _WIKILINK.findall(body)})
        return VaultNote(path, title, body, frontmatter, tags, links, path.stat().st_mtime)

    def documents(self) -> Iterator[Document]:
        for note in self.notes():
            yield note.to_document(self.root)

    def chunks_for(self, doc: Document) -> list[Chunk]:
        """Chunk on headings, then on the token budget inside each section."""
        out: list[Chunk] = []
        ordinal = 0
        for heading, section in _sections(doc.body):
            for piece in self.budget.chunk(section):
                out.append(Chunk.make(doc.id, ordinal, piece, heading))
                ordinal += 1
        if not out and doc.body.strip():
            for piece in self.budget.chunk(doc.body):
                out.append(Chunk.make(doc.id, ordinal, piece, doc.title))
                ordinal += 1
        return out

    def resolve_link(self, name: str) -> Path | None:
        """[[Some Note]] -> a real path, or None. Deterministic; no model."""
        target = name.strip().lower()
        for path in self.root.rglob("*.md"):
            if path.stem.lower() == target:
                return path
        for path in self.root.rglob("*.md"):
            if target in path.stem.lower():
                return path
        return None

    def backlinks(self, note_title: str) -> list[str]:
        needle = note_title.strip().lower()
        found = []
        for note in self.notes():
            if any(link.strip().lower() == needle for link in note.links):
                found.append(str(note.path.relative_to(self.root)))
        return sorted(found)

    # ------------------------------------------------------------- writing

    def write(self, action, *, idempotency_key: str | None = None) -> dict:
        """Execute a `contracts.NoteWrite`. Returns a digest-sized result."""
        mode = getattr(action, "mode", "create")
        title = getattr(action, "title")
        body = getattr(action, "body")
        tags = list(getattr(action, "tags", None) or [])
        links = list(getattr(action, "links", None) or [])

        if mode == "daily":
            path = self.root / self.daily_folder / f"{date.today().isoformat()}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            return self._append(path, self._render_block(body, tags, links), created_ok=True)

        folder = getattr(action, "folder", None) or ""
        directory = (self.root / folder).resolve()
        if not str(directory).startswith(str(self.root)):
            raise ValueError("refusing to write outside the vault")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{_safe_filename(title)}.md"

        if mode == "append":
            if not path.exists():
                mode = "create"
            else:
                return self._append(path, self._render_block(body, tags, links))

        if path.exists():
            if idempotency_key and _has_key(path, idempotency_key):
                return {"ok": True, "path": str(path.relative_to(self.root)), "deduped": True}
            path = _unique(path)
        text = _render_note(title, body, tags, links, idempotency_key)
        _atomic_write(path, text)
        return {"ok": True, "path": str(path.relative_to(self.root)), "created": True}

    def _append(self, path: Path, block: str, created_ok: bool = False) -> dict:
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        if not existing and created_ok:
            existing = f"# {path.stem}\n"
        _atomic_write(path, existing.rstrip("\n") + "\n\n" + block.strip() + "\n")
        return {"ok": True, "path": str(path.relative_to(self.root)), "appended": True}

    @staticmethod
    def _render_block(body: str, tags: list[str], links: list[str]) -> str:
        parts = [f"- {datetime.now().strftime('%H:%M')} {body.strip()}"]
        if links:
            parts.append("  " + " ".join(f"[[{link}]]" for link in links))
        if tags:
            parts.append("  " + " ".join(f"#{t}" for t in tags))
        return "\n".join(parts)

    # ------------------------------------------------------------- watching

    def watch(self, on_change: Callable[[Path], None]):
        """Start a watchdog observer. Returns it; caller stops it.

        Falls back to a no-op with a clear error if watchdog is absent, so the
        app runs without the optional dependency.
        """
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "vault watching needs watchdog: pip install 'needlepool[obsidian]'") from exc

        vault = self

        class Handler(FileSystemEventHandler):
            def on_any_event(self, event):
                if event.is_directory:
                    return
                path = Path(event.src_path)
                if path.suffix.lower() != ".md":
                    return
                if any(part in vault.exclude for part in path.parts):
                    return
                on_change(path)

        observer = Observer()
        observer.schedule(Handler(), str(self.root), recursive=True)
        observer.start()
        return observer

    def sync_into(self, index, *, full: bool = False) -> dict:
        """Incremental sync into a HybridIndex, using mtime as the change key."""
        added = updated = skipped = 0
        for note in self.notes():
            rel = str(note.path.relative_to(self.root))
            key = f"{note.mtime:.0f}"
            if not full and index.seen("vault", rel, key):
                skipped += 1
                continue
            doc = note.to_document(self.root)
            existed = index.get(doc.id) is not None
            index.upsert([doc], chunks_for=self.chunks_for)
            index.mark_seen("vault", rel, key)
            updated += int(existed)
            added += int(not existed)
        return {"added": added, "updated": updated, "skipped": skipped}


# --------------------------------------------------------------------------


def _split_frontmatter(raw: str) -> tuple[dict, str]:
    match = _FRONTMATTER.match(raw)
    if not match:
        return {}, raw
    body = raw[match.end():]
    data: dict = {}
    for line in match.group(1).splitlines():
        if ":" not in line or line.strip().startswith("#"):
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            data[key.strip()] = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
        else:
            data[key.strip()] = value.strip("'\"")
    return data, body


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _sections(body: str) -> list[tuple[str, str]]:
    marks = list(_HEADING.finditer(body))
    if not marks:
        return [("", body)]
    out: list[tuple[str, str]] = []
    if marks[0].start() > 0:
        preamble = body[: marks[0].start()].strip()
        if preamble:
            out.append(("", preamble))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        text = body[m.end():end].strip()
        if text:
            out.append((m.group(2).strip(), text))
    return out


def _render_note(title: str, body: str, tags: list[str], links: list[str],
                 key: str | None) -> str:
    lines = ["---", f"title: {title}"]
    if tags:
        lines.append("tags: [" + ", ".join(tags) + "]")
    lines.append(f"created: {datetime.now().isoformat(timespec='seconds')}")
    if key:
        lines.append(f"needlepool_key: {key}")
    lines += ["---", "", f"# {title}", "", body.strip(), ""]
    if links:
        lines += ["", "## Links", ""] + [f"- [[{link}]]" for link in links]
    return "\n".join(lines) + "\n"


def _safe_filename(title: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", title).strip(" .")
    return (cleaned or "untitled")[:120]


def _unique(path: Path) -> Path:
    stem, suffix, parent = path.stem, path.suffix, path.parent
    for i in range(2, 500):
        candidate = parent / f"{stem} ({i}){suffix}"
        if not candidate.exists():
            return candidate
    return parent / f"{stem} ({datetime.now():%Y%m%d%H%M%S}){suffix}"


def _has_key(path: Path, key: str) -> bool:
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:600]
    except OSError:
        return False
    return f"needlepool_key: {key}" in head


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temp file in the same directory, then replace. A barge-in
    or a crash mid-write leaves the old note intact rather than a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
