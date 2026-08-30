"""Outlook .pst ingestion, with the three-way fallback the plan calls for.

  1. `pypff` (libpff) -- reads the .pst directly, no Outlook needed, fast.
     Windows wheels are the risk; validate this on the target machine first.
  2. Outlook COM (`win32com`) -- needed for OST and encrypted stores; requires
     Outlook installed and running; roughly 50-200 messages/second.
  3. `readpst` (libpst) -- exports to .eml and we parse those. Slow, but it
     works everywhere.

The reader is chosen at runtime and reported, so an install-time doctor check
can tell the user exactly which path their machine will take.

Incremental sync uses (entry_id, change_key) against the index ledger, so a
nightly run parses only what moved.
"""

from __future__ import annotations

import email
import email.policy
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from ..budget import Budget
from .base import Chunk, Document, stable_id

_HTML_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t\xa0]+")


def available_readers() -> dict[str, bool]:
    """What this machine can actually do -- surfaced by `needlepool doctor`."""
    out = {"pypff": False, "outlook_com": False, "readpst": False}
    try:
        import pypff  # type: ignore  # noqa: F401

        out["pypff"] = True
    except ImportError:
        pass
    try:
        import win32com.client  # type: ignore  # noqa: F401

        out["outlook_com"] = True
    except ImportError:
        pass
    import shutil

    out["readpst"] = shutil.which("readpst") is not None
    return out


def choose_reader(preferred: str | None = None) -> str:
    have = available_readers()
    if preferred and have.get(preferred):
        return preferred
    for name in ("pypff", "outlook_com", "readpst"):
        if have[name]:
            return name
    raise RuntimeError(
        "no PST reader available. Install one of:\n"
        "  pip install 'needlepool[pst]'         (libpff -- preferred)\n"
        "  pip install pywin32                   (Outlook COM -- needs Outlook)\n"
        "  apt install pst-utils / brew install libpst   (readpst)")


@dataclass
class MailItem:
    entry_id: str
    change_key: str
    subject: str
    sender: str
    recipients: list[str]
    body: str
    folder: str
    sent_at: datetime | None
    has_attachment: bool

    def to_document(self, store: str) -> Document:
        return Document(
            id=stable_id("mail", store, self.entry_id),
            source="mail",
            title=self.subject,
            body=self.body,
            sender=self.sender,
            recipients=self.recipients,
            folder=self.folder,
            sent_at=self.sent_at,
            has_attachment=self.has_attachment,
            path=f"{store}:{self.folder}",
            meta={"entry_id": self.entry_id, "store": store},
        )


class PstSource:
    """Iterates messages out of one .pst file."""

    name = "pst"

    def __init__(self, path: str | Path, reader: str | None = None,
                 budget: Budget | None = None):
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"PST not found: {self.path}")
        self.reader = choose_reader(reader)
        self.budget = budget or Budget()

    @property
    def store(self) -> str:
        return self.path.name

    def messages(self) -> Iterator[MailItem]:
        if self.reader == "pypff":
            yield from self._via_pypff()
        elif self.reader == "outlook_com":
            yield from self._via_com()
        else:
            yield from self._via_readpst()

    def chunks_for(self, doc: Document) -> list[Chunk]:
        pieces = self.budget.chunk(doc.body)
        return [Chunk.make(doc.id, i, text, doc.title) for i, text in enumerate(pieces)]

    def sync_into(self, index, *, full: bool = False,
                  progress: Callable[[int], None] | None = None) -> dict:
        added = updated = skipped = 0
        for i, item in enumerate(self.messages(), 1):
            if not full and index.seen("mail", item.entry_id, item.change_key):
                skipped += 1
            else:
                doc = item.to_document(self.store)
                existed = index.get(doc.id) is not None
                index.upsert([doc], chunks_for=self.chunks_for)
                index.mark_seen("mail", item.entry_id, item.change_key)
                added += int(not existed)
                updated += int(existed)
            if progress and i % 250 == 0:
                progress(i)
        return {"added": added, "updated": updated, "skipped": skipped,
                "reader": self.reader, "store": self.store}

    # ------------------------------------------------------------- readers

    def _via_pypff(self) -> Iterator[MailItem]:
        import pypff  # type: ignore

        pst = pypff.file()
        pst.open(str(self.path))
        try:
            root = pst.get_root_folder()
            yield from self._walk_pypff(root, "")
        finally:
            pst.close()

    def _walk_pypff(self, folder, prefix: str) -> Iterator[MailItem]:
        name = getattr(folder, "name", None) or ""
        path = f"{prefix}/{name}".strip("/") if name else prefix
        for i in range(folder.get_number_of_sub_messages()):
            message = folder.get_sub_message(i)
            try:
                yield self._pypff_item(message, path)
            except Exception:
                continue
        for i in range(folder.get_number_of_sub_folders()):
            yield from self._walk_pypff(folder.get_sub_folder(i), path)

    def _pypff_item(self, message, folder: str) -> MailItem:
        def attr(name, default=""):
            try:
                value = getattr(message, name)
                return value() if callable(value) else value
            except Exception:
                return default

        body = attr("plain_text_body") or attr("html_body") or attr("rtf_body") or ""
        if isinstance(body, bytes):
            body = body.decode("utf-8", errors="replace")
        body = clean_body(body)
        sent = attr("delivery_time", None) or attr("client_submit_time", None)
        identifier = str(attr("identifier", "")) or stable_id(folder, attr("subject"), str(sent))
        return MailItem(
            entry_id=identifier,
            change_key=str(attr("message_size", "")) + "/" + str(sent),
            subject=str(attr("subject") or "(no subject)"),
            sender=str(attr("sender_name") or attr("sender_email_address") or ""),
            recipients=[],
            body=body,
            folder=folder or "inbox",
            sent_at=_as_datetime(sent),
            has_attachment=bool(attr("number_of_attachments", 0)),
        )

    def _via_com(self) -> Iterator[MailItem]:  # pragma: no cover - Windows only
        import win32com.client  # type: ignore

        outlook = win32com.client.Dispatch("Outlook.Application").GetNamespace("MAPI")
        outlook.AddStore(str(self.path))
        store = outlook.Stores.Item(outlook.Stores.Count)
        yield from self._walk_com(store.GetRootFolder(), "")

    def _walk_com(self, folder, prefix: str) -> Iterator[MailItem]:  # pragma: no cover
        path = f"{prefix}/{folder.Name}".strip("/")
        items = folder.Items
        for i in range(1, items.Count + 1):
            try:
                item = items.Item(i)
                if getattr(item, "Class", 0) != 43:      # olMail
                    continue
                yield MailItem(
                    entry_id=item.EntryID,
                    change_key=str(getattr(item, "LastModificationTime", "")),
                    subject=item.Subject or "(no subject)",
                    sender=item.SenderName or "",
                    recipients=[r.Name for r in item.Recipients],
                    body=clean_body(item.Body or ""),
                    folder=path,
                    sent_at=_as_datetime(getattr(item, "SentOn", None)),
                    has_attachment=item.Attachments.Count > 0,
                )
            except Exception:
                continue
        for sub in folder.Folders:
            yield from self._walk_com(sub, path)

    def _via_readpst(self) -> Iterator[MailItem]:
        import shutil
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["readpst", "-e", "-o", tmp, str(self.path)],
                           check=True, capture_output=True, timeout=3600)
            for eml in sorted(Path(tmp).rglob("*.eml")):
                try:
                    yield self._eml_item(eml, Path(tmp))
                except Exception:
                    continue
            shutil.rmtree(tmp, ignore_errors=True)

    def _eml_item(self, path: Path, root: Path) -> MailItem:
        msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
        body = ""
        if msg.is_multipart():
            part = msg.get_body(preferencelist=("plain", "html"))
            if part is not None:
                body = part.get_content()
        else:
            body = msg.get_content()
        folder = str(path.parent.relative_to(root)).replace("\\", "/")
        sent = msg.get("Date")
        return MailItem(
            entry_id=msg.get("Message-ID") or stable_id(str(path)),
            change_key=str(path.stat().st_mtime_ns),
            subject=str(msg.get("Subject") or "(no subject)"),
            sender=str(msg.get("From") or ""),
            recipients=[a.strip() for a in str(msg.get("To") or "").split(",") if a.strip()],
            body=clean_body(body or ""),
            folder=folder or "inbox",
            sent_at=_parse_rfc2822(sent),
            has_attachment=any(p.get_filename() for p in msg.walk()),
        )


def ingest_pst(paths: list[str | Path], index, *, reader: str | None = None,
               full: bool = False, progress: Callable[[str, int], None] | None = None) -> list[dict]:
    """Bulk or incremental ingest of one or more .pst files into an index."""
    reports = []
    for p in paths:
        source = PstSource(p, reader=reader)
        cb = (lambda n, name=source.store: progress(name, n)) if progress else None
        reports.append(source.sync_into(index, full=full, progress=cb))
    return reports


# --------------------------------------------------------------------------


def clean_body(text: str) -> str:
    """Strip HTML, quoted replies and signature blocks.

    Quoted history is the single biggest source of retrieval noise in a mail
    corpus: without this, every thread matches every query in that thread.
    """
    if "<" in text and ">" in text:
        text = _HTML_TAG.sub(" ", text)
    lines = text.replace("\r\n", "\n").split("\n")
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(">"):
            continue
        if re.match(r"^-{2,}\s*Original Message\s*-{2,}$", stripped, re.I):
            break
        if re.match(r"^(On .{5,80} wrote:|From:\s.+|Sent from my \w+)$", stripped, re.I):
            break
        if stripped in ("--", "-- "):
            break
        kept.append(_WS.sub(" ", line).rstrip())
    out: list[str] = []
    blanks = 0
    for line in kept:
        if not line.strip():
            blanks += 1
            if blanks > 1:
                continue
        else:
            blanks = 0
        out.append(line)
    return "\n".join(out).strip()


def _as_datetime(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).replace(tzinfo=None)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _parse_rfc2822(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        from email.utils import parsedate_to_datetime

        parsed = parsedate_to_datetime(value)
        return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed
    except Exception:
        return None
