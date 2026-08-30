"""Append-only decision log.

Anything that touches a business process has to be able to answer "why did it
do that". Every step records what was asked, what tools were rendered, what
the model emitted, what the gate decided and which tier answered.

Two deliberate choices: message *content* is hashed, never stored, so the log
can be shared with an auditor without shipping the user's mail; and writes are
line-buffered JSONL so a crash loses at most the current line.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


def content_hash(text: str) -> str:
    return "sha1:" + hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:16]


@dataclass
class Step:
    job_id: str
    role: str
    action: str                          # complete | tool | retrieve | gate | escalate
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="milliseconds"))
    latency_ms: float = 0.0
    input_hash: str = ""
    input_tokens: int = 0
    tools_rendered: list[str] = field(default_factory=list)
    call: dict | None = None
    confidence: float | None = None
    gate_p: float | None = None
    decision: str = ""                   # act | act_flagged | escalate | refuse
    signals: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    tier: str = "needle"
    error: str | None = None
    decode_tps: float | None = None


class AuditLog:
    def __init__(self, directory: str | Path, *, rotate_mb: float = 32.0):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rotate_bytes = int(rotate_mb * 1024 * 1024)
        self._lock = threading.Lock()
        self._handle = None
        self._open()

    def _path(self) -> Path:
        return self.dir / f"decisions-{datetime.now():%Y%m%d}.jsonl"

    def _open(self) -> None:
        path = self._path()
        if self._handle is not None:
            self._handle.close()
        self._handle = open(path, "a", encoding="utf-8", buffering=1)
        self._current = path

    def write(self, step: Step) -> None:
        row = asdict(step)
        with self._lock:
            if self._current != self._path():
                self._open()
            elif self._current.exists() and self._current.stat().st_size > self.rotate_bytes:
                rotated = self._current.with_suffix(f".{int(time.time())}.jsonl")
                self._handle.close()
                os.replace(self._current, rotated)
                self._open()
            self._handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None

    # -------------------------------------------------------------- reading

    def read(self, day: str | None = None) -> Iterator[Step]:
        pattern = f"decisions-{day}.jsonl" if day else "decisions-*.jsonl"
        for path in sorted(self.dir.glob(pattern)):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        yield Step(**json.loads(line))
                    except (ValueError, TypeError):
                        continue

    def summary(self, day: str | None = None) -> dict:
        """What an operator wants on a Monday: how often did it act on its own,
        how often did it escalate, and how fast was it."""
        counts: dict[str, int] = {}
        latencies: list[float] = []
        tiers: dict[str, int] = {}
        for step in self.read(day):
            if step.decision:
                counts[step.decision] = counts.get(step.decision, 0) + 1
            if step.latency_ms:
                latencies.append(step.latency_ms)
            tiers[step.tier] = tiers.get(step.tier, 0) + 1
        latencies.sort()
        total = sum(counts.values()) or 1
        return {
            "decisions": counts,
            "auto_act_rate": round(counts.get("act", 0) / total, 3),
            "escalation_rate": round(
                (counts.get("escalate", 0) + counts.get("act_flagged", 0)) / total, 3),
            "tiers": tiers,
            "p50_ms": round(latencies[len(latencies) // 2], 1) if latencies else None,
            "p95_ms": round(latencies[int(len(latencies) * 0.95)], 1) if latencies else None,
            "steps": sum(tiers.values()),
        }


class NullAudit:
    def write(self, step: Step) -> None:  # noqa: D102
        return None

    def close(self) -> None:
        return None
