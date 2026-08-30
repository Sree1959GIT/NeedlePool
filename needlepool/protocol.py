"""Wire format between the supervisor and a worker process.

Deliberately plain dicts over a duplex `multiprocessing.Connection`: pickling
dataclasses across a spawn boundary couples the two sides to import order, and
on Windows the spawn start method re-imports everything anyway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# --- commands (parent -> worker) -------------------------------------------

CMD_COMPLETE = "complete"
CMD_RESET = "reset"
CMD_PING = "ping"
CMD_STATS = "stats"
CMD_SHUTDOWN = "shutdown"

# --- replies (worker -> parent) --------------------------------------------

REP_OK = "ok"
REP_ERROR = "error"
REP_READY = "ready"


@dataclass
class WorkerSpec:
    """Everything a worker needs to construct its single Needle."""

    role: str
    tools: list[dict]
    system: str = ""
    weights: str | None = None            # path to a tuned .cact, or None for base
    tool_index_path: str | None = None
    engine_impl: str = "auto"
    max_new_tokens: int = 256
    buffer_size: int = 262144
    env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role, "tools": self.tools, "system": self.system,
            "weights": self.weights, "tool_index_path": self.tool_index_path,
            "engine_impl": self.engine_impl, "max_new_tokens": self.max_new_tokens,
            "buffer_size": self.buffer_size, "env": self.env,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WorkerSpec":
        return cls(**data)


def request(cmd: str, **payload: Any) -> dict:
    return {"cmd": cmd, **payload}


def ok(**payload: Any) -> dict:
    return {"rep": REP_OK, **payload}


def error(message: str, kind: str = "worker_error") -> dict:
    return {"rep": REP_ERROR, "kind": kind, "message": message}
