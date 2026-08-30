"""needlepool -- a service layer over Needle 2 for business-process workflows.

Needle 2 is a 45M-parameter tool-calling model in a 14 MB binary that runs a
whole session in about 28 MB of RAM. It is superb at what it does and entirely
unsuited, as shipped, to sitting behind a concurrent, always-listening
application: the engine is process-global, tuned weights cannot be unloaded,
fine-tuning silently removes the calibrated confidence score, the window is
256 tokens, and `run()` feeds raw tool output straight back into it.

This package is the wrapper that makes it work anyway -- one process per weight
set, a loop the parent owns, a confidence gate that turns residual errors into
escalations, plus the connective tissue an assistant needs: MCP tools, an
Outlook/Obsidian knowledge base, and a voice agent that never blocks on
inference.

Quick start:

    from needlepool import Assistant

    app = await Assistant.create(pst=["archive.pst"], vault="~/Vault")
    answer = await app.ask("when did Ramesh send the lease draft?")
    print(answer.result, answer.total_ms)
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import Settings, detect_hardware, enforce_offline, paths

# Privacy first: this must run before anything imports `needle`.
enforce_offline(strict=False)

from .app import Assistant  # noqa: E402
from .audit import AuditLog  # noqa: E402
from .budget import Budget, BudgetError, count_tokens  # noqa: E402
from .contracts import (Commitment, Contract, InvoiceRecord, MailQuery,  # noqa: E402
                        NoteWrite, Route, Verdict, register, to_needle_schema)
from .driver import CancellationToken, Driver  # noqa: E402
from .gate import Calibrator, Conformal, Gate, GateConfig, Signals  # noqa: E402
from .kb import HybridIndex, ObsidianVault, PstSource, ingest_pst  # noqa: E402
from .llm import NullGuard, OllamaGuard  # noqa: E402
from .orchestrator import Answer, Orchestrator  # noqa: E402
from .pool import NeedlePool  # noqa: E402
from .roles import RoleDef, default_roles  # noqa: E402
from .tools import MCPBridge, MCPServerSpec, Tool, ToolRegistry, tool  # noqa: E402
from .voice import EventBus, JobState, Narrator, VoiceAgent  # noqa: E402

__all__ = [
    "__version__", "Assistant", "Settings", "detect_hardware", "paths", "enforce_offline",
    "NeedlePool", "Driver", "CancellationToken", "Orchestrator", "Answer",
    "Gate", "GateConfig", "Calibrator", "Conformal", "Signals",
    "Budget", "BudgetError", "count_tokens", "AuditLog",
    "Contract", "MailQuery", "NoteWrite", "Verdict", "Route", "Commitment",
    "InvoiceRecord", "register", "to_needle_schema",
    "ToolRegistry", "Tool", "tool", "MCPBridge", "MCPServerSpec",
    "HybridIndex", "ObsidianVault", "PstSource", "ingest_pst",
    "OllamaGuard", "NullGuard",
    "VoiceAgent", "EventBus", "JobState", "Narrator",
    "RoleDef", "default_roles",
]
