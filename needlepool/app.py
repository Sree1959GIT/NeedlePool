"""`Assistant` -- one object that wires the whole stack together.

Everything below it is separately usable, but most callers want this: start
the workers, open the index, connect the MCP servers, pick a guard model, and
hand back something with `.ask()` and `.voice()`.
"""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Sequence

from .audit import AuditLog
from .config import Paths, Settings, detect_hardware, paths as default_paths
from .driver import CancellationToken
from .gate import Calibrator, Conformal, Gate, GateConfig
from .kb.index import HybridIndex
from .kb.obsidian import ObsidianVault
from .kb.pst import ingest_pst
from .llm.base import GuardModel, NullGuard
from .llm.ollama import OllamaGuard
from .orchestrator import Answer, Orchestrator
from .pool import NeedlePool
from .roles import ACT, EXTRACT_ROLES, PLAN, ROUTE, VERIFY, default_roles
from .tools.mcp import MCPBridge, MCPServerSpec
from .tools.registry import Tool, ToolRegistry
from .voice.agent import VoiceAgent
from .voice.events import EventBus
from .voice.io import NullSpeechIn, NullSpeechOut, SpeechIn, SpeechOut


class Assistant:
    def __init__(self, *, pool: NeedlePool, index: HybridIndex, registry: ToolRegistry,
                 orchestrator: Orchestrator, bus: EventBus, settings: Settings,
                 paths: Paths, vault: ObsidianVault | None = None,
                 mcp: MCPBridge | None = None, audit: AuditLog | None = None):
        self.pool = pool
        self.index = index
        self.registry = registry
        self.orchestrator = orchestrator
        self.bus = bus
        self.settings = settings
        self.paths = paths
        self.vault = vault
        self.mcp = mcp
        self.audit = audit

    # ----------------------------------------------------------------- build

    @classmethod
    async def create(cls, *, pst: Sequence[str | Path] = (),
                     vault: str | Path | None = None,
                     mcp_servers: Iterable[MCPServerSpec] = (),
                     extra_tools: Iterable[Tool] = (),
                     settings: Settings | None = None,
                     tuned: bool = False,
                     engine_impl: str | None = None,
                     guard: GuardModel | None = None,
                     ingest: bool = False,
                     user: str = "") -> "Assistant":
        settings = settings or Settings.load()
        p = default_paths().ensure()
        hardware = detect_hardware()
        budget = settings.budget()

        # --- index
        index = HybridIndex(p.index / "kb.sqlite3")

        vault_obj = ObsidianVault(vault, budget=budget) if vault else None

        if ingest and pst:
            await asyncio.to_thread(ingest_pst, list(pst), index)
        if ingest and vault_obj is not None:
            await asyncio.to_thread(vault_obj.sync_into, index)

        # --- tools
        registry = ToolRegistry(budget=budget)
        registry.extend(extra_tools)
        bridge: MCPBridge | None = None
        if mcp_servers:
            bridge = MCPBridge(mcp_servers)
            await bridge.connect()
            registry.extend(await bridge.tools())

        # --- workers, one process per role
        pool = NeedlePool(deadline_ms=settings.request_deadline_ms,
                          boot_timeout_s=settings.worker_boot_timeout_s,
                          breaker_failures=settings.circuit_breaker_failures)
        roles = default_roles(today=date.today().isoformat(), models_dir=p.models,
                              user=user, tuned=tuned)
        impl = engine_impl or ("stub" if settings.engine_impl == "stub"
                               else settings.engine_impl)
        env = {}
        if settings.needle_lib_path:
            env["NEEDLE_LIB_PATH"] = settings.needle_lib_path
        for name in (ROUTE, PLAN, *EXTRACT_ROLES, VERIFY, ACT):
            role = roles[name]
            spec = role.to_spec(engine_impl=impl, tool_index_dir=p.tool_index)
            spec.env.update(env)
            # Assert the static prompt fits before spawning: a role that cannot
            # fit its own tools is a build error, not a runtime surprise.
            budget.check_role(role=name, system=spec.system, tools=spec.tools,
                              query_max=role.query_max)
            pool.start_role(spec, replicas=role.replicas)

        # --- gate
        gate = Gate(
            GateConfig(tau_high=settings.tau_high, tau_low=settings.tau_low),
            Calibrator.load(p.calibration / "gate.json"),
            _load_conformal(p.calibration / "conformal.json", settings.conformal_alpha),
        )

        # --- heavy tier
        if guard is None:
            model = settings.ollama_model or hardware.synthesis_model
            candidate = OllamaGuard(model, settings.ollama_url, dflash=settings.dflash)
            guard = candidate if await candidate.available() else NullGuard()

        bus = EventBus()
        audit = AuditLog(p.audit)
        orchestrator = Orchestrator(
            pool, index, registry, gate=gate, guard=guard, bus=bus, audit=audit,
            budget=budget, vault=vault_obj, english_only=settings.english_only_gate,
            max_answer_tokens=hardware.max_answer_tokens)

        return cls(pool=pool, index=index, registry=registry, orchestrator=orchestrator,
                   bus=bus, settings=settings, paths=p, vault=vault_obj, mcp=bridge,
                   audit=audit)

    # ------------------------------------------------------------------- use

    async def ask(self, query: str, *, token: CancellationToken | None = None) -> Answer:
        return await self.orchestrator.ask(query, token=token)

    async def extract(self, text: str, *, kind: str = "commitment") -> Answer:
        return await self.orchestrator.extract(text, kind=kind)

    def voice(self, *, stt: SpeechIn | None = None, tts: SpeechOut | None = None,
              heartbeat_s: float = 6.0) -> VoiceAgent:
        """A voice agent wired to this assistant. It subscribes to the bus and
        never awaits a job -- see voice/agent.py for why that matters."""
        return VoiceAgent(bus=self.bus, submit=self.ask,
                          stt=stt or NullSpeechIn(), tts=tts or NullSpeechOut(),
                          heartbeat_s=heartbeat_s)

    async def sync(self, *, pst: Sequence[str | Path] = (), full: bool = False) -> dict:
        """Nightly incremental sync. Only what changed is parsed and embedded."""
        report: dict[str, Any] = {}
        if pst:
            report["mail"] = await asyncio.to_thread(ingest_pst, list(pst), self.index,
                                                     full=full)
        if self.vault is not None:
            report["vault"] = await asyncio.to_thread(self.vault.sync_into, self.index,
                                                      full=full)
        report["documents"] = self.index.count()
        return report

    def health(self) -> dict:
        return {"workers": self.pool.stats(), "gate": self.orchestrator.gate.to_dict(),
                "documents": self.index.count(), "tools": len(self.registry),
                "guard": getattr(self.orchestrator.guard, "name", "none")}

    async def aclose(self) -> None:
        if self.mcp is not None:
            await self.mcp.close()
        if self.audit is not None:
            self.audit.close()
        self.pool.shutdown()
        self.index.close()

    async def __aenter__(self) -> "Assistant":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()


def _load_conformal(path: Path, alpha: float) -> Conformal | None:
    import json

    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    conformal = Conformal(data.get("alpha", alpha))
    conformal.threshold = data.get("threshold")
    conformal.n = data.get("n", 0)
    return conformal
