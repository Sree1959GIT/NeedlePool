"""Process-wide configuration, paths and the privacy assertions.

Two rules this module exists to enforce:

1. Nothing about the user's data leaves the machine. Needle ships anonymous
   telemetry on by default; we turn it off *before* `needle` is ever imported
   and assert it afterwards.
2. No application data is written next to the executable or into userdata.
   Everything lives under one user-chosen data root, with model caches
   referenced by path rather than duplicated.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

# --------------------------------------------------------------------------
# Privacy: must run before `import needle` anywhere in the process.
# --------------------------------------------------------------------------

_PRIVACY_ENV = {
    "NEEDLE_TELEMETRY": "0",
    "DO_NOT_TRACK": "1",
    "HF_HUB_OFFLINE": "1",
}


def enforce_offline(strict: bool = True) -> None:
    """Set the offline/no-telemetry environment. Call at the very top of every
    entry point (app boot, worker boot, CLI) before importing `needle`."""
    for key, value in _PRIVACY_ENV.items():
        os.environ[key] = value
    if strict and "needle" in sys.modules:
        # Telemetry decisions in `needle._telemetry` are read at call time, not
        # import time, so this is a warning rather than a failure -- but an
        # import that happened before us means some other module is not
        # following the entry-point rule.
        import warnings

        warnings.warn(
            "needle was imported before enforce_offline(); move the call earlier",
            stacklevel=2,
        )


def assert_offline() -> None:
    bad = {k: os.environ.get(k) for k, v in _PRIVACY_ENV.items() if os.environ.get(k) != v}
    if bad:
        raise RuntimeError(f"offline environment not enforced: {bad}")


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------


def _default_data_root() -> Path:
    """The data root is user-chosen at first run; this is only the fallback.

    Windows -> %LOCALAPPDATA%\\NeedlePool, else ~/.local/share/needlepool.
    The pointer to a user-chosen root is stored in ``pointer_path()``.
    """
    env = os.environ.get("NEEDLEPOOL_DATA")
    if env:
        return Path(env).expanduser()
    if platform.system() == "Windows":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "NeedlePool"
    return Path.home() / ".local" / "share" / "needlepool"


def pointer_path() -> Path:
    """One-line file recording where the user put their data root."""
    if platform.system() == "Windows":
        base = os.environ.get("PROGRAMDATA") or "C:/ProgramData"
        return Path(base) / "NeedlePool" / "data_root.txt"
    return Path.home() / ".config" / "needlepool" / "data_root.txt"


def read_data_root() -> Path:
    p = pointer_path()
    if p.exists():
        text = p.read_text(encoding="utf-8").strip()
        if text:
            return Path(text)
    return _default_data_root()


def write_data_root(root: Path) -> None:
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    p = pointer_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(root), encoding="utf-8")


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def models(self) -> Path:      # tuned .cact archives we build
        return self.root / "models"

    @property
    def engine(self) -> Path:      # vendored libneedle binary (NEEDLE_LIB_PATH)
        return self.root / "engine"

    @property
    def index(self) -> Path:       # sqlite + vector index
        return self.root / "index"

    @property
    def tool_index(self) -> Path:  # persisted Needle tool embeddings, per role
        return self.root / "tool_index"

    @property
    def audit(self) -> Path:
        return self.root / "audit"

    @property
    def calibration(self) -> Path:
        return self.root / "calibration"

    @property
    def cache(self) -> Path:       # STT/TTS models, if not already on the machine
        return self.root / "cache"

    def ensure(self) -> "Paths":
        for p in (self.models, self.engine, self.index, self.tool_index,
                  self.audit, self.calibration, self.cache):
            p.mkdir(parents=True, exist_ok=True)
        return self


def paths() -> Paths:
    return Paths(read_data_root())


# --------------------------------------------------------------------------
# Hardware profile -- decides the synthesis tier (see docs/PLAN.md §6.3)
# --------------------------------------------------------------------------


@dataclass
class HardwareProfile:
    cpu_count: int
    total_ram_gb: float
    has_cuda: bool
    gpu_vram_gb: float
    platform: str

    @property
    def tier(self) -> str:
        """'gpu' -> 8B Q4 synthesis; 'cpu' -> 3B Q4, capped answers, prefer extractive."""
        return "gpu" if self.has_cuda and self.gpu_vram_gb >= 6 else "cpu"

    @property
    def synthesis_model(self) -> str:
        return "llama3.1:8b-instruct-q4_K_M" if self.tier == "gpu" else "llama3.2:3b-instruct-q4_K_M"

    @property
    def max_answer_tokens(self) -> int:
        return 400 if self.tier == "gpu" else 120


def detect_hardware() -> HardwareProfile:
    cpu = os.cpu_count() or 4
    ram = 8.0
    try:  # psutil is optional; fall back to a conservative guess
        import psutil  # type: ignore

        ram = psutil.virtual_memory().total / 1e9
    except Exception:
        pass

    has_cuda, vram = False, 0.0
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            vram = max(float(x) for x in out.stdout.split()) / 1024.0
            has_cuda = True
    except Exception:
        pass

    return HardwareProfile(cpu, ram, has_cuda, vram, platform.system())


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


@dataclass
class Settings:
    # Engine
    engine_impl: str = "auto"            # auto | needle | stub
    needle_lib_path: str | None = None   # pins the vendored engine binary

    # Pool
    request_deadline_ms: int = 400
    worker_boot_timeout_s: float = 30.0
    circuit_breaker_failures: int = 3

    # Window discipline. Needle's sliding window is 256 tokens with the tools
    # pinned as KV sinks, so the window is split, not reserved -- see
    # needlepool.budget.Budget for the arithmetic.
    context_window: int = 256
    tools_max_tokens: int = 150
    query_max_tokens: int = 34
    output_reserve_tokens: int = 72
    max_digest_tokens: int = 40
    max_chunk_tokens: int = 180

    # Gate
    tau_high: float = 0.80
    tau_low: float = 0.45
    self_consistency: bool = True
    conformal_alpha: float = 0.02

    # Heavy tier
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""               # blank -> hardware profile decides
    dflash: bool = False                 # opt-in; benchmark before trusting it

    # Language gate: Needle's confidence head is unreliable off-English
    english_only_gate: bool = True

    @property
    def token_budget(self) -> int:
        """What a role may pin: tools plus the system turn."""
        return self.tools_max_tokens

    def budget(self):
        from .budget import Budget

        return Budget(window=self.context_window, tools_max=self.tools_max_tokens,
                      query_max=self.query_max_tokens,
                      output_reserve=self.output_reserve_tokens,
                      max_digest=self.max_digest_tokens,
                      max_chunk=self.max_chunk_tokens)

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or (paths().root / "settings.json")
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            known = set(cls.__dataclass_fields__)
            return cls(**{k: v for k, v in data.items() if k in known})
        return cls()

    def save(self, path: Path | None = None) -> None:
        path = path or (paths().root / "settings.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
