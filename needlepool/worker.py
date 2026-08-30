"""A worker process: one process, one Needle, for the life of the process.

Why a process and not a thread: `needle_init` / `needle_complete` carry no
context handle and mutate process-global state, and a loaded `.cact` can never
be unloaded. Threads would interleave; a second weight set in the same process
raises. So isolation is per-process, which the 28 MB session makes affordable.

The worker never calls `needle.run()`. The agentic loop lives in the parent
(`needlepool.driver`) where deadlines, digestion, validation and cancellation
can be enforced.
"""

from __future__ import annotations

import os
import time
import traceback
from typing import Any

from . import protocol as P


def worker_main(conn, spec_dict: dict) -> None:  # pragma: no cover - runs in a child process
    """Entry point handed to `multiprocessing.Process`.

    Must be importable at module level for the `spawn` start method used on
    Windows, so it takes plain arguments and imports everything itself.
    """
    from .config import enforce_offline

    enforce_offline(strict=False)

    spec = P.WorkerSpec.from_dict(spec_dict)
    for key, value in spec.env.items():
        os.environ[key] = value

    try:
        from .engine import build_engine

        started = time.perf_counter()
        engine = build_engine(
            spec.engine_impl,
            tools=spec.tools,
            system=spec.system,
            weights=spec.weights,
            tool_index_path=spec.tool_index_path,
            buffer_size=spec.buffer_size,
        )
        # Pre-warm: the first completion pays page faults and first-touch cost,
        # and we would rather pay it here than on the user's first sentence.
        try:
            engine.complete("ping", max_new_tokens=8)
            engine.reset()
        except Exception:
            pass
        boot_ms = (time.perf_counter() - started) * 1000
        conn.send(P.ok(ready=True, role=spec.role, boot_ms=boot_ms,
                       calibrated=engine.calibrated,
                       engine=type(engine).__name__))
    except Exception as exc:
        conn.send(P.error(f"{exc}\n{traceback.format_exc()}", kind="boot_failed"))
        return

    stats: dict[str, Any] = {"calls": 0, "errors": 0, "total_ms": 0.0,
                             "decode_tps": [], "peak_ram_mb": 0.0}

    while True:
        try:
            msg = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        cmd = msg.get("cmd")

        if cmd == P.CMD_SHUTDOWN:
            conn.send(P.ok())
            return

        if cmd == P.CMD_PING:
            conn.send(P.ok(pong=True, role=spec.role))
            continue

        if cmd == P.CMD_STATS:
            conn.send(P.ok(stats=_snapshot(stats)))
            continue

        if cmd == P.CMD_RESET:
            try:
                engine.reset()
                conn.send(P.ok())
            except Exception as exc:
                conn.send(P.error(str(exc), kind="reset_failed"))
            continue

        if cmd == P.CMD_COMPLETE:
            text = msg.get("text", "")
            max_new = int(msg.get("max_new_tokens") or spec.max_new_tokens)
            try:
                env = engine.complete(text, max_new_tokens=max_new)
                stats["calls"] += 1
                stats["total_ms"] += env.latency_ms
                if env.decode_tps:
                    stats["decode_tps"].append(env.decode_tps)
                if env.peak_ram_mb:
                    stats["peak_ram_mb"] = max(stats["peak_ram_mb"], env.peak_ram_mb)
                conn.send(P.ok(envelope=env.to_dict()))
            except Exception as exc:
                stats["errors"] += 1
                conn.send(P.error(f"{exc}", kind="complete_failed"))
            continue

        conn.send(P.error(f"unknown command: {cmd}", kind="bad_command"))


def _snapshot(stats: dict) -> dict:
    tps = stats["decode_tps"]
    return {
        "calls": stats["calls"],
        "errors": stats["errors"],
        "mean_ms": round(stats["total_ms"] / stats["calls"], 2) if stats["calls"] else 0.0,
        "mean_decode_tps": round(sum(tps) / len(tps), 1) if tps else None,
        "peak_ram_mb": stats["peak_ram_mb"] or None,
    }
