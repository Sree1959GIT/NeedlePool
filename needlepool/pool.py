"""Supervisor for the Needle worker processes.

Responsibilities, all of them consequences of the engine's global state:

*  one process per (weights, toolset) pair -- roles never share a process;
*  a hard per-request deadline, because a hung `needle_complete` is
   uninterruptible from the parent. On timeout the worker is killed and
   respawned, which is cheap: 28 MB and a warm engine cache;
*  bounded queues, so a voice app escalates instead of growing a backlog;
*  a circuit breaker per role, so a sick role routes to the heavy tier rather
   than failing every turn.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from . import protocol as P
from .engine import Envelope
from .worker import worker_main


class PoolError(RuntimeError):
    pass


class DeadlineExceeded(PoolError):
    pass


class CircuitOpen(PoolError):
    pass


@dataclass
class WorkerHandle:
    spec: P.WorkerSpec
    process: mp.Process
    conn: Any
    lock: threading.Lock = field(default_factory=threading.Lock)
    calibrated: bool = True
    boot_ms: float = 0.0
    calls: int = 0
    failures: int = 0

    def alive(self) -> bool:
        return self.process.is_alive()

    def close(self) -> None:
        try:
            self.conn.send(P.request(P.CMD_SHUTDOWN))
            self.process.join(timeout=2)
        except Exception:
            pass
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=2)
        try:
            self.conn.close()
        except Exception:
            pass


class NeedlePool:
    """Spawns and supervises workers by role. Thread-safe; async-friendly."""

    def __init__(self, deadline_ms: int = 400, boot_timeout_s: float = 30.0,
                 breaker_failures: int = 3, start_method: str = "spawn"):
        self.deadline_ms = deadline_ms
        self.boot_timeout_s = boot_timeout_s
        self.breaker_failures = breaker_failures
        self._ctx = mp.get_context(start_method)
        self._roles: dict[str, list[WorkerHandle]] = {}
        self._rr: dict[str, int] = {}
        self._open_until: dict[str, float] = {}
        self._guard = threading.Lock()

    # ------------------------------------------------------------------ spawn

    def start_role(self, spec: P.WorkerSpec, replicas: int = 1) -> None:
        with self._guard:
            handles = self._roles.setdefault(spec.role, [])
            for _ in range(replicas):
                handles.append(self._spawn(spec))
            self._rr.setdefault(spec.role, 0)

    def _spawn(self, spec: P.WorkerSpec) -> WorkerHandle:
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=worker_main, args=(child_conn, spec.to_dict()),
            name=f"needle-{spec.role}", daemon=True,
        )
        proc.start()
        child_conn.close()
        if not parent_conn.poll(self.boot_timeout_s):
            proc.kill()
            raise PoolError(f"worker {spec.role!r} did not report ready in {self.boot_timeout_s}s")
        msg = parent_conn.recv()
        if msg.get("rep") != P.REP_OK:
            proc.kill()
            raise PoolError(f"worker {spec.role!r} failed to boot: {msg.get('message')}")
        return WorkerHandle(spec=spec, process=proc, conn=parent_conn,
                            calibrated=bool(msg.get("calibrated", True)),
                            boot_ms=float(msg.get("boot_ms", 0.0)))

    # ---------------------------------------------------------------- calling

    def complete(self, role: str, text: str, *, max_new_tokens: int | None = None,
                 deadline_ms: int | None = None) -> Envelope:
        """Blocking single turn. Raises DeadlineExceeded or CircuitOpen."""
        self._check_breaker(role)
        handle = self._pick(role)
        budget = (deadline_ms or self.deadline_ms) / 1000.0

        with handle.lock:
            if not handle.alive():
                handle = self._replace(role, handle)
            try:
                handle.conn.send(P.request(P.CMD_COMPLETE, text=text,
                                           max_new_tokens=max_new_tokens))
            except (BrokenPipeError, OSError):
                handle = self._replace(role, handle)
                handle.conn.send(P.request(P.CMD_COMPLETE, text=text,
                                           max_new_tokens=max_new_tokens))

            started = time.perf_counter()
            if not handle.conn.poll(budget):
                # A running needle_complete cannot be interrupted; kill it.
                self._replace(role, handle)
                self._trip(role)
                raise DeadlineExceeded(
                    f"role {role!r} exceeded {budget * 1000:.0f} ms; worker respawned")
            msg = handle.conn.recv()
            elapsed = (time.perf_counter() - started) * 1000

        if msg.get("rep") != P.REP_OK:
            handle.failures += 1
            self._trip(role)
            raise PoolError(f"role {role!r}: {msg.get('message')}")

        handle.calls += 1
        handle.failures = 0
        self._open_until.pop(role, None)
        env = Envelope(**msg["envelope"])
        env.latency_ms = env.latency_ms or elapsed
        # Fine-tuned weights report confidence as None; make that explicit
        # rather than letting a caller read a missing key as zero.
        if not handle.calibrated:
            env.confidence = None
        return env

    async def acomplete(self, role: str, text: str, **kw) -> Envelope:
        return await asyncio.to_thread(self.complete, role, text, **kw)

    def reset(self, role: str) -> None:
        handle = self._pick(role)
        with handle.lock:
            handle.conn.send(P.request(P.CMD_RESET))
            if handle.conn.poll(5):
                handle.conn.recv()

    def calibrated(self, role: str) -> bool:
        return self._pick(role).calibrated

    # ------------------------------------------------------------ health/stats

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for role, handles in self._roles.items():
            rows = []
            for h in handles:
                row = {"pid": h.process.pid, "alive": h.alive(), "calls": h.calls,
                       "boot_ms": round(h.boot_ms, 1), "calibrated": h.calibrated,
                       "weights": h.spec.weights or "base"}
                with h.lock:
                    try:
                        h.conn.send(P.request(P.CMD_STATS))
                        if h.conn.poll(2):
                            row.update(h.conn.recv().get("stats", {}))
                    except Exception:
                        pass
                rows.append(row)
            out[role] = {"workers": rows, "breaker_open": role in self._open_until}
        return out

    def shutdown(self) -> None:
        with self._guard:
            for handles in self._roles.values():
                for h in handles:
                    h.close()
            self._roles.clear()

    def __enter__(self) -> "NeedlePool":
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    # -------------------------------------------------------------- internals

    def _pick(self, role: str) -> WorkerHandle:
        handles = self._roles.get(role)
        if not handles:
            raise PoolError(f"no workers for role {role!r}; call start_role() first")
        with self._guard:
            i = self._rr[role] % len(handles)
            self._rr[role] = i + 1
        return handles[i]

    def _replace(self, role: str, dead: WorkerHandle) -> WorkerHandle:
        with self._guard:
            handles = self._roles[role]
            try:
                idx = handles.index(dead)
            except ValueError:
                idx = 0
            dead.close()
            fresh = self._spawn(dead.spec)
            handles[idx] = fresh
            return fresh

    def _trip(self, role: str) -> None:
        handles = self._roles.get(role, [])
        total = sum(h.failures for h in handles)
        if total >= self.breaker_failures:
            self._open_until[role] = time.time() + 30.0

    def _check_breaker(self, role: str) -> None:
        until = self._open_until.get(role)
        if until and time.time() < until:
            raise CircuitOpen(
                f"role {role!r} is failing; route to the heavy tier "
                f"({until - time.time():.0f}s remaining)")
        if until:
            self._open_until.pop(role, None)
