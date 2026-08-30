"""Command line: doctor, ingest, ask, bench, budget, gate, serve.

`doctor` is the one to run first on a new machine. Every estimate in the plan
is an estimate; this prints what the machine actually does.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path

from .config import (Settings, detect_hardware, enforce_offline, paths,
                     read_data_root, write_data_root)

enforce_offline(strict=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("needlepool", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="what this machine can actually do")

    p_root = sub.add_parser("data-root", help="show or set the data folder")
    p_root.add_argument("path", nargs="?")

    p_ing = sub.add_parser("ingest", help="index .pst files and/or an Obsidian vault")
    p_ing.add_argument("--pst", nargs="*", default=[])
    p_ing.add_argument("--vault")
    p_ing.add_argument("--full", action="store_true", help="reindex everything")

    p_ask = sub.add_parser("ask", help="one question against the index")
    p_ask.add_argument("query")
    p_ask.add_argument("--vault")
    p_ask.add_argument("--stub", action="store_true", help="run without the engine")
    p_ask.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("bench", help="measure real tps on this machine")
    p_bench.add_argument("--turns", type=int, default=20)
    p_bench.add_argument("--stub", action="store_true")
    p_bench.add_argument("--ollama", action="store_true", help="also benchmark DFlash")

    sub.add_parser("budget", help="token cost of every role and tool")

    p_gate = sub.add_parser("gate", help="fit the gate on labelled examples")
    p_gate.add_argument("labels", help="JSONL with {signals:{...}, correct:bool}")
    p_gate.add_argument("--alpha", type=float, default=0.02)

    p_audit = sub.add_parser("audit", help="summarise the decision log")
    p_audit.add_argument("--day", help="YYYYMMDD")

    args = parser.parse_args(argv)
    return {
        "doctor": cmd_doctor, "data-root": cmd_data_root, "ingest": cmd_ingest,
        "ask": cmd_ask, "bench": cmd_bench, "budget": cmd_budget,
        "gate": cmd_gate, "audit": cmd_audit,
    }[args.cmd](args)


# --------------------------------------------------------------------------


def cmd_doctor(args) -> int:
    from .kb.pst import available_readers

    hw = detect_hardware()
    print("hardware")
    print(f"  platform      {hw.platform}")
    print(f"  cpu cores     {hw.cpu_count}")
    print(f"  ram           {hw.total_ram_gb:.1f} GB")
    print(f"  gpu           {'yes, %.1f GB' % hw.gpu_vram_gb if hw.has_cuda else 'none detected'}")
    print(f"  profile       {hw.tier}  -> synthesis model {hw.synthesis_model}, "
          f"answers capped at {hw.max_answer_tokens} tokens")

    print("\nengine")
    try:
        import needle  # noqa: F401

        print(f"  cactus-needle {needle.__version__} (pin this: .cact archives are "
              f"tied to the engine version)")
    except ImportError:
        print("  cactus-needle NOT INSTALLED -- the stub engine will be used")
        print("                pip install 'needlepool[engine]'")

    print("\npst readers")
    for name, ok in available_readers().items():
        print(f"  {name:<12} {'yes' if ok else 'no'}")
    if not any(available_readers().values()):
        print("  none available -- pip install 'needlepool[pst]'")

    print("\noptional")
    for module, extra in (("mcp", "mcp"), ("hnswlib", "index"), ("watchdog", "obsidian"),
                          ("httpx", "ollama"), ("faster_whisper", "voice")):
        try:
            __import__(module)
            print(f"  {module:<16} yes")
        except ImportError:
            print(f"  {module:<16} no    pip install 'needlepool[{extra}]'")

    print("\npaths")
    p = paths()
    print(f"  data root     {p.root}")
    print(f"  index         {p.index}")
    print(f"  audit         {p.audit}")
    print("\nprivacy: NEEDLE_TELEMETRY=0, DO_NOT_TRACK=1, HF_HUB_OFFLINE=1 enforced")
    return 0


def cmd_data_root(args) -> int:
    if args.path:
        write_data_root(Path(args.path))
        print(f"data root set to {read_data_root()}")
    else:
        print(read_data_root())
    return 0


def cmd_ingest(args) -> int:
    from .kb.index import HybridIndex
    from .kb.obsidian import ObsidianVault
    from .kb.pst import ingest_pst

    p = paths().ensure()
    index = HybridIndex(p.index / "kb.sqlite3")
    if args.pst:
        def progress(store: str, n: int) -> None:
            print(f"  {store}: {n} messages", end="\r", flush=True)

        for report in ingest_pst(args.pst, index, full=args.full, progress=progress):
            print(f"\n  {report['store']}: +{report['added']} new, "
                  f"{report['updated']} updated, {report['skipped']} unchanged "
                  f"(reader: {report['reader']})")
    if args.vault:
        report = ObsidianVault(args.vault).sync_into(index, full=args.full)
        print(f"  vault: +{report['added']} new, {report['updated']} updated, "
              f"{report['skipped']} unchanged")
    print(f"index now holds {index.count()} documents "
          f"({index.count('mail')} mail, {index.count('vault')} notes)")
    return 0


def cmd_ask(args) -> int:
    async def run() -> int:
        from .app import Assistant

        settings = Settings.load()
        if args.stub:
            settings.engine_impl = "stub"
        async with await Assistant.create(vault=args.vault, settings=settings) as app:
            answer = await app.ask(args.query)
            if args.json:
                print(json.dumps({
                    "kind": answer.kind, "decision": answer.decision,
                    "p": round(answer.p, 3), "tier": answer.tier,
                    "total_ms": answer.total_ms, "timings": answer.timings,
                    "hits": len(answer.hits), "problems": answer.problems,
                }, indent=2, default=str))
            else:
                from .voice.narration import Narrator

                print(f"[{answer.decision} p={answer.p:.2f} {answer.total_ms:.0f} ms "
                      f"via {answer.tier}]")
                print(Narrator().answered(answer.result, flagged=answer.flagged))
                for stage, ms in answer.timings.items():
                    print(f"    {stage:<12} {ms:7.1f} ms")
                if answer.prose:
                    print("\n" + answer.prose)
        return 0

    return asyncio.run(run())


def cmd_bench(args) -> int:
    async def run() -> int:
        import statistics
        import time

        from .pool import NeedlePool
        from .roles import default_roles

        settings = Settings.load()
        impl = "stub" if args.stub else settings.engine_impl
        roles = default_roles(today=date.today().isoformat())
        pool = NeedlePool(deadline_ms=5000)
        queries = [
            "what did Ramesh send about the Chennai lease last March",
            "unread mail from finance this week",
            "invoices from Acme with attachments",
            "when did the landlord reply",
        ]
        print(f"engine: {impl}\n")
        try:
            for name in ("route", "plan", "verify"):
                role = roles[name]
                spec = role.to_spec(engine_impl=impl)
                pool.start_role(spec)
                latencies, tps = [], []
                for i in range(args.turns):
                    t0 = time.perf_counter()
                    env = pool.complete(name, queries[i % len(queries)], deadline_ms=5000)
                    latencies.append((time.perf_counter() - t0) * 1000)
                    if env.decode_tps:
                        tps.append(env.decode_tps)
                latencies.sort()
                print(f"{name:<8} p50 {statistics.median(latencies):6.1f} ms   "
                      f"p95 {latencies[int(len(latencies) * .95)]:6.1f} ms   "
                      f"decode {statistics.mean(tps):7.1f} tps" if tps else
                      f"{name:<8} p50 {statistics.median(latencies):6.1f} ms")
        finally:
            pool.shutdown()

        if args.ollama:
            from .llm.ollama import OllamaGuard

            hw = detect_hardware()
            guard = OllamaGuard(settings.ollama_model or hw.synthesis_model,
                                settings.ollama_url)
            if await guard.available():
                print("\nheavy tier")
                for k, v in (await guard.benchmark()).items():
                    print(f"  {k:<22} {v}")
            else:
                print("\nheavy tier: ollama not reachable")
        return 0

    return asyncio.run(run())


def cmd_budget(args) -> int:
    from .budget import count_tokens
    from .roles import default_roles

    roles = default_roles(today=date.today().isoformat())
    budget = Settings.load().budget()
    print(f"window {budget.window} = tools {budget.tools_max} + query "
          f"{budget.query_max} + output {budget.output_reserve}\n")
    failures = 0
    for name, role in roles.items():
        schemas = role.schemas()
        rendered = role.system + "\n" + "\n".join(
            json.dumps(s, separators=(",", ":")) for s in schemas)
        used = count_tokens(rendered)
        headroom = budget.tools_max - used
        flag = "ok " if headroom >= 0 else "OVER"
        failures += headroom < 0
        print(f"  {flag} {name:<19} {len(schemas)} tool(s)  {used:4d} pinned  "
              f"headroom {headroom:+d}")
    print("\nper contract")
    from .contracts import registry, to_needle_schema

    for cname, cls in sorted(registry.items()):
        n = count_tokens(json.dumps(to_needle_schema(cls), separators=(",", ":")))
        print(f"    {cname:<16} {n:4d} tokens")
    return 1 if failures else 0


def cmd_gate(args) -> int:
    from .gate import Calibrator, Conformal, Signals

    rows = []
    for line in Path(args.labels).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        rows.append((Signals(**data["signals"]), bool(data["correct"])))
    if not rows:
        print("no labelled rows found", file=sys.stderr)
        return 1

    cal = Calibrator()
    report = cal.fit(rows)
    p = paths().ensure()
    cal.save(p.calibration / "gate.json")
    print(f"fitted on {report['n']} examples: brier {report['brier']}, "
          f"train accuracy {report['train_accuracy']}")

    correct_scores = [cal.predict(s) for s, ok in rows if ok]
    try:
        conformal = Conformal(args.alpha)
        threshold = conformal.fit(correct_scores)
        (p.calibration / "conformal.json").write_text(
            json.dumps(conformal.to_dict(), indent=2), encoding="utf-8")
        print(f"conformal threshold at alpha={args.alpha}: {threshold:.3f} "
              f"(act at or above this for a bounded error rate)")
    except ValueError as exc:
        print(f"conformal calibration skipped: {exc}")

    acted = sum(1 for s, _ in rows if cal.predict(s) >= cal.predict(rows[0][0]) * 0)
    print(f"\nreview {p.calibration} before shipping; {acted} rows scored")
    return 0


def cmd_audit(args) -> int:
    from .audit import AuditLog

    log = AuditLog(paths().audit)
    print(json.dumps(log.summary(args.day), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
