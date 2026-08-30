# needlepool

A confidence-gated service layer over [Needle 2](https://github.com/cactus-compute/needle) for business-process workflows: tool calling and MCP, an Outlook `.pst` and Obsidian knowledge base, and a voice agent that never blocks on inference.

Needle 2 is a 45M-parameter tool-calling model in a 14 MB binary that runs a whole session in about 28 MB of RAM. It is excellent at what it does and, as shipped, unsuited to sitting behind a concurrent, always-listening application. This package is the wrapper that makes it work anyway.

```
                    ┌── voice agent (own task — subscribes, never awaits) ──┐
                    └──────────────────────┬───────────────────────────────┘
                                           │ events
  ┌────────────────────────────────────────▼──────────────────────────────┐
  │ orchestrator — owns the loop, replaces needle.run()                    │
  └──┬─────────┬─────────────┬──────────────┬─────────────┬───────────────┘
  N-ROUTE   N-PLAN      retrieval        N-VERIFY      N-ACT
  base ✓    tuned ✗     FTS5 + HNSW      base ✓        tuned ✗
  28 MB     28 MB       no model         28 MB         28 MB
                                            │
                                          gate → act / act-and-say-so / escalate
                                                                  │
                                              Ollama (± DFlash2) → cloud
```

---

## Why the wrapper exists

Five properties of `cactus-needle` v2.0.8 make it unusable directly behind an app. Each one drove a design decision here.

| | What the code does | What this package does about it |
|---|---|---|
| **B1** | `needle_init` / `needle_complete` carry no context handle; state lives in module globals and `_bind()` re-inits on every agent switch. No thread safety. | One OS process per role (`worker.py`, `pool.py`). 28 MB a piece makes eight of them unremarkable. |
| **B2** | A loaded `.cact` can never be unloaded — constructing a base agent afterwards raises. | Weights are part of a role's identity. A tuned role and a base role are always separate processes. |
| **B3** | **Fine-tuning does not update the confidence head**, so tuned weights report `confidence = None`. | The router and verifier are permanently base-weighted, and the gate treats a missing confidence as *unmeasured*, never as zero. |
| **B4** | 256-token sliding window, tools pinned as KV sinks. | `budget.py` splits the window explicitly and fails CI when a schema outgrows its share. Needle never reads the corpus. |
| **B5** | `run()` feeds `json.dumps(tool_results)` straight back — no size bound, timeout, retry or cancellation. | `driver.py` owns the loop: digest to ≤40 tokens, re-validate semantically, per-step deadline, idempotency keys, cancellation, audit. |

Two findings only showed up once the tests ran, and both are fixed here:

- **Pydantic renders `Optional[str]` as `anyOf: [{...}, {"type": "null"}]`** with the pattern buried in a branch. Needle's own `pydantic_schema` passes that through unchanged, so a constraint you carefully declared is compiled into no grammar at all. `schema.py` flattens it. It also drops `title`/`default`, which together **cut `MailQuery` from 380 tokens to 141** — the difference between a role that fits the window and one that quietly doesn't.
- **`Commitment` and `InvoiceRecord` together pin 251 tokens against a 150-token cap.** So they are two roles, not one. That is `budget.check_role`'s advice taken rather than argued with.

---

## Install

```sh
pip install -e .                      # core: contracts, pool, gate, driver, KB
pip install -e ".[engine]"            # the real Needle engine (pinned to 2.0.8)
pip install -e ".[all]"               # MCP, vectors, PST, Obsidian, Ollama, voice
```

Everything runs without the engine binary: `engine_impl="stub"` substitutes a deterministic stand-in so the pool, driver, gate, KB and voice layers are all testable and demonstrable before you download anything.

```sh
needlepool doctor          # what this machine can actually do — run this first
needlepool budget          # token cost of every role and contract
python examples/quickstart.py
python examples/voice_session.py
```

---

## Use

```python
from needlepool import Assistant

app = await Assistant.create(pst=["archive.pst"], vault="~/Vault", ingest=True)

answer = await app.ask("when did Ramesh send the lease draft?")
print(answer.decision, answer.p, answer.total_ms, answer.timings)

voice = app.voice(stt=WhisperSTT(), tts=PiperTTS())
await voice.run()
```

### Adding a business object

One Pydantic model generates the Needle tool schema, the storage validators, the fine-tuning JSONL and the voice narration template. Push every constraint into `Field`: the byte-level grammar makes an invalid value **unemittable** rather than merely unlikely, which is the cheapest accuracy in the system and works on base weights before any fine-tuning.

```python
from needlepool import Contract, register
from pydantic import Field
from typing import Annotated, Literal, Optional

@register
class PurchaseOrder(Contract):
    """A purchase order."""
    __tool_name__ = "purchase_order"
    __narration__ = "a purchase order for {vendor}, {currency} {total}."
    __hidden__ = ("internal_ref",)        # never shown to the model

    vendor: Annotated[str, Field(max_length=80, description="verbatim")]
    total:  Annotated[float, Field(ge=0, le=1e9)]
    status: Literal["draft", "approved", "sent"] = "draft"
    due:    Optional[Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]] = None

    def check(self, ctx=None):            # what the grammar cannot express
        return ["due date is not real"] if self.due and not _is_real(self.due) else []
```

Then `needlepool budget` tells you whether it fits, and the test suite fails if it doesn't.

### MCP servers

MCP tool definitions are written for models with 100k-token contexts. Handing one to Needle unmodified either blows the window or produces a grammar the model cannot navigate. `narrow_schema` does a deliberate, *reported* lossy translation — it keeps every constraint the grammar can enforce, drops what it can't, trims descriptions, then sheds optional properties, and never drops a required field. Anything discarded is re-checked after decoding against the original schema: the grammar narrows, validation restores.

```python
from needlepool import MCPServerSpec

app = await Assistant.create(mcp_servers=[
    MCPServerSpec(name="fs", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "~/Docs"]),
    MCPServerSpec(name="tracker", url="https://internal.example/mcp",
                  include=("create_ticket", "search_tickets"),
                  side_effect_tools=("create_ticket",)),
])
for name, tokens, dropped in app.mcp.loss_report():
    print(name, tokens, dropped)          # see exactly what was narrowed away
```

### The gate

Six signals into one calibrated probability, then two thresholds.

| | signal | cost |
|---|---|---|
| s₁ | router confidence (base weights only) | free |
| s₂ | verifier verdict and its confidence | ~70 ms |
| s₃ | schema + business-predicate validation | ~1 ms |
| s₄ | retrieval agreement — does the plan's own top hit satisfy the plan? | free |
| s₅ | self-consistency across two samples | ~120 ms |
| s₆ | out-of-distribution flags — non-English, over budget, unknown entity | ~2 ms |

Untrained, it uses a transparent hand-weighted rule so the system is usable and inspectable on day one. Fit it on 300–600 labelled examples from the user's own corpus and it becomes logistic regression whose probabilities mean something:

```sh
needlepool gate labels.jsonl --alpha 0.02
```

That also fits a **split-conformal** threshold, which turns a chosen error rate into a number rather than a hope — the defensible version of "without compromising accuracy".

> **On s₆.** Needle's own docs record *correct Spanish calls scoring confidence 0.0*, and non-English text fragments into ~1.7× more tokens. Off-English input is not "slightly worse", it is a different regime, so it routes to the heavy tier rather than trusting a meaningless score. Measure your corpus's language mix before trusting any accuracy estimate.

### The voice contract

Three rules, each enforced by a test:

1. **The agent subscribes to job events; it never awaits a job.** A five-second inference cannot stop it talking or listening.
2. **Barge-in wins.** The user speaking cancels the in-flight job and stops TTS inside ~150 ms.
3. **It describes the result; it does not read it out.** Because Needle returns typed JSON, the spoken update is *templated from the structure* — instant, deterministic, and incapable of hallucinating a field that doesn't exist. The prose streams only after an explicit "read it out".

```
[0.00s] 🔊 One moment, checking.
[0.01s] 🔊 Two messages from Asha and Ramesh between the 12th and the 14th of March. One has an attachment.
[0.02s] 🔊 Two messages, the most recent from Ramesh, on the 12th of March. Subject: Chennai lease draft.
```

The acknowledgement is pre-rendered and TTS-cached, which is why perceived latency is roughly constant no matter which tier answers.

---

## Layout

```
needlepool/
  config.py        privacy enforcement, data root, hardware profile
  schema.py        JSON-Schema → the flat dialect Needle's grammar compiles
  contracts.py     one Pydantic model, four consumers
  budget.py        the 256-token window, split and asserted
  engine.py        the only file that imports `needle` (+ a stub engine)
  worker.py        one process, one Needle, for the process's life
  pool.py          supervisor: deadlines, kill/respawn, circuit breaker
  driver.py        the loop that replaces needle.run()
  gate.py          signals → calibrator → conformal → decision
  audit.py         append-only decision log (content hashed, never stored)
  orchestrator.py  route → plan → retrieve → verify → gate → answer/escalate
  roles.py         what each Needle process is, and why it is separate
  app.py           Assistant — wires it all together
  cli.py           doctor · ingest · ask · bench · budget · gate · audit
  tools/           registry, @tool, MCP bridge + schema narrowing
  kb/              hybrid index, Obsidian vault, PST ingestion
  llm/             the heavy tier (Ollama, DFlash benchmark)
  voice/           event bus, narration, agent state machine, STT/TTS
```

83 tests, all passing without the engine binary installed.

---

## Privacy and packaging

- `NEEDLE_TELEMETRY=0`, `DO_NOT_TRACK=1`, `HF_HUB_OFFLINE=1` are set before `needle` is imported anywhere, and asserted at engine construction.
- All application data lives under one user-chosen root; a one-line pointer sits in `%PROGRAMDATA%`. Nothing is written beside the executable or into userdata.
- Model caches are *referenced*, never duplicated: Ollama keeps its own store, Needle its own cache, Whisper/Piper take an override path.
- Mail content never leaves the machine unless a cloud tier is explicitly enabled.
- Pin `cactus-needle==2.0.8` and vendor the engine binary: `.cact` archives are tied to the engine version.
- The audit log hashes inputs rather than storing them, so it can be handed to an auditor without shipping the corpus.

## On DFlash

Real and worth trying — [z-lab/dflash](https://github.com/z-lab/dflash), MIT, ICML 2026; DFlash 2 adds llama.cpp and Ollama and reports 2.7–3.4× on its target models. But gains are model-specific, speculative decoding pays off most when decode is memory-bandwidth bound (i.e. on GPU), and the Ollama path is new. So it is off by default and `OllamaGuard.benchmark()` measures the real number on the real machine:

```sh
needlepool bench --ollama
```

Budget 1.6–2.5× on a laptop GPU and 1.2–1.6× CPU-only; treat anything above that as upside.

## Licence

Apache-2.0, matching `cactus-needle`.
