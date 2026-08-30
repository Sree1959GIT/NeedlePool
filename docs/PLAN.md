# Refactoring Needle 2 for a PST-RAG + Voice Business Assistant

**Scope:** turning `cactus-needle` from a single-process library into the fast, gated inference tier of a Windows desktop app that does RAG over Outlook `.pst` files, holds a real-time voice conversation, and escalates to Ollama / cloud only when it must.

**Verdict up front:** Needle 2 is an excellent fit for this app, but *not* in the shape the package ships in. Five properties of the current code make it unusable as-is behind a concurrent, multi-agent, always-listening app. All five are fixable in a wrapper layer — none require forking the engine. The accuracy target (>90% end to end) is reachable, but it comes from the **gate**, not from the model, and one specific design decision (fine-tuning) silently destroys the gate unless you replace it.

---

## 1. What the code actually is

Read of `needle/__init__.py`, `needle/agent/tools.py`, `needle/environments/_harness.py`, `doc/apis.md`, `doc/finetuning.md` at `v2.0.8`.

The Python package is a ~190-line `ctypes` shim over a single native engine. The entire API surface is three C entry points:

```python
lib.needle_init(system, tools_json, tool_index_path) -> int
lib.needle_complete(text, max_new_tokens, buffer, buffer_len) -> int
lib.needle_load(blob, len) -> int
lib.needle_reset() -> None
```

Note what is *absent*: a context or session handle. There is no `needle_ctx_t`. Everything is process-global.

### 1.1 The five blockers

| # | Blocker | Evidence in code | Consequence for your app |
|---|---|---|---|
| **B1** | **Process-global engine.** Module globals `_lib_handle`, `_active`, `_active_weights`, `_active_blob`. `_bind()` re-runs `needle_init` whenever a different agent is used. | `__init__.py` L34–99 | One agent live per process. No thread safety. A FastAPI backend serving two concurrent voice turns will interleave `needle_init` and corrupt state. |
| **B2** | **Tuned weights cannot be unloaded.** Once a `.cact` is loaded, constructing a base agent raises. | `__init__.py` L79–95, explicit error text | You *must* run one OS process per weight set. Your "two Needles" idea is not a choice — it is forced by the runtime. |
| **B3** | **Fine-tuning kills confidence.** The LoRA pipeline does not update the confidence head, so the package sets `response["confidence"] = None` and warns at construction. | `__init__.py` L60–63, L135–136; `finetuning.md` §"What finetuning does not change" | Your entire escalation design is confidence-gated. Tune the model for accuracy and you lose the gate. This is the single most important finding in this review. |
| **B4** | **256-token sliding window, tools pinned as KV sinks.** | `README.md`, `decode.py` `kv_window` | You cannot put retrieved email bodies into Needle. Needle plans and verifies; it never reads the corpus. |
| **B5** | **`run()` feeds raw tool output back as the next prompt.** `self._complete(json.dumps(results))` with no size bound, no timeout, no retry, no cancellation; exceptions become `{"error": str(exc)}` dicts. | `__init__.py` L139–160 | A tool returning one email body (~800 tokens) silently overruns the 256-token window and corrupts the next turn. In a voice app there is also no way to cancel a running turn. |

### 1.2 Smaller sharp edges

- `extract()` **constructs a new `Needle` on every call** (L186) → a full `needle_init` per extraction. Must be cached.
- `buffer_size=65536` is a fixed `ctypes` string buffer; no truncation detection.
- Telemetry fires on every `complete`/`run`/`extract` (`_track`). Set `NEEDLE_TELEMETRY=0` **and** `DO_NOT_TRACK=1`; assert at boot.
- `.cact` format is pinned to the engine version — an archive built by an older package will not load. Vendor the engine binary and pin the package.
- Tool retrieval is a **hard top-5**; an unselected tool is *unreachable*, not merely unlikely.
- Non-English: ~1.7× token inflation, and `finetuning.md` records **correct Spanish calls scoring confidence 0.0**. For mixed-language Indian corporate mail this will make the gate escalate everything unless handled.

### 1.3 What is genuinely excellent and should be kept verbatim

- **Grammar-constrained decoding from `Field` constraints.** `pattern`, `enum`, `ge/le`, `min_length` compile into the byte-level grammar. The model *cannot* emit an out-of-range value. This is free accuracy and the highest-leverage lever in the whole system.
- **`environments/_harness.py::run_tests(module, min_confidence=τ)`** — a frozen acceptance suite that can be scored *under the production gate*. Adopt this pattern wholesale as your release gate.
- **28 MB per session.** You can afford eight Needles where you cannot afford two Ollamas. The whole architecture below rests on this.
- **`[]` as the refusal contract** — off-topic input returns an empty call rather than hallucinating one.

---

## 2. Target architecture

```
                        ┌─────────────── Voice loop (independent asyncio task) ───────────────┐
                        │  VAD → STT → intent → [never awaits] → narration hooks → TTS        │
                        └────────────────────────────┬───────────────────────────────────────┘
                                                     │ events only
 ┌───────────────────────────────────────────────────▼──────────────────────────────────────┐
 │ ORCHESTRATOR (asyncio, owns the loop — replaces needle.run())                             │
 └───┬───────────────┬───────────────┬────────────────┬────────────────┬────────────────────┘
     │               │               │                │                │
 ┌───▼────┐    ┌─────▼─────┐   ┌─────▼──────┐   ┌─────▼──────┐   ┌─────▼──────┐
 │ N-ROUTE│    │ N-PLAN    │   │ RETRIEVAL  │   │ N-VERIFY   │   │ N-ACT      │
 │ base   │    │ tuned     │   │ FTS5+HNSW  │   │ base       │   │ tuned      │
 │ conf ✓ │    │ conf ✗    │   │ no model   │   │ conf ✓     │   │ conf ✗     │
 │ 28 MB  │    │ 28 MB     │   │            │   │ 28 MB      │   │ 28 MB      │
 └────────┘    └───────────┘   └────────────┘   └─────┬──────┘   └────────────┘
                                                       │
                                              ┌────────▼─────────┐
                                              │ GATE (calibrator)│  p(correct)
                                              └────────┬─────────┘
                                    p≥τ_hi ┌───────────┼───────────┐ p<τ_lo
                                           │           │           │
                                        ACT NOW   ACT + FLAG   ESCALATE
                                                                   │
                                             ┌─────────────────────▼──────────────────┐
                                             │ Ollama (3B/8B Q4, ±DFlash2) → Cloud     │
                                             └─────────────────────────────────────────┘
```

Five Needle roles, each in its **own OS process** (forced by B1/B2):

| Role | Weights | Tools | Confidence? | Procs | Job |
|---|---|---|---|---|---|
| `N-ROUTE` | **base** | 4 | ✅ calibrated | 1–2 | Mail question / notes question / action / small talk |
| `N-PLAN` | tuned `mailquery.cact` | 1 | ❌ None | 2 | NL → typed retrieval plan (sender, date range, folder, has_attachment, terms, top_k) |
| `N-EXTRACT` | tuned `records.cact` | 1 per type | ❌ None | 1–2 | Chunk → typed record (invoice, meeting, commitment, contact) |
| `N-VERIFY` | **base** | 1 | ✅ calibrated | 2 | Discriminative check of a candidate call against evidence → confidence₂ |
| `N-ACT` | tuned `actions.cact` | ≤5 | ❌ None | 1 | Obsidian write, draft reply, calendar, task |

Total resident: **8 workers × 28 MB ≈ 225 MB**. Compare one 8B Q4 Ollama model at ~5 GB.

### 2.1 The two-Needle redundancy — corrected

Your instinct (one Needle calls, a second checks) is right, and the runtime *forces* it. But two important corrections:

**(a) Do not run the same weights twice.** Identical weights on the same prompt produce correlated errors; the second look adds far less than voting theory suggests. Decorrelate three ways:
1. **Different weights** — generator tuned, verifier base.
2. **Different task shape** — the generator is *generative* (produce a call); the verifier is *discriminative* (given the query, the candidate call, and the retrieved evidence, does the call follow?). These are genuinely different problems.
3. **Different input view** — the verifier sees the *evidence*, which the generator never saw.

**(b) The verifier must be a base model.** It is the only place a calibrated `confidence` still exists after you fine-tune anything (B3). This is why `N-VERIFY` is base in the table above and why it is non-negotiable.

Caveat worth stating: the confidence head is calibrated on Cactus's tool-calling training mix. A hand-made `verdict(...)` tool is out of that distribution, so the raw number is *indicative*, not calibrated, for your task. You recalibrate it yourself — see §4.

---

## 3. The refactor, module by module

New package `needlepool/`, sitting beside `needle` — a wrapper, not a fork. Two small patches to `needle` itself are listed at the end.

### R1 — `worker.py` — one process, one Needle *(blocks everything else)*

A ~120-line process that owns exactly one `Needle` for its whole life.

- Protocol: newline-delimited JSON over `multiprocessing.connection` (named pipe on Windows) or stdin/stdout. Commands: `complete`, `reset`, `ping`, `stats`.
- Constructs `Needle(...)` **once** at boot with a role-specific `tool_index_path` built at install time, then never constructs another (avoids B1's re-`init` cost and B2's raise).
- **Never** calls `needle.run()` — the loop lives in the parent (R3).
- Pre-warms with a throwaway `complete("ping")` so the first real user turn isn't paying page-fault and first-touch cost.
- Emits `prefill_tps`, `decode_tps`, `peak_ram_mb` from the response envelope on every call — the app gets live telemetry for free.

### R2 — `pool.py` — supervisor

- Spawns/monitors workers per role from a declarative `roles.toml`.
- Per-request **deadline** (default 400 ms). On timeout: kill the worker and respawn. Killing is cheap — 28 MB and a warm engine cache.
- Backpressure: bounded queue per role; overflow escalates rather than queues (a voice app must never grow a backlog).
- Health: rolling p50/p95 latency and error rate per role, surfaced in the UI.
- Circuit breaker per role: three consecutive timeouts → route that role's traffic straight to the Ollama tier and raise a UI warning.

### R3 — `driver.py` — replace `needle.run()`

This is where B5 gets fixed. The parent owns the loop:

- **Result digestion (critical).** Never feed a raw tool result back. `digest(result) -> ≤40 tokens`: ids, counts, and the two or three fields the next step actually needs. Enforce with the shipped tokenizer (`needle/model/tokenizer.py`), assert, and fail loudly. Without this, B4 + B5 combine into silent truncation and wrong answers you cannot debug.
- **Post-decode semantic validation.** The grammar guarantees *shape*, not *meaning* — `2026-02-31` is grammatical. Re-validate every call against the Pydantic model (R5) plus business predicates: date range non-empty and not in the future, sender resolves to a known contact, folder exists.
- **Tool allowlist** per role, checked in the parent, not trusted from the model.
- **Idempotency keys** on every side-effecting tool (Obsidian write, draft send). Replays must be safe — a voice barge-in will cause them.
- **Cancellation.** Every job carries a `CancellationToken`; barge-in cancels it and the driver kills the in-flight worker call.
- **Audit record per step**: input hash, tools rendered, call emitted, confidence, latency, gate decision, tier used. Non-negotiable for anything that touches business process.

### R4 — `gate.py` — where the 90%+ actually comes from

Six signals combined into one probability:

| Signal | Source | Cost |
|---|---|---|
| s₁ | `N-ROUTE` calibrated confidence (base only) | free |
| s₂ | `N-VERIFY` verdict + its confidence | ~70 ms |
| s₃ | Schema + business-predicate validation pass/fail | ~1 ms |
| s₄ | Retrieval agreement — did the plan return >0 hits, and does the top hit's metadata match the plan's filters? | free |
| s₅ | Self-consistency — run `N-PLAN` twice (paraphrased or temp>0); agreement is a strong signal | ~120 ms |
| s₆ | Out-of-distribution flags — language ≠ English, query length > budget, unknown entity | ~2 ms |

Combine with a **logistic regression or isotonic calibrator fitted on 300–600 labelled examples from your own mail**. Output `p(correct)`. Two thresholds:

- `p ≥ τ_hi` → **act**, narrate confidently.
- `τ_lo ≤ p < τ_hi` → **act but say so** ("I think you mean the Chennai lease thread — checking") *or* cheap local verify.
- `p < τ_lo` → **escalate** to Ollama, then cloud.

Wrap with **split-conformal prediction** on a held-out calibration set. That gives a *guaranteed* error rate on the auto-act band at a chosen α — which is what "without compromising accuracy" means in a form you can put in front of a business stakeholder, rather than a hope.

Tune τ_hi to hit your precision target and read the escalation rate off the curve; do not pick thresholds by feel.

### R5 — `contracts.py` — one schema, four consumers

One Pydantic model per business object is the single source of truth, generating:
1. the Needle tool schema (via `pydantic_schema`),
2. the SQLite column types + validators,
3. the fine-tuning JSONL `tools` block,
4. the **voice narration template** (§R7).

Push everything possible into `needle.Field` so it compiles into the decode grammar. The `data_capture` environment is the reference style — copy it:

```python
class MailQuery(BaseModel):
    """Find emails matching what the user described."""
    terms:     Annotated[str, Field(min_length=1, max_length=120)]
    sender:    Optional[Annotated[str, Field(max_length=60)]] = None
    folder:    Optional[Literal["inbox","sent","archive","finance","legal","projects"]] = None
    after:     Optional[Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]] = None
    before:    Optional[Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]] = None
    has_attachment: Optional[bool] = None
    top_k:     Annotated[int, Field(ge=1, le=50)] = 10
```

Every closed set becomes a `Literal`, every date a `pattern`, every number bounded. The model then *cannot* produce an invalid plan — a whole class of errors is deleted rather than detected.

### R6 — `budget.py` — window discipline

B4 is the constraint that silently degrades quality if unmanaged.

- Hard build-time assertion: `system + rendered tools + query ≤ 224 tokens` (32 reserved). Measured with the shipped tokenizer. **Fail CI** when a schema grows past budget.
- Chunk any document input to ≤180 tokens before `N-EXTRACT`.
- Keep every role at **≤5 tools** so retrieval never engages and the grammar is always the full set. Above 5, an unselected tool is unreachable — split the role into two workers instead.
- Language detector in front: non-English → skip Needle, go straight to the Ollama tier (because of the 1.7× inflation *and* the confidence-0.0 finding).

### R7 — `voice/` — the decoupling

Your requirement — "the voice agent must not get locked in the loop" — is an architecture rule, not a feature:

- The voice agent is a **separate asyncio task with its own state machine**. It *subscribes* to job events. It never `await`s a job future.
- **Barge-in**: VAD interrupts TTS within ~150 ms and cancels the in-flight job (R3 cancellation).
- **Narration hooks** on job state transitions:
  - `accepted` → pre-rendered, **cached TTS audio** ("Let me look through your mail") — zero synthesis latency on the acknowledgement.
  - `retrieved(n=12)` → templated from structure: *"Twelve from Ramesh between the second and the twenty-eighth of March; three have attachments."*
  - `answered` → **templated summary of the structured result**, not the prose. This is exactly your "tell the user what it generated, don't read it out" requirement, and because Needle returns typed JSON it is deterministic, instant, and needs no model at all.
  - `read_out` → only on explicit request; streams the Ollama prose to TTS sentence by sentence.
- Long jobs get a "still working" beat every ~6 s, drawn from a rotating template pool.

The important consequence: **perceived latency is ~700 ms regardless of which tier answers**, because the acknowledgement and the progress narration are template-driven and never wait on a model.

### R8 — privacy and packaging

- Assert at boot: `NEEDLE_TELEMETRY=0`, `DO_NOT_TRACK=1`, `HF_HUB_OFFLINE=1`.
- Vendor the engine binary into the app data folder; pin `NEEDLE_LIB_PATH` — never let it hit the network at runtime.
- Pin `cactus-needle==2.0.8` exactly; add a CI test that every `.cact` in the app loads under the pinned engine (`.cact` is version-tied).
- Mail content never leaves the machine unless the cloud tier is explicitly enabled, and then only after a redaction pass, per-escalation.
- Model/tool paths as you already specified: Ollama keeps its own store, Needle keeps its own cache, Whisper/Piper into your data folder with an override path.

### R9 — `llm/` — the Ollama tier and DFlash

Keep the heavy tier behind a narrow interface (`generate(prompt, max_tokens, stream) -> AsyncIterator[str]`) so the backend is a config swap.

On **DFlash** — it is real and worth trying, with caveats:
- [z-lab/dflash](https://github.com/z-lab/dflash) — MIT, ICML 2026, block-diffusion speculative decoding. Supported backends: vLLM, SGLang, Transformers, MLX. DFlash 2 adds llama.cpp and Ollama and reports **2.7–3.4×** on Qwen3.8-27B, 3.1–4.6× on Muse Glimmer.
- **But**: (i) gains are model-specific — a DFlash draft must exist for your exact target model; (ii) speculative decoding pays off most when decode is *memory-bandwidth* bound, i.e. on GPU — on CPU, decode is closer to compute-bound and the realised gain is materially smaller; (iii) the Ollama path is new.
- **Plan: benchmark, don't assume.** Budget **1.6–2.5×** on a laptop GPU and **1.2–1.6×** CPU-only, and treat anything above that as upside. Ship without it; enable behind a flag.

### R10 — fine-tuning pipeline

The docs are unusually candid here, and the guidance matters:

- **Epochs, not data, is the usual first mistake.** 200 examples at batch 16 × 3 epochs = 39 steps, which barely moves a rank-16 adapter. Use **10–30 epochs** for a few-hundred-example set.
- **Tool selection moves with hundreds; argument grounding needs thousands.** Correct tool + wrong values = dataset too small or too uniform, not mislabelled.
- `--lora-rank 32` for grounding-heavy roles (`N-EXTRACT`, `N-PLAN`); 16 is fine for `N-ROUTE`/`N-ACT`.
- **Include ~1-in-8 off-topic examples with `"answers": []`.** Without them the tuned model calls a tool on everything — which destroys the refusal contract you are relying on.
- Always write the `reasoning` line. It teaches grounding, not just selection.

**The key trick — tune on your own distribution.** Mine seed data *from the user's actual PST* overnight with the Ollama tier: sample real threads, have the 8B model propose (query, plan) and (chunk, record) pairs, human-review 200 of them, then `needle generate-data --augment` to 3–5k. On-distribution data is worth far more than more parameters, and this is where the accuracy numbers in §5 come from.

**Release gate:** a frozen acceptance suite per role, in the `_harness.py` shape, scored **under the production confidence gate** (`run_tests(module, min_confidence=τ)`). No `.cact` ships without passing it.

### Two small patches to `needle` itself

1. **Cache `extract()`** — memoise `Needle` by schema fingerprint instead of constructing one per call (`__init__.py` L186). Saves a full `needle_init` per extraction.
2. **Detect buffer truncation** — check whether `needle_complete` filled the buffer and raise rather than silently returning a truncated envelope.

Both are ~10 lines and worth upstreaming.

---

## 4. Ingestion and index (the part Needle does not touch)

| Concern | Choice | Notes |
|---|---|---|
| PST reader | `pypff` (libpff) primary | Reads `.pst` directly, no Outlook required, fast. Windows wheels are the risk — validate in week 1. |
| Fallback | Outlook COM (`win32com`) / Redemption | Needed for OST and encrypted stores; requires Outlook installed; ~50–200 msg/s. |
| Second fallback | `readpst` (libpst) → `.eml` | Slow but bulletproof. |
| Text index | SQLite **FTS5** | 5–30 ms over ~200k messages. Ships with Python. |
| Vector index | `hnswlib` + `bge-small-en` ONNX (CPU) | ~2–5 ms/chunk to embed; 5–25 ms search over 500k chunks. |
| Rerank (optional) | MiniLM-L6 cross-encoder ONNX | 4–8 ms/pair; 20 candidates ≈ 100 ms. Enable only above a candidate-count threshold. |
| Incremental sync | per-message `entry_id` + `change_key` ledger | Nightly via Windows Task Scheduler or in-app APScheduler; delta only. |
| Obsidian | `watchdog` on the vault, chunk on headings | Same index, `source=vault`. Wikilink resolution is a lookup, not a model job. |

Needle's role here is **planning and verifying the retrieval**, never reading the corpus (B4).

---

## 5. Estimated accuracy

These are estimates, anchored on the model card's claim of parity with FunctionGemma-270M / LFM2.5-230M and on published small-model tool-calling behaviour. **The only numbers that matter are from your own frozen eval suite on your own mail** — §7 says how to get them in week 1.

| Stage | Base weights | Tuned | Auto-act precision (gated) | Escalation rate |
|---|---|---|---|---|
| Intent routing (6–10 intents) | 87–93% | 95–97% *(600–1,200 ex.)* | ≥99% | 6–12% |
| Query plan — **all slots exact** | 68–80% | 87–93% *(3–5k ex.)* | 97–99% | 18–30% → 10–18% |
| Query plan — per-slot (sender / date / folder) | 85–92% | 94–97% | — | — |
| Record extraction — field level | 75–85% | 90–95% *(2–4k ex.)* | 98–99% | 20–30% |
| Record extraction — full-record exact | 60–75% | 80–88% | 96–98% | — |
| Action calling (Obsidian / draft / task) | 85–92% | 94–97% *(1–2k ex.)* | ≥99.5% *(2-of-2 + validation)* | 8–15% |
| **End-to-end answer correctness, Needle tier alone** | ~72–80% | ~88–92% | — | — |
| **End-to-end, with guard tier resolving escalations at ~94%** | — | — | — | **95–97%** |

**How the >90% is actually earned**, in order of contribution:

1. **Grammar-constrained schemas (R5)** — deletes whole error classes rather than detecting them. Biggest single win, costs nothing at runtime.
2. **The gate (R4)** — converts errors into escalations. Precision on *acted-on* decisions is what a business process cares about; recall is the guard model's job.
3. **On-distribution fine-tuning (R10)** — +10–18 points on the grounding-heavy roles.
4. **Discriminative second Needle** — worth roughly 3–6 points of *precision* when properly decorrelated; worth close to zero if you run the same weights twice.

**Honest risk to the target:** if the mail corpus is materially non-English or code-mixed, the base confidence head is unreliable (the docs record correct Spanish calls at confidence 0.0) and the gate will escalate almost everything. Measure the language mix in week 1 before committing to these numbers.

---

## 6. Estimated throughput and end-to-end latency

### 6.1 Per-tier rates (laptop: 8-core x86, 32 GB, optional 8 GB GPU)

| Tier | Prefill tps | Decode tps | RAM | Basis |
|---|---|---|---|---|
| Needle 2, warm, tools pinned as KV sinks | 6,000–12,000 | 800–1,800 | 28 MB/worker | Card: 500 tps on Pi 5, 300–700 on budget phones; `apis.md` sample shows 4,300 prefill / 850 decode |
| Embedding (bge-small ONNX) | — | ~2–5 ms/chunk | 150 MB | |
| Cross-encoder rerank | — | 4–8 ms/pair | 90 MB | |
| Ollama 3B Q4 — CPU | 120–300 | 14–25 | 2.5 GB | |
| Ollama 8B Q4 — CPU | 60–150 | 6–12 | 5 GB | Too slow to be a default |
| Ollama 8B Q4 — GPU 8 GB | 1,500–3,000 | 35–60 | 5.5 GB | |
| — with DFlash2 (if a draft exists) | same | 70–150 | +0.5 GB | 2.7–3.4× claimed; budget 1.6–2.5× realised |
| Cloud frontier | — | 60–120 | — | +250–600 ms RTT |

Because tools are **pinned as KV sinks**, a warm Needle worker pays the tool prefill *once at boot*, not per turn. Steady-state prefill is just the query (~25 tokens ≈ 3 ms). This is why the Needle tier is ~60 ms per call rather than ~150 ms.

### 6.2 End-to-end by query class

| Class | Example | Path | Time to answer | Time to **first audio** |
|---|---|---|---|---|
| **A — structured lookup** (~45%) | "When did Ramesh send the lease draft?" | route 60 + plan 120 + retrieval 80 + verify 70 + template 5 | **≈0.34 s** | ~0.6 s |
| **B — single-doc extraction** (~20%) | "What's the amount on the Acme invoice?" | A + chunk 20 + extract 130 + verify 70 | **≈0.56 s** | ~0.8 s |
| **C — synthesis over 5–10 mails** (~28%) | "Summarise the Chennai lease negotiation" | route 60 + plan 120 + retrieval 150 + rerank 100 + Ollama 8B GPU (3k prefill 1.36 s + 300 tok decode) | **8.5 s**, or **5.1 s** with DFlash2 | ~1.6 s (stream to TTS on first sentence) |
| **D — escalated to cloud** (~7%) | Ambiguous / multi-hop / non-English | C + 0.4 s RTT + 400 tok @ 90 tps | **≈5.5 s** | ~1.8 s |

**Blended:** time to answer **≈2.1 s**; time to first audio **≈0.7 s across all classes**, because the acknowledgement and progress narration never wait on a model (R7).

**End-to-end effective tps** (output tokens ÷ total wall time, *including* retrieval, gate, and validation — not just decode):

| Class | Effective end-to-end tps |
|---|---|
| A | ~175 |
| B | ~140 |
| C (GPU + DFlash2) | ~59 |
| D | ~73 |
| **Blended** | **~95–120** |

The headline: **73% of turns (A+B) never touch Ollama at all** and complete in under 0.6 s. That is the entire value of the Needle tier, and it is why the escalation rate — driven by the gate — is the number to optimise, not raw model accuracy.

### 6.3 Design rule that falls out of the numbers

On a **CPU-only** machine, an 8B model at 6–12 tps makes class C unusable (300 tokens ≈ 30 s). Therefore:
- CPU-only profile → synthesis model is 3B Q4, answers capped at ~120 tokens, and prefer **extractive** answers (quote the email) over generative ones.
- GPU profile → 8B Q4 with DFlash2 behind a flag.
- Detect at install (you already planned hardware detection) and set the profile; expose it in settings.

---

## 7. Phasing

| Phase | Weeks | Deliverable | Exit criterion |
|---|---|---|---|
| **P0 — Measure** | 1–2 | Frozen eval suite: 300 real queries over the actual PST, labelled. Benchmark real Needle tps on the target laptop. Validate `pypff` on Windows. Measure corpus language mix. | Real numbers replace every estimate in §5–6. **Do not skip this.** |
| **P1 — Foundation** | 3–4 | `worker.py`, `pool.py`, `driver.py`, `contracts.py`, `budget.py`. Base weights only. Class A queries working end to end. | Class A ≤400 ms p95; zero global-state faults under 10 concurrent turns |
| **P2 — Accuracy** | 5–7 | Data mining from PST, `N-PLAN` and `N-EXTRACT` tuned `.cact`, gate v1 with fitted calibrator | Auto-act precision ≥97% at ≤25% escalation on the frozen suite |
| **P3 — Voice** | 8–9 | Decoupled voice task, barge-in, cancellation, narration templates | Time to first audio ≤800 ms p95; barge-in ≤200 ms |
| **P4 — Heavy tier** | 10–11 | Ollama interface, DFlash2 benchmark, Obsidian vault indexing | Class C ≤6 s p95 on the GPU profile |
| **P5 — Harden** | 12 | Conformal calibration, audit log, installer, offline assertions | Conformal guarantee at α=0.02 on auto-act band; clean offline boot |

---

## 8. Risk register

| Risk | Severity | Mitigation |
|---|---|---|
| **Fine-tuning removes the calibrated confidence head (B3)** | **High** — breaks the core design | Base `N-VERIFY` process + own calibrator (R4). Budget the work; it is not optional. |
| Non-English / code-mixed mail breaks the gate (confidence 0.0 on correct calls) | **High** | Measure in P0. Language detector routes non-English straight to Ollama. |
| `pypff` Windows build fails | Medium | Validate in week 1; Outlook COM and `readpst` fallbacks specified |
| Two-Needle errors correlate | Medium | Decorrelate by weights + task shape + input view (§2.1); measure the lift, don't assume it |
| 256-token window silently truncates | Medium | `digest()` + build-time budget assertions + CI failure (R3, R6) |
| No DFlash draft for the chosen Ollama model | Low | Ship without it; flag-gated upside only |
| `.cact` breaks on engine upgrade | Low | Pin `cactus-needle==2.0.8`, vendor the binary, CI load-test every archive |
| Needle worker hangs mid-turn | Low | 400 ms deadline → kill + respawn; 28 MB makes this cheap |

---

## 9. The three decisions that matter most

1. **Run one OS process per weight set, and make the verifier a base model.** Not a preference — the runtime forces the first and the confidence head forces the second.
2. **Put every constraint you can into `needle.Field`.** Grammar-constrained decoding is the cheapest accuracy in the system, and it works on base weights before you tune anything.
3. **Spend week 1 measuring, not building.** Every number in §5 and §6 is an estimate with a stated basis; your PST, your laptop, and your language mix will move them, and the phasing depends on knowing by how much.

---

## Sources

- [github.com/cactus-compute/needle](https://github.com/cactus-compute/needle) — source, read at v2.0.8 (`needle/__init__.py`, `agent/tools.py`, `environments/_harness.py`, `doc/apis.md`, `doc/finetuning.md`, `doc/environments.md`)
- [huggingface.co/Cactus-Compute/needle2](https://huggingface.co/Cactus-Compute/needle2) — model card: 45M params, 14 MB binary, 28 MB session, CQ2-bit, tps by device
- [arXiv:2607.18363](https://arxiv.org/abs/2607.18363) — *A Controlled Study of Attention-Only Transformers* (Simple Attention Networks)
- [github.com/z-lab/dflash](https://github.com/z-lab/dflash) — DFlash, MIT, ICML 2026
- [inco.ai/blog/dflash2](https://inco.ai/blog/dflash2/) — DFlash 2 speedups and backend coverage
- [docs.vllm.ai — speculators/dflash](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/)
