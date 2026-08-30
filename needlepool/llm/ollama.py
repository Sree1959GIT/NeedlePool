"""Ollama backend, with an optional DFlash2 speculative-decoding config.

On DFlash: it is real (MIT, z-lab/dflash; DFlash 2 adds llama.cpp and Ollama)
and reports 2.7-3.4x on its target models. Three caveats decide how we use it:

  * gains are model-specific -- a draft must exist for your exact target;
  * speculative decoding pays off most when decode is memory-bandwidth bound,
    i.e. on GPU. On CPU the realised gain is materially smaller;
  * the Ollama path is new.

So it is behind a flag, off by default, and `benchmark()` measures the real
number on the real machine instead of trusting the headline.
"""

from __future__ import annotations

import json
import time
from typing import AsyncIterator

from .base import GuardReply


class OllamaGuard:
    name = "ollama"

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434",
                 *, dflash: bool = False, num_ctx: int = 8192, timeout_s: float = 300.0,
                 keep_alive: str = "30m"):
        self.model = model
        self.url = url.rstrip("/")
        self.dflash = dflash
        self.num_ctx = num_ctx
        self.timeout_s = timeout_s
        self.keep_alive = keep_alive

    # ------------------------------------------------------------- transport

    def _client(self):
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "the Ollama tier needs httpx: pip install 'needlepool[ollama]'") from exc
        return httpx.AsyncClient(base_url=self.url, timeout=self.timeout_s)

    def _options(self, max_tokens: int, temperature: float) -> dict:
        options = {"num_predict": max_tokens, "temperature": temperature,
                   "num_ctx": self.num_ctx}
        if self.dflash:
            # Ollama passes unknown options through to the runner; a build
            # without DFlash ignores these rather than failing.
            options.update({"draft_model": f"{self.model}-dflash", "num_draft": 8,
                            "speculative": True})
        return options

    async def available(self) -> bool:
        try:
            async with self._client() as client:
                resp = await client.get("/api/tags", timeout=5.0)
                if resp.status_code != 200:
                    return False
                names = {m.get("name", "") for m in resp.json().get("models", [])}
                return any(n == self.model or n.startswith(self.model.split(":")[0])
                           for n in names)
        except Exception:
            return False

    async def models(self) -> list[str]:
        async with self._client() as client:
            resp = await client.get("/api/tags", timeout=10.0)
            resp.raise_for_status()
            return sorted(m.get("name", "") for m in resp.json().get("models", []))

    async def warm(self) -> bool:
        """Load the model into memory so the first real answer isn't paying
        for the load. Worth doing at app start on the GPU profile."""
        try:
            async with self._client() as client:
                await client.post("/api/generate", json={
                    "model": self.model, "prompt": "", "keep_alive": self.keep_alive},
                    timeout=120.0)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------- generation

    async def stream(self, prompt: str, *, system: str = "", max_tokens: int = 400,
                     temperature: float = 0.2) -> AsyncIterator[str]:
        payload = {
            "model": self.model, "prompt": prompt, "system": system, "stream": True,
            "keep_alive": self.keep_alive, "options": self._options(max_tokens, temperature),
        }
        async with self._client() as client:
            async with client.stream("POST", "/api/generate", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except ValueError:
                        continue
                    piece = chunk.get("response")
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        break

    async def generate(self, prompt: str, *, system: str = "", max_tokens: int = 400,
                       temperature: float = 0.2) -> GuardReply:
        started = time.perf_counter()
        first = 0.0
        parts: list[str] = []
        async for piece in self.stream(prompt, system=system, max_tokens=max_tokens,
                                       temperature=temperature):
            if not parts:
                first = (time.perf_counter() - started) * 1000
            parts.append(piece)
        total = (time.perf_counter() - started) * 1000
        text = "".join(parts)
        return GuardReply(
            text=text, model=self.model,
            prompt_tokens=len(prompt) // 4,
            completion_tokens=max(1, len(text) // 4),
            first_token_ms=round(first, 1), total_ms=round(total, 1),
            meta={"dflash": self.dflash},
        )

    # ------------------------------------------------------------- benchmark

    async def benchmark(self, *, tokens: int = 200, runs: int = 3) -> dict:
        """Measure this machine, rather than trusting a published speedup.

        Returns decode tps with and without the DFlash options, so the flag is
        a decision with evidence behind it.
        """
        prompt = ("Write a plain, factual paragraph about scheduling a meeting. "
                  "Do not use lists.")
        out: dict[str, float | str] = {"model": self.model}
        for label, flag in (("baseline", False), ("dflash", True)):
            was, self.dflash = self.dflash, flag
            best = 0.0
            try:
                for _ in range(runs):
                    reply = await self.generate(prompt, max_tokens=tokens, temperature=0.7)
                    best = max(best, reply.decode_tps)
            except Exception as exc:
                out[f"{label}_error"] = str(exc)
            finally:
                self.dflash = was
            out[f"{label}_decode_tps"] = round(best, 1)
        base = float(out.get("baseline_decode_tps") or 0)
        spec = float(out.get("dflash_decode_tps") or 0)
        out["speedup"] = round(spec / base, 2) if base else 0.0
        out["verdict"] = (
            "enable dflash" if base and spec / base >= 1.3
            else "keep dflash off; no measurable gain on this machine")
        return out
