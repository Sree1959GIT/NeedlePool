"""Speech in and speech out, behind two small protocols.

Adapters are deliberately thin. Whichever engine the user installs -- Whisper
for STT, Piper or Windows SAPI for TTS, or a hosted speech-to-speech model --
the agent above only ever sees `SpeechIn` and `SpeechOut`, so swapping one is
a config change.

Two things matter more than which engine is used:

  * `speak()` must be interruptible. Barge-in is the difference between a
    voice agent and a voice announcement.
  * short, frequent lines (the acknowledgement, the heartbeat) should come
    from `PhraseCache`, so they play instantly with no synthesis at all.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Protocol, runtime_checkable


@runtime_checkable
class SpeechIn(Protocol):
    """Microphone -> text, with voice-activity detection for barge-in."""

    async def listen(self) -> AsyncIterator[str]: ...
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    @property
    def speaking_detected(self) -> bool: ...


@runtime_checkable
class SpeechOut(Protocol):
    async def speak(self, text: str) -> None: ...
    async def speak_stream(self, chunks: AsyncIterator[str]) -> None: ...
    async def stop(self) -> None: ...
    @property
    def busy(self) -> bool: ...


# --------------------------------------------------------------------------
# Nulls -- the app runs, and is testable, with no audio stack installed.
# --------------------------------------------------------------------------


class NullSpeechIn:
    def __init__(self, script: list[str] | None = None, gap_s: float = 0.05):
        self.script = list(script or [])
        self.gap_s = gap_s
        self._speaking = False

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    @property
    def speaking_detected(self) -> bool:
        return self._speaking

    async def listen(self) -> AsyncIterator[str]:
        for line in self.script:
            await asyncio.sleep(self.gap_s)
            self._speaking = True
            yield line
            self._speaking = False


class NullSpeechOut:
    """Records what would have been said. Used by tests and by the text UI."""

    def __init__(self) -> None:
        self.said: list[str] = []
        self._busy = False
        self._stop = asyncio.Event()

    @property
    def busy(self) -> bool:
        return self._busy

    async def speak(self, text: str) -> None:
        self._busy, self._stop = True, asyncio.Event()
        try:
            self.said.append(text)
            await asyncio.sleep(min(0.01, len(text) / 8000))
        finally:
            self._busy = False

    async def speak_stream(self, chunks: AsyncIterator[str]) -> None:
        buffer = ""
        async for chunk in chunks:
            if self._stop.is_set():
                break
            buffer += chunk
            while any(p in buffer for p in ".!?\n"):
                idx = min(buffer.find(p) for p in ".!?\n" if p in buffer)
                sentence, buffer = buffer[: idx + 1].strip(), buffer[idx + 1:]
                if sentence:
                    await self.speak(sentence)
        if buffer.strip():
            await self.speak(buffer.strip())

    async def stop(self) -> None:
        self._stop.set()
        self._busy = False


# --------------------------------------------------------------------------
# Real adapters
# --------------------------------------------------------------------------


@dataclass
class WhisperSTT:
    """faster-whisper. `model_dir` points at an existing cache when the user
    already has one, so nothing is downloaded twice."""

    model_size: str = "base.en"
    model_dir: str | None = None
    device: str = "auto"
    vad: bool = True
    _model: object = field(default=None, repr=False)
    _speaking: bool = field(default=False, repr=False)

    def load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "STT needs faster-whisper: pip install 'needlepool[voice]'") from exc
            self._model = WhisperModel(self.model_size, device=self.device,
                                       download_root=self.model_dir,
                                       compute_type="int8")
        return self._model

    @property
    def speaking_detected(self) -> bool:
        return self._speaking

    async def start(self) -> None:
        await asyncio.to_thread(self.load)

    async def stop(self) -> None:
        return None

    def transcribe_file(self, path: str) -> str:
        model = self.load()
        segments, _ = model.transcribe(path, vad_filter=self.vad)
        return " ".join(s.text.strip() for s in segments).strip()

    async def listen(self) -> AsyncIterator[str]:  # pragma: no cover - needs a mic
        """Continuous microphone capture with VAD-delimited utterances."""
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "microphone capture needs sounddevice: pip install 'needlepool[voice]'") from exc

        model = self.load()
        rate, block, silence_needed = 16000, 1600, 12
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def callback(indata, frames, time_info, status):
            loop.call_soon_threadsafe(queue.put_nowait, indata.copy())

        with sd.InputStream(samplerate=rate, channels=1, blocksize=block,
                            dtype="float32", callback=callback):
            buffer: list = []
            quiet = 0
            while True:
                chunk = await queue.get()
                level = float(np.abs(chunk).mean())
                loud = level > 0.008
                self._speaking = loud
                if loud:
                    buffer.append(chunk)
                    quiet = 0
                elif buffer:
                    quiet += 1
                    buffer.append(chunk)
                    if quiet >= silence_needed:
                        audio = np.concatenate(buffer).flatten()
                        buffer, quiet = [], 0
                        segments, _ = await asyncio.to_thread(
                            model.transcribe, audio, vad_filter=self.vad)
                        text = " ".join(s.text.strip() for s in segments).strip()
                        if text:
                            yield text


@dataclass
class PiperTTS:
    """Piper: small, fast, fully local, and interruptible."""

    voice: str = "en_GB-alba-medium"
    model_dir: str | None = None
    cache: "PhraseCache | None" = None
    _proc: object = field(default=None, repr=False)
    _busy: bool = field(default=False, repr=False)

    @property
    def busy(self) -> bool:
        return self._busy

    async def speak(self, text: str) -> None:  # pragma: no cover - needs audio
        if not text.strip():
            return
        if self.cache is not None:
            cached = self.cache.get(text)
            if cached is not None:
                await self._play(cached)
                return
        self._busy = True
        try:
            args = ["piper", "--model", self.voice, "--output_raw"]
            if self.model_dir:
                args += ["--data-dir", self.model_dir]
            self._proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
            audio, _ = await self._proc.communicate(text.encode("utf-8"))
            if self.cache is not None:
                self.cache.put(text, audio)
            await self._play(audio)
        finally:
            self._busy, self._proc = False, None

    async def speak_stream(self, chunks: AsyncIterator[str]) -> None:  # pragma: no cover
        buffer = ""
        async for chunk in chunks:
            buffer += chunk
            while any(p in buffer for p in ".!?\n"):
                idx = min(buffer.find(p) for p in ".!?\n" if p in buffer)
                sentence, buffer = buffer[: idx + 1].strip(), buffer[idx + 1:]
                if sentence:
                    await self.speak(sentence)
        if buffer.strip():
            await self.speak(buffer.strip())

    async def stop(self) -> None:
        proc = self._proc
        if proc is not None and getattr(proc, "returncode", 0) is None:
            proc.kill()
        self._busy = False

    async def _play(self, audio: bytes) -> None:  # pragma: no cover
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError:
            return
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        sd.play(samples, 22050)
        while sd.get_stream().active:
            if not self._busy:
                sd.stop()
                return
            await asyncio.sleep(0.02)


@dataclass
class SapiTTS:
    """Windows-native speech. Zero downloads, which matters for the installer."""

    voice: str | None = None
    _busy: bool = field(default=False, repr=False)

    @property
    def busy(self) -> bool:
        return self._busy

    async def speak(self, text: str) -> None:  # pragma: no cover - Windows only
        if not text.strip():
            return
        self._busy = True
        try:
            await asyncio.to_thread(self._say, text)
        finally:
            self._busy = False

    def _say(self, text: str) -> None:  # pragma: no cover
        import win32com.client  # type: ignore

        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        if self.voice:
            for v in speaker.GetVoices():
                if self.voice.lower() in v.GetDescription().lower():
                    speaker.Voice = v
                    break
        speaker.Speak(text, 1)          # 1 = SVSFlagsAsync

    async def speak_stream(self, chunks: AsyncIterator[str]) -> None:  # pragma: no cover
        buffer = ""
        async for chunk in chunks:
            buffer += chunk
            if any(p in buffer for p in ".!?\n"):
                await self.speak(buffer)
                buffer = ""
        if buffer.strip():
            await self.speak(buffer)

    async def stop(self) -> None:
        self._busy = False


class PhraseCache:
    """Pre-rendered audio for the lines the agent says constantly.

    Warming this at install time is why the acknowledgement is instant: the
    agent is not synthesising "Let me look through your mail", it is playing a
    file.
    """

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, text: str) -> Path:
        key = hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()[:16]
        return self.dir / f"{key}.raw"

    def get(self, text: str) -> bytes | None:
        p = self._path(text)
        return p.read_bytes() if p.exists() else None

    def put(self, text: str, audio: bytes) -> None:
        self._path(text).write_bytes(audio)

    async def warm(self, tts: SpeechOut, phrases) -> int:
        n = 0
        for phrase in phrases:
            if self.get(phrase) is None:
                await tts.speak(phrase)
                n += 1
        return n
