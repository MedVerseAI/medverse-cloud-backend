"""Concrete TTS providers: Local Kokoro ONNX, Deepgram Aura-2, ElevenLabs Flash, and Mock."""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.config import Settings
from app.voice.protocol import DEFAULT_CHUNK_BYTES, SAMPLE_RATE
from app.voice.tts_base import (
    BaseTTSProvider,
    PcmFrameAligner,
    float32_to_pcm16le,
    iter_pcm_chunks,
    validate_chunk_bytes,
)


class KokoroLocalTTSProvider(BaseTTSProvider):
    """Real neural local TTS using Kokoro v1.0 ONNX (native 24 kHz, runs offline on CPU).

    All ONNX inference runs inside worker threads via ``asyncio.to_thread`` so the
    FastAPI event loop stays responsive for WebSocket barge-in (``tts_cancel``) frames.
    """

    provider_name = "kokoro"

    def __init__(
        self,
        model_path: Path | str,
        voices_path: Path | str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        lang: str = "en-us",
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        num_threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.voices_path = Path(voices_path)
        self.voice = voice
        self.speed = speed
        self.lang = lang
        self.chunk_bytes = validate_chunk_bytes(chunk_bytes)
        self.num_threads = num_threads or max(1, min(os.cpu_count() or 2, 4))
        self._kokoro: Any = None
        self._load_lock = asyncio.Lock()

    def _load_sync(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Kokoro ONNX model not found at {self.model_path}. "
                "Download kokoro-v1.0.onnx into TTS_MODEL_DIR or set TTS_PROVIDER=mock."
            )
        if not self.voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro voices file not found at {self.voices_path}. "
                "Download voices-v1.0.bin into TTS_MODEL_DIR."
            )

        import onnxruntime as rt
        from kokoro_onnx import Kokoro

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = rt.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._kokoro = Kokoro.from_session(session, str(self.voices_path))
        return self._kokoro

    async def warmup(self) -> None:
        """Load ONNX weights and run a tiny synthesis pass so the first request is warm."""
        async with self._load_lock:
            kokoro = await asyncio.to_thread(self._load_sync)
            await asyncio.to_thread(
                kokoro.create,
                "Ready.",
                voice=self.voice,
                speed=self.speed,
                lang=self.lang,
            )

    async def _ensure_loaded(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro
        async with self._load_lock:
            return await asyncio.to_thread(self._load_sync)

    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        if not text.strip() or cancel_event.is_set():
            return

        kokoro = await self._ensure_loaded()
        if cancel_event.is_set():
            return

        # Prepare phoneme batches off the event loop; yield after each batch for responsive cancel.
        voice_style, _, batches = await asyncio.to_thread(
            kokoro._prepare,
            text,
            self.voice,
            self.speed,
            self.lang,
            False,
            0.22,
            0.08,
        )

        for phonemes, pause in batches:
            if cancel_event.is_set():
                return
            audio_f32, _ = await asyncio.to_thread(
                kokoro._create_batch,
                phonemes,
                voice_style,
                self.speed,
                True,
                pause,
            )
            if cancel_event.is_set():
                return

            pcm_bytes = float32_to_pcm16le(audio_f32, src_rate=SAMPLE_RATE)
            for frame in iter_pcm_chunks(pcm_bytes, self.chunk_bytes):
                if cancel_event.is_set():
                    return
                yield frame
                # Cooperative yield so incoming tts_cancel frames are processed immediately.
                await asyncio.sleep(0)


class DeepgramAura2Provider(BaseTTSProvider):
    """Cloud streaming TTS adapter for Deepgram Aura-2 (native ``linear16`` @ 24 kHz)."""

    provider_name = "deepgram"

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "aura-2-thalia-en",
        base_url: str = "https://api.deepgram.com/v1/speak",
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is required when TTS_PROVIDER=deepgram")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.chunk_bytes = validate_chunk_bytes(chunk_bytes)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0))

    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        if not text.strip() or cancel_event.is_set():
            return

        params = {
            "model": self.model,
            "encoding": "linear16",
            "sample_rate": str(SAMPLE_RATE),
            "container": "none",
        }
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json",
        }
        aligner = PcmFrameAligner(self.chunk_bytes)

        async with self._client.stream(
            "POST",
            self.base_url,
            params=params,
            headers=headers,
            json={"text": text},
        ) as response:
            response.raise_for_status()
            async for raw_chunk in response.aiter_bytes():
                if cancel_event.is_set():
                    return
                for frame in aligner.feed(raw_chunk):
                    if cancel_event.is_set():
                        return
                    yield frame

        if not cancel_event.is_set():
            tail = aligner.flush()
            if tail:
                yield tail

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class ElevenLabsFlashProvider(BaseTTSProvider):
    """Cloud streaming TTS adapter for ElevenLabs Flash v2.5 (native ``pcm_24000``)."""

    provider_name = "elevenlabs"

    def __init__(
        self,
        api_key: str,
        *,
        voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        model_id: str = "eleven_flash_v2_5",
        base_url: str = "https://api.elevenlabs.io/v1/text-to-speech",
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is required when TTS_PROVIDER=elevenlabs")
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.chunk_bytes = validate_chunk_bytes(chunk_bytes)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0))

    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        if not text.strip() or cancel_event.is_set():
            return

        url = f"{self.base_url}/{self.voice_id}/stream"
        params = {"output_format": "pcm_24000"}
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "model_id": self.model_id,
        }
        aligner = PcmFrameAligner(self.chunk_bytes)

        async with self._client.stream(
            "POST",
            url,
            params=params,
            headers=headers,
            json=payload,
        ) as response:
            response.raise_for_status()
            async for raw_chunk in response.aiter_bytes():
                if cancel_event.is_set():
                    return
                for frame in aligner.feed(raw_chunk):
                    if cancel_event.is_set():
                        return
                    yield frame

        if not cancel_event.is_set():
            tail = aligner.flush()
            if tail:
                yield tail

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class MockToneTTSProvider(BaseTTSProvider):
    """Zero-dependency deterministic 24 kHz ``pcm_s16le`` tone generator for CI & offline tests."""

    provider_name = "mock"

    def __init__(
        self,
        *,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        frame_delay_s: float = 0.0,
        base_freq_hz: float = 330.0,
    ) -> None:
        self.chunk_bytes = validate_chunk_bytes(chunk_bytes)
        self.frame_delay_s = frame_delay_s
        self.base_freq_hz = base_freq_hz

    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:
        if not text.strip() or cancel_event.is_set():
            return

        # Synthesize ~45 ms of pleasant soft chord per character (capped to keep tests snappy).
        duration_s = min(max(0.24, len(text) * 0.025), 3.0)
        num_samples = int(SAMPLE_RATE * duration_s)
        t = np.arange(num_samples, dtype=np.float32) / float(SAMPLE_RATE)
        # Soft two-harmonic voice-like envelope with smooth fade-in/out (zero clicks).
        env = np.minimum(1.0, np.minimum(t / 0.015, (duration_s - t) / 0.015))
        cadence = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.5 * t)
        wave = (
            0.22 * np.sin(2.0 * math.pi * self.base_freq_hz * t)
            + 0.10 * np.sin(2.0 * math.pi * (self.base_freq_hz * 1.5) * t)
        ) * env * cadence
        pcm_bytes = float32_to_pcm16le(wave, src_rate=SAMPLE_RATE)

        for frame in iter_pcm_chunks(pcm_bytes, self.chunk_bytes):
            if cancel_event.is_set():
                return
            yield frame
            if self.frame_delay_s > 0:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=self.frame_delay_s)
                    return
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(0)


def create_tts_provider(settings: Settings) -> BaseTTSProvider:
    """Instantiate the configured TTS provider from runtime settings."""
    if settings.tts_provider == "kokoro":
        return KokoroLocalTTSProvider(
            model_path=settings.kokoro_model_path,
            voices_path=settings.kokoro_voices_path,
            voice=settings.kokoro_voice,
            speed=settings.kokoro_speed,
            lang=settings.kokoro_lang,
            chunk_bytes=settings.pcm_chunk_bytes,
            num_threads=settings.kokoro_threads,
        )
    if settings.tts_provider == "deepgram":
        return DeepgramAura2Provider(
            api_key=settings.deepgram_api_key,
            model=settings.deepgram_model,
            base_url=settings.deepgram_base_url,
            chunk_bytes=settings.pcm_chunk_bytes,
        )
    if settings.tts_provider == "elevenlabs":
        return ElevenLabsFlashProvider(
            api_key=settings.elevenlabs_api_key,
            voice_id=settings.elevenlabs_voice_id,
            model_id=settings.elevenlabs_model_id,
            base_url=settings.elevenlabs_base_url,
            chunk_bytes=settings.pcm_chunk_bytes,
        )
    if settings.tts_provider == "mock":
        return MockToneTTSProvider(chunk_bytes=settings.pcm_chunk_bytes)

    raise ValueError(f"Unsupported TTS_PROVIDER: {settings.tts_provider!r}")
