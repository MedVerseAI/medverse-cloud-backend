"""High-level TTS orchestration service combining chunking, lexicon, and provider streaming."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.voice.text_chunker import (
    PronunciationLexicon,
    chunk_static_text,
    chunk_token_stream,
)
from app.voice.tts_base import BaseTTSProvider, pcm16le_duration_ms


@dataclass
class UtteranceMetrics:
    """Latency and byte-volume telemetry collected during a single TTS utterance."""

    ttfa_ms: int = 0
    total_audio_bytes: int = 0
    chunks_sent: int = 0
    spoken_chunks: int = 0
    cancelled: bool = False

    @property
    def total_audio_ms(self) -> int:
        return pcm16le_duration_ms(self.total_audio_bytes)


class TtsService:
    """Orchestrates text preprocessing, streaming chunking, and provider PCM synthesis."""

    def __init__(
        self,
        provider: BaseTTSProvider,
        lexicon: PronunciationLexicon | None = None,
    ) -> None:
        self.provider = provider
        self.lexicon = lexicon or PronunciationLexicon.from_file()

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def is_ready(self) -> bool:
        return self.provider.is_ready

    async def warmup(self) -> None:
        await self.provider.warmup()

    async def close(self) -> None:
        await self.provider.close()

    async def stream_text(
        self,
        text: str,
        cancel_event: asyncio.Event,
        metrics: UtteranceMetrics | None = None,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        """Synthesize a static text string chunk-by-chunk into 24 kHz ``pcm_s16le`` frames."""
        chunks = chunk_static_text(text, lexicon=self.lexicon)
        inner = self._stream_prepared_chunks(
            chunks,
            cancel_event,
            metrics,
            voice=voice,
            speed=speed,
        )
        async with contextlib.aclosing(inner):
            async for frame in inner:
                yield frame

    async def stream_tokens(
        self,
        tokens: AsyncIterator[str],
        cancel_event: asyncio.Event,
        metrics: UtteranceMetrics | None = None,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        """Consume an async LLM/RAG token stream and yield 24 kHz ``pcm_s16le`` frames."""
        started_at = time.perf_counter()
        first_frame_seen = False

        async for spoken_chunk in chunk_token_stream(tokens, lexicon=self.lexicon):
            if cancel_event.is_set():
                if metrics is not None:
                    metrics.cancelled = True
                return

            if metrics is not None:
                metrics.spoken_chunks += 1

            provider_stream = self.provider.synthesize_stream(
                spoken_chunk,
                cancel_event,
                voice=voice,
                speed=speed,
            )
            async with contextlib.aclosing(provider_stream):
                async for frame in provider_stream:
                    if cancel_event.is_set():
                        if metrics is not None:
                            metrics.cancelled = True
                        return
                    if not first_frame_seen:
                        first_frame_seen = True
                        if metrics is not None:
                            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                            metrics.ttfa_ms = int(round(elapsed_ms))
                    if metrics is not None:
                        metrics.total_audio_bytes += len(frame)
                        metrics.chunks_sent += 1
                    yield frame

    async def _stream_prepared_chunks(
        self,
        chunks: list[str],
        cancel_event: asyncio.Event,
        metrics: UtteranceMetrics | None,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        started_at = time.perf_counter()
        first_frame_seen = False

        for spoken_chunk in chunks:
            if cancel_event.is_set():
                if metrics is not None:
                    metrics.cancelled = True
                return

            if metrics is not None:
                metrics.spoken_chunks += 1

            provider_stream = self.provider.synthesize_stream(
                spoken_chunk,
                cancel_event,
                voice=voice,
                speed=speed,
            )
            async with contextlib.aclosing(provider_stream):
                async for frame in provider_stream:
                    if cancel_event.is_set():
                        if metrics is not None:
                            metrics.cancelled = True
                        return
                    if not first_frame_seen:
                        first_frame_seen = True
                        if metrics is not None:
                            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                            metrics.ttfa_ms = int(round(elapsed_ms))
                    if metrics is not None:
                        metrics.total_audio_bytes += len(frame)
                        metrics.chunks_sent += 1
                    yield frame
