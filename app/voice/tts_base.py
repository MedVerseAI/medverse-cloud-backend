"""Abstract TTS provider interface and shared PCM16 framing/resampling utilities."""

from __future__ import annotations

import asyncio
import io
import wave
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator

import numpy as np

from app.voice.protocol import (
    BYTES_PER_SAMPLE,
    CHANNELS,
    DEFAULT_CHUNK_BYTES,
    ENCODING,
    MAX_CHUNK_BYTES,
    MIN_CHUNK_BYTES,
    SAMPLE_RATE,
)


def validate_chunk_bytes(chunk_bytes: int) -> int:
    """Validate that a PCM frame size is strictly even and inside 20-40 ms (960-1920 bytes)."""
    if chunk_bytes < MIN_CHUNK_BYTES or chunk_bytes > MAX_CHUNK_BYTES:
        raise ValueError(
            f"chunk_bytes must be between {MIN_CHUNK_BYTES} and {MAX_CHUNK_BYTES} "
            f"(20-40 ms @ 24 kHz mono s16le), got {chunk_bytes}"
        )
    if chunk_bytes % BYTES_PER_SAMPLE != 0:
        raise ValueError(f"chunk_bytes must be even for pcm_s16le, got {chunk_bytes}")
    return chunk_bytes


def resample_linear_float32(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linearly resample a mono float32 waveform from ``src_rate`` to ``dst_rate``."""
    arr = np.asarray(samples, dtype=np.float32).ravel()
    if arr.size == 0 or src_rate == dst_rate:
        return arr
    dst_len = max(1, int(round(arr.size * (dst_rate / src_rate))))
    src_positions = np.linspace(0.0, arr.size - 1, num=dst_len, dtype=np.float64)
    return np.interp(src_positions, np.arange(arr.size, dtype=np.float64), arr).astype(np.float32)


def float32_to_pcm16le(samples: np.ndarray, src_rate: int = SAMPLE_RATE) -> bytes:
    """Convert mono float32 audio ([-1.0, 1.0]) to 24 kHz ``pcm_s16le`` bytes."""
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=-1)
    mono = mono.ravel()
    if mono.size == 0:
        return b""
    if src_rate != SAMPLE_RATE:
        mono = resample_linear_float32(mono, src_rate, SAMPLE_RATE)
    clipped = np.clip(mono, -1.0, 1.0)
    int16 = np.round(clipped * 32767.0).astype("<i2")
    return int16.tobytes()


def iter_pcm_chunks(
    pcm_bytes: bytes,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> Iterator[bytes]:
    """Slice ``pcm_s16le`` bytes into strictly even-length 20-40 ms frames."""
    frame_size = validate_chunk_bytes(chunk_bytes)
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % BYTES_PER_SAMPLE)
    for offset in range(0, usable_len, frame_size):
        chunk = pcm_bytes[offset : min(offset + frame_size, usable_len)]
        if chunk:
            yield chunk


class PcmFrameAligner:
    """Stateful byte accumulator guaranteeing strictly even, 20-40 ms ``pcm_s16le`` frames.

    Cloud HTTP streaming endpoints (Deepgram, ElevenLabs) yield arbitrary TCP chunk
    boundaries that can split a 2-byte PCM sample across network reads. This aligner
    buffers incoming bytes and emits clean, fixed-size even frames.
    """

    def __init__(self, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> None:
        self.chunk_bytes = validate_chunk_bytes(chunk_bytes)
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        """Ingest arbitrary raw PCM bytes and return zero or more aligned outbound frames."""
        if not data:
            return []
        self._buf.extend(data)
        frames: list[bytes] = []
        while len(self._buf) >= self.chunk_bytes:
            frames.append(bytes(self._buf[: self.chunk_bytes]))
            del self._buf[: self.chunk_bytes]
        return frames

    def flush(self) -> bytes:
        """Emit any remaining complete 16-bit samples at stream end (strictly even byte count)."""
        usable_len = len(self._buf) - (len(self._buf) % BYTES_PER_SAMPLE)
        if usable_len <= 0:
            self._buf.clear()
            return b""
        tail = bytes(self._buf[:usable_len])
        self._buf.clear()
        return tail


def pcm16le_duration_ms(num_bytes: int, sample_rate: int = SAMPLE_RATE) -> int:
    """Calculate audio duration in integer milliseconds for mono ``pcm_s16le`` byte count."""
    samples = num_bytes // BYTES_PER_SAMPLE
    return int(round((samples / sample_rate) * 1000.0))


def pcm16le_to_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
) -> bytes:
    """Wrap raw ``pcm_s16le`` bytes in a standard RIFF WAV container for offline playback."""
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % BYTES_PER_SAMPLE)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(BYTES_PER_SAMPLE)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes[:usable_len])
    return buf.getvalue()


class BaseTTSProvider(ABC):
    """Provider-agnostic async streaming TTS interface yielding raw 24 kHz ``pcm_s16le`` frames."""

    provider_name: str = "base"
    sample_rate: int = SAMPLE_RATE
    channels: int = CHANNELS
    encoding: str = ENCODING

    @property
    def is_ready(self) -> bool:
        """Return True when the provider is initialized and ready to synthesize."""
        return True

    async def warmup(self) -> None:
        """Optional hook called once during app startup to eliminate first-request cold load."""
        return None

    @abstractmethod
    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        """Yield strictly even-byte 20-40 ms ``pcm_s16le`` chunks for ``text``.

        Must exit promptly whenever ``cancel_event.is_set()`` becomes True.
        """
        if False:  # pragma: no cover - typing helper for async generators
            yield b""

    async def close(self) -> None:
        """Optional cleanup hook called on server shutdown."""
        return None
