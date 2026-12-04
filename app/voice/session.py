"""Per-connection async VoiceSession managing TTS utterances, barge-in, and STT/RAG seams.

Architecture / Teammate Integration Seams (Zero-Conflict Design):
    - **STT / VAD Integration (future ``app/voice/stt.py``):**
      When the user begins speaking, STT/VAD calls :meth:`VoiceSession.on_user_started_speaking`
      to trigger instant barge-in cancellation of any active tutor speech.
      When a final transcript arrives, STT calls :meth:`VoiceSession.on_stt_transcript_final`
      with the Anatomy RAG token generator.
    - **Anatomy RAG Integration (future Issue #2 ``/api/v1/tutor/ask``):**
      Pass any ``AsyncIterator[str]`` token stream plus canonical ``highlight_entity_ids``
      directly into :meth:`VoiceSession.speak_rag_stream`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from typing import Protocol

from app.voice.mock_rag import (
    ManifestEntityIndex,
    get_mock_rag_scenario,
    stream_mock_rag_tokens,
)
from app.voice.protocol import (
    CHANNELS,
    ENCODING,
    SAMPLE_RATE,
    MockRagTopic,
    TtsCancelledEvent,
    TtsEndEvent,
    TtsErrorEvent,
    TtsStartEvent,
)
from app.voice.text_chunker import strip_markdown
from app.voice.tts_service import TtsService, UtteranceMetrics

logger = logging.getLogger(__name__)


class VoiceTransport(Protocol):
    """Minimal WebSocket transport interface (decouples VoiceSession from FastAPI for tests)."""

    async def send_text(self, data: str) -> None: ...
    async def send_bytes(self, data: bytes) -> None: ...


class VoiceSession:
    """Manages one bidirectional voice session's active TTS utterance and cancellation state."""

    def __init__(
        self,
        transport: VoiceTransport,
        tts_service: TtsService,
        *,
        manifest_index: ManifestEntityIndex | None = None,
        mock_rag_token_delay_ms: int = 18,
    ) -> None:
        self._transport = transport
        self._tts = tts_service
        self._manifest = manifest_index
        self._mock_rag_token_delay_ms = mock_rag_token_delay_ms

        self._send_lock = asyncio.Lock()
        self._utterance_seq = 0
        self._active_utterance_id: str | None = None
        self._active_cancel_event: asyncio.Event | None = None
        self._active_task: asyncio.Task[None] | None = None

    @property
    def active_utterance_id(self) -> str | None:
        return self._active_utterance_id

    @property
    def is_speaking(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    def _next_utterance_id(self) -> str:
        self._utterance_seq += 1
        return f"u{self._utterance_seq}"

    async def _send_json_event(self, payload: str) -> None:
        async with self._send_lock:
            await self._transport.send_text(payload)

    async def _send_pcm_frame(self, pcm_bytes: bytes) -> None:
        async with self._send_lock:
            await self._transport.send_bytes(pcm_bytes)

    async def speak_text(
        self,
        text: str,
        selected_entity_id: str | None = None,
    ) -> str:
        """Cancel any active utterance and stream TTS audio for ``text``."""
        await self.cancel_current()
        utterance_id = self._next_utterance_id()
        highlight_ids = (
            self._manifest.resolve_highlight_ids(selected_entity_id)
            if self._manifest is not None
            else ([selected_entity_id] if selected_entity_id else [])
        )
        cancel_event = asyncio.Event()
        self._active_utterance_id = utterance_id
        self._active_cancel_event = cancel_event

        async def _runner() -> None:
            metrics = UtteranceMetrics()
            await self._run_utterance(
                utterance_id=utterance_id,
                display_text=strip_markdown(text) or text.strip(),
                highlight_entity_ids=highlight_ids,
                cancel_event=cancel_event,
                pcm_stream=self._tts.stream_text(text, cancel_event, metrics),
                metrics=metrics,
            )

        self._active_task = asyncio.create_task(_runner(), name=f"tts-{utterance_id}")
        return utterance_id

    async def speak_mock_rag(self, topic: MockRagTopic) -> str:
        """Simulate a live Anatomy RAG token stream and speak it in real time."""
        scenario = get_mock_rag_scenario(topic)
        return await self.speak_rag_stream(
            token_stream_factory=lambda cancel_ev: stream_mock_rag_tokens(
                topic,
                token_delay_ms=self._mock_rag_token_delay_ms,
                cancel_event=cancel_ev,
            ),
            highlight_entity_ids=list(scenario.highlight_entity_ids),
            preview_text=strip_markdown(scenario.markdown_response),
        )

    async def speak_rag_stream(
        self,
        token_stream_factory: Callable[[asyncio.Event], AsyncIterator[str]],
        highlight_entity_ids: list[str],
        preview_text: str = "",
    ) -> str:
        """Integration seam for Issue #2 Anatomy RAG: speak any async LLM token stream live."""
        await self.cancel_current()
        utterance_id = self._next_utterance_id()
        cancel_event = asyncio.Event()
        self._active_utterance_id = utterance_id
        self._active_cancel_event = cancel_event

        async def _runner() -> None:
            metrics = UtteranceMetrics()
            token_iter = token_stream_factory(cancel_event)
            await self._run_utterance(
                utterance_id=utterance_id,
                display_text=preview_text,
                highlight_entity_ids=highlight_entity_ids,
                cancel_event=cancel_event,
                pcm_stream=self._tts.stream_tokens(token_iter, cancel_event, metrics),
                metrics=metrics,
            )

        self._active_task = asyncio.create_task(_runner(), name=f"tts-rag-{utterance_id}")
        return utterance_id

    async def cancel_current(self, target_utterance_id: str | None = None) -> str | None:
        """Immediately abort active speech (barge-in) and wait for clean task termination."""
        active_id = self._active_utterance_id
        active_task = self._active_task
        cancel_event = self._active_cancel_event

        if active_id is None or active_task is None:
            return None

        if target_utterance_id and target_utterance_id != active_id:
            return None

        if cancel_event is not None:
            cancel_event.set()

        if not active_task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await active_task

        return active_id

    # ------------------------------------------------------------------
    # Future STT / VAD Integration Seams (for teammate's app/voice/stt.py)
    # ------------------------------------------------------------------

    async def on_user_started_speaking(self) -> str | None:
        """Hook for STT/VAD: immediately interrupt tutor speech when the user speaks."""
        return await self.cancel_current()

    async def on_stt_transcript_final(
        self,
        transcript: str,
        *,
        selected_entity_id: str | None = None,
        rag_responder: Callable[[str, str | None, asyncio.Event], AsyncIterator[str]] | None = None,
        highlight_entity_ids: list[str] | None = None,
    ) -> str:
        """Hook for STT: route a final user transcript into RAG (or fallback echo) -> TTS."""
        if rag_responder is not None:
            return await self.speak_rag_stream(
                token_stream_factory=lambda cancel_ev: rag_responder(
                    transcript, selected_entity_id, cancel_ev
                ),
                highlight_entity_ids=highlight_entity_ids or (
                    [selected_entity_id] if selected_entity_id else []
                ),
                preview_text="",
            )
        return await self.speak_text(transcript, selected_entity_id=selected_entity_id)

    async def send_error(self, message: str, utterance_id: str | None = None) -> None:
        event = TtsErrorEvent(utterance_id=utterance_id, message=message)
        await self._send_json_event(event.model_dump_json())

    async def close(self) -> None:
        """Abort any active TTS task cleanly when the WebSocket closes."""
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._active_task
        self._active_task = None
        self._active_utterance_id = None
        self._active_cancel_event = None

    async def _run_utterance(
        self,
        *,
        utterance_id: str,
        display_text: str,
        highlight_entity_ids: list[str],
        cancel_event: asyncio.Event,
        pcm_stream: AsyncIterator[bytes],
        metrics: UtteranceMetrics,
    ) -> None:
        try:
            start_event = TtsStartEvent(
                utterance_id=utterance_id,
                sample_rate=SAMPLE_RATE,
                channels=CHANNELS,
                encoding=ENCODING,
                highlight_entity_ids=highlight_entity_ids,
                text=display_text,
            )
            await self._send_json_event(start_event.model_dump_json())

            async for frame in pcm_stream:
                if cancel_event.is_set():
                    break
                await self._send_pcm_frame(frame)

            if cancel_event.is_set():
                cancelled_event = TtsCancelledEvent(utterance_id=utterance_id)
                await self._send_json_event(cancelled_event.model_dump_json())
            else:
                end_event = TtsEndEvent(
                    utterance_id=utterance_id,
                    ttfa_ms=metrics.ttfa_ms,
                    total_audio_ms=metrics.total_audio_ms,
                    chunks_sent=metrics.chunks_sent,
                )
                await self._send_json_event(end_event.model_dump_json())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("TTS synthesis failed for utterance %s", utterance_id)
            with contextlib.suppress(Exception):
                await self.send_error(str(exc), utterance_id=utterance_id)
        finally:
            if self._active_utterance_id == utterance_id:
                self._active_utterance_id = None
                self._active_cancel_event = None
                self._active_task = None
