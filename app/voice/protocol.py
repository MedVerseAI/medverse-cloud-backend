"""Shared WebSocket wire protocol constants and Pydantic message schemas.

Shared Audio Wire Format (Server -> Client):
    - Raw binary WebSocket frames containing ``pcm_s16le`` (16-bit signed little-endian PCM)
    - Sample rate: ``24000 Hz``, mono (``1`` channel), ``2`` bytes per sample
    - Frame size: 20-40 ms (``960``-``1920`` bytes), strictly even byte count
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter, field_validator

SAMPLE_RATE: int = 24000
CHANNELS: int = 1
ENCODING: Literal["pcm_s16le"] = "pcm_s16le"
BYTES_PER_SAMPLE: int = 2
MIN_CHUNK_BYTES: int = 960  # 20 ms @ 24 kHz mono s16le
MAX_CHUNK_BYTES: int = 1920  # 40 ms @ 24 kHz mono s16le
DEFAULT_CHUNK_BYTES: int = 1440  # 30 ms @ 24 kHz mono s16le

MockRagTopic = Literal["hippocampus", "precentral_gyrus", "spine", "cerebellum"]


# ---------------------------------------------------------------------------
# Client -> Server Control Messages (JSON UTF-8 Text Frames)
# ---------------------------------------------------------------------------


class SpeakTextMessage(BaseModel):
    """Synthesize arbitrary text, optionally referencing a selected anatomical entity."""

    type: Literal["speak_text"] = "speak_text"
    text: str = Field(..., min_length=1, max_length=4000)
    selected_entity_id: str | None = None


class SpeakMockRagMessage(BaseModel):
    """Trigger a simulated token-by-token Anatomy RAG response for end-to-end testing."""

    type: Literal["speak_mock_rag"] = "speak_mock_rag"
    topic: MockRagTopic


class TtsCancelMessage(BaseModel):
    """Request immediate barge-in cancellation of the current or specified utterance."""

    type: Literal["tts_cancel"] = "tts_cancel"
    utterance_id: str | None = None


ClientControlMessage = Annotated[
    SpeakTextMessage | SpeakMockRagMessage | TtsCancelMessage,
    Field(discriminator="type"),
]

_CLIENT_MESSAGE_ADAPTER: TypeAdapter[ClientControlMessage] = TypeAdapter(ClientControlMessage)


def parse_client_message(raw_json: str) -> ClientControlMessage:
    """Validate and parse an incoming JSON text frame into a typed client message."""
    return _CLIENT_MESSAGE_ADAPTER.validate_json(raw_json)


# ---------------------------------------------------------------------------
# Server -> Client Control Events (JSON UTF-8 Text Frames)
# ---------------------------------------------------------------------------


class TtsStartEvent(BaseModel):
    """Sent immediately before binary PCM frames for an utterance begin."""

    type: Literal["tts_start"] = "tts_start"
    utterance_id: str
    sample_rate: int = SAMPLE_RATE
    channels: int = CHANNELS
    encoding: Literal["pcm_s16le"] = ENCODING
    highlight_entity_ids: list[str] = Field(default_factory=list)
    text: str


class TtsEndEvent(BaseModel):
    """Sent after the final binary PCM frame of an uncancelled utterance."""

    type: Literal["tts_end"] = "tts_end"
    utterance_id: str
    ttfa_ms: int
    total_audio_ms: int
    chunks_sent: int


class TtsCancelledEvent(BaseModel):
    """Sent when an utterance is interrupted via ``tts_cancel`` or superseded by a new request."""

    type: Literal["tts_cancelled"] = "tts_cancelled"
    utterance_id: str


class TtsErrorEvent(BaseModel):
    """Sent on validation errors or provider synthesis failures."""

    type: Literal["tts_error"] = "tts_error"
    utterance_id: str | None = None
    message: str


# ---------------------------------------------------------------------------
# Internal HTTP Streaming Microservice Schemas (POST /internal/tts/stream)
# ---------------------------------------------------------------------------


class InternalTtsStreamRequest(BaseModel):
    """JSON payload for internal microservice HTTP PCM streaming."""

    text: str = Field(..., min_length=1, max_length=8000)
    voice: str | None = Field(default=None, min_length=1, max_length=128)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)

    @field_validator("text")
    @classmethod
    def _reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value
