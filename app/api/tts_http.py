"""Internal HTTP streaming TTS endpoint (``POST /internal/tts/stream``).

Allows an upstream backend orchestrator (STT/RAG service on a shared Docker network)
to stream raw 24 kHz mono ``pcm_s16le`` chunks over plain HTTP without duplicating
markdown sanitization, medical lexicon rules, or sentence chunking.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.voice.protocol import (
    CHANNELS,
    ENCODING,
    SAMPLE_RATE,
    InternalTtsStreamRequest,
)
from app.voice.text_chunker import strip_markdown
from app.voice.tts_service import TtsService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["internal-tts"])


@router.post(
    "/internal/tts/stream",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"audio/pcm": {}}, "description": "Raw 24 kHz mono pcm_s16le audio"},
        422: {"description": "Validation error (empty/blank text or out-of-range speed)"},
        503: {"description": "TTS provider is not ready yet"},
    },
)
async def internal_tts_stream(
    payload: InternalTtsStreamRequest,
    request: Request,
) -> StreamingResponse:
    """Stream raw ``pcm_s16le`` chunks as each sanitized clause/sentence finishes synthesizing."""
    sanitized = strip_markdown(payload.text)
    if not sanitized or not any(ch.isalnum() for ch in sanitized):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="text contains no speakable characters after markdown sanitization",
        )

    tts_service: TtsService = request.app.state.tts_service
    app_ready = bool(getattr(request.app.state, "ready", False))
    if not app_ready or not tts_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"TTS provider '{tts_service.provider_name}' is not ready yet",
        )

    cancel_event = asyncio.Event()

    async def _pcm_stream() -> AsyncIterator[bytes]:
        stream = tts_service.stream_text(
            payload.text,
            cancel_event,
            voice=payload.voice,
            speed=payload.speed,
        )
        try:
            async with contextlib.aclosing(stream):
                async for frame in stream:
                    if await request.is_disconnected():
                        logger.debug("Internal TTS HTTP client disconnected; cancelling synthesis.")
                        cancel_event.set()
                        return
                    yield frame
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        finally:
            cancel_event.set()

    headers = {
        "X-Audio-Sample-Rate": str(SAMPLE_RATE),
        "X-Audio-Channels": str(CHANNELS),
        "X-Audio-Encoding": ENCODING,
        "X-TTS-Provider": tts_service.provider_name,
        "Cache-Control": "no-store",
    }
    return StreamingResponse(
        _pcm_stream(),
        media_type="audio/pcm",
        headers=headers,
    )
