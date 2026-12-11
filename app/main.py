"""FastAPI application entrypoint for MedVerse AI Cloud Backend (Real-Time TTS Microservice)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, status
from fastapi.responses import FileResponse, JSONResponse

from app.api.tts_http import router as tts_http_router
from app.api.voice_ws import router as voice_ws_router
from app.config import Settings, get_settings
from app.voice.mock_rag import ManifestEntityIndex
from app.voice.protocol import CHANNELS, ENCODING, SAMPLE_RATE
from app.voice.text_chunker import PronunciationLexicon
from app.voice.tts_base import BaseTTSProvider
from app.voice.tts_providers import create_tts_provider
from app.voice.tts_service import TtsService

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_test_client_html() -> Path:
    candidates = [
        REPO_ROOT / "tools" / "tts_test_client.html",
        Path.cwd() / "tools" / "tts_test_client.html",
        Path("/app/tools/tts_test_client.html"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def create_app(
    settings: Settings | None = None,
    *,
    tts_provider: BaseTTSProvider | None = None,
) -> FastAPI:
    """Create and configure the MedVerse FastAPI application."""
    runtime_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        provider = tts_provider or create_tts_provider(runtime_settings)
        lexicon = PronunciationLexicon.from_file()
        tts_service = TtsService(provider=provider, lexicon=lexicon)
        manifest_index = ManifestEntityIndex.from_file(runtime_settings.manifest_path)

        app.state.settings = runtime_settings
        app.state.tts_service = tts_service
        app.state.manifest_index = manifest_index
        app.state.ready = False

        if runtime_settings.warmup_on_startup:
            await tts_service.warmup()
        app.state.ready = True

        try:
            yield
        finally:
            app.state.ready = False
            await tts_service.close()

    app = FastAPI(
        title=runtime_settings.app_name,
        version=runtime_settings.app_version,
        lifespan=lifespan,
    )
    app.include_router(voice_ws_router)
    app.include_router(tts_http_router)

    @app.get("/health")
    async def health() -> JSONResponse:
        tts_service: TtsService = app.state.tts_service
        manifest_index: ManifestEntityIndex = app.state.manifest_index
        app_ready = bool(getattr(app.state, "ready", False))
        provider_ready = tts_service.is_ready
        return JSONResponse(
            {
                "status": "ok",
                "ready": app_ready and provider_ready,
                "provider_ready": provider_ready,
                "tts_provider": tts_service.provider_name,
                "audio_format": {
                    "encoding": ENCODING,
                    "sample_rate": SAMPLE_RATE,
                    "channels": CHANNELS,
                    "chunk_bytes": runtime_settings.pcm_chunk_bytes,
                },
                "manifest_entities_loaded": len(manifest_index),
            }
        )

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        """Readiness probe returning 200 only when lifespan warmup finished & provider is loaded."""
        tts_service: TtsService = app.state.tts_service
        app_ready = bool(getattr(app.state, "ready", False))
        provider_ready = tts_service.is_ready
        is_ready = app_ready and provider_ready
        return JSONResponse(
            status_code=status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "ready" if is_ready else "not_ready",
                "ready": is_ready,
                "provider_ready": provider_ready,
                "tts_provider": tts_service.provider_name,
            },
        )

    @app.get("/", include_in_schema=False)
    async def test_client() -> FileResponse:
        return FileResponse(_resolve_test_client_html(), media_type="text/html; charset=utf-8")

    return app


app = create_app()
