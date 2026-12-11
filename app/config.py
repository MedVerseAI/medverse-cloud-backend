"""Application configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DOCKER_MODEL_DIR = Path("/app/models")
DEFAULT_SANDBOX_MODEL_DIR = Path("/home/antigravity/medverse_sandbox/data/models/tts")
DEFAULT_SANDBOX_MANIFEST = Path(
    "/home/antigravity/medverse_sandbox/data/processed/quest3_lod0/final/manifest.json"
)


def _default_model_dir() -> Path:
    if DEFAULT_DOCKER_MODEL_DIR.exists():
        return DEFAULT_DOCKER_MODEL_DIR
    if DEFAULT_SANDBOX_MODEL_DIR.exists():
        return DEFAULT_SANDBOX_MODEL_DIR
    return Path("models/tts")


class Settings(BaseSettings):
    """Typed runtime settings for MedVerse Cloud Backend TTS & Voice services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MedVerse AI Voice & TTS Backend"
    app_version: str = "0.1.0-prototype"

    tts_provider: Literal["kokoro", "deepgram", "elevenlabs", "mock"] = "kokoro"

    # Local Kokoro ONNX neural TTS settings
    # Explicit KOKORO_MODEL_PATH / KOKORO_VOICES_PATH take precedence over TTS_MODEL_DIR + filename.
    tts_model_dir: Path = Field(default_factory=_default_model_dir)
    kokoro_model_file: str = "kokoro-v1.0.int8.onnx"
    kokoro_voices_file: str = "voices-v1.0.bin"
    kokoro_model_path: Path | None = None
    kokoro_voices_path: Path | None = None
    kokoro_voice: str = "af_heart"
    kokoro_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    kokoro_lang: str = "en-us"
    kokoro_threads: int | None = None

    # Cloud TTS provider: Deepgram Aura-2
    deepgram_api_key: str = ""
    deepgram_model: str = "aura-2-thalia-en"
    deepgram_base_url: str = "https://api.deepgram.com/v1/speak"

    # Cloud TTS provider: ElevenLabs Flash v2.5
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    elevenlabs_model_id: str = "eleven_flash_v2_5"
    elevenlabs_base_url: str = "https://api.elevenlabs.io/v1/text-to-speech"

    # Canonical manifest.json path (optional, used for entity lookup / enrichment)
    manifest_path: Path = Field(default=DEFAULT_SANDBOX_MANIFEST)

    # Wire PCM framing (20..40 ms => 960..1920 bytes at 24 kHz mono s16le)
    tts_chunk_ms: int = Field(default=30, ge=20, le=40)

    # Mock RAG token pacing (ms per streamed token)
    mock_rag_token_delay_ms: int = Field(default=18, ge=0, le=250)

    # Warm up local neural model during FastAPI startup
    warmup_on_startup: bool = True

    @model_validator(mode="after")
    def _resolve_kokoro_paths(self) -> Settings:
        if self.kokoro_model_path is None:
            self.kokoro_model_path = self.tts_model_dir / self.kokoro_model_file
        if self.kokoro_voices_path is None:
            self.kokoro_voices_path = self.tts_model_dir / self.kokoro_voices_file
        return self

    @property
    def resolved_kokoro_model_path(self) -> Path:
        return self.kokoro_model_path or (self.tts_model_dir / self.kokoro_model_file)

    @property
    def resolved_kokoro_voices_path(self) -> Path:
        return self.kokoro_voices_path or (self.tts_model_dir / self.kokoro_voices_file)

    @property
    def pcm_chunk_bytes(self) -> int:
        """Bytes per outbound WebSocket/HTTP frame (strictly even, 24 kHz mono s16le)."""
        samples = (24000 * self.tts_chunk_ms) // 1000
        return samples * 2


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
