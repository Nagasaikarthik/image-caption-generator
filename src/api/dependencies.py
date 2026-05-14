"""Application settings (env-driven)."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurable via environment variables (prefix: CAPTION_)."""

    model_config = SettingsConfigDict(
        env_prefix="CAPTION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend: str = "blip"  # 'blip' | 'cnn_lstm' | 'cnn_transformer'
    blip_model: str = "Salesforce/blip-image-captioning-base"
    device: str = "auto"   # 'cuda' | 'cpu' | 'mps' | 'auto'

    checkpoint_path: str | None = None
    tokenizer_path: str | None = None

    beam_size: int = 5
    max_length: int = 30
    min_length: int = 5

    max_image_size_mb: float = 10.0
    max_batch_size: int = 8

    cors_origins: list[str] = ["*"]

    log_level: str = "INFO"
    log_json: bool = True

    api_title: str = "Image Caption Generator"
    api_version: str = "1.0.0"


settings = Settings()
