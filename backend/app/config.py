from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "RT-DETR Real-Time Object Detection API"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Model settings
    MODEL_PATH: Path = BASE_DIR / "models" / "best.pt"
    DEVICE: Literal["auto", "cuda", "cpu"] = "auto"
    CONFIDENCE_THRESHOLD: float = Field(default=0.5, ge=0.0, le=1.0)
    IMAGE_SIZE: int = Field(default=640, ge=128, le=1920)

    # Camera settings
    CAMERA_INDEX: int = Field(default=0, ge=0)
    CAMERA_WIDTH: int = Field(default=1280, ge=160)
    CAMERA_HEIGHT: int = Field(default=720, ge=120)
    CAMERA_FPS: int = Field(default=30, ge=1, le=120)

    # Streaming settings
    JPEG_QUALITY: int = Field(default=80, ge=10, le=100)
    STREAM_FPS_LIMIT: int = Field(default=30, ge=1, le=120)
    CORS_ORIGINS: list[str] = ["*"]


settings = Settings()
