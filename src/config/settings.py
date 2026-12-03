from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, validated configuration for NASA Research Intelligence."""

    # Application
    app_env: str = "development"
    log_level: str = "INFO"

    # Paths (resolved relative to project root)
    base_dir: Path = Path(__file__).resolve().parents[2]
    raw_data_dir: Path = base_dir / "data" / "raw"
    processed_data_dir: Path = base_dir / "data" / "processed"
    metadata_dir: Path = base_dir / "data" / "metadata"
    evaluation_dir: Path = base_dir / "data" / "evaluation"
    qdrant_path: Path = base_dir / "storage" / "qdrant"

    # NASA NTRS API
    nasa_ntrs_base_url: str = "https://ntrs.nasa.gov/api"
    default_search_topic: str = "Mars exploration"
    request_timeout_seconds: float = 30.0
    max_retries: int = 3

    # LLM Providers
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def ensure_directories(self) -> None:
        """Ensure all required local data and storage directories exist."""
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.metadata_dir,
            self.evaluation_dir,
            self.qdrant_path,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()