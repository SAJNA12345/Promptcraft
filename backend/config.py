"""Application configuration settings for PromptCraft."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    app_name: str = "PromptCraft"
    secret_key: str = "promptcraft-dev-secret-change-in-prod-9f8d7c6b"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24

    database_url: str = f"sqlite:///{(BASE_DIR / 'promptcraft.db').as_posix()}"

    # Optional free-tier LLM credentials (December 2026 active free models)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Privacy routing threshold (0.0 - 1.0)
    privacy_local_route_threshold: float = 0.45

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
