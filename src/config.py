"""Application settings: everything is read from .env and validated."""

from __future__ import annotations

import difflib
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Bot settings: environment variables + the .env file (UTF-8)."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Telegram ---
    TELEGRAM_BOT_TOKEN: str
    ALLOWED_USER_IDS: set[int]

    # --- LLM provider (picked by the factory in src/llm.py) ---
    # openai | deepseek; anthropic/gemini are kept for the future (see src/llm.py)
    LLM_PROVIDER: str = "deepseek"

    # --- OpenAI (settings for the "openai" provider) ---
    # The key is checked in src/llm.py when the provider is selected, so a
    # deepseek-only setup does not need an OpenAI key at all.
    # Key: https://platform.openai.com/api-keys
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-6-luna"
    # The more accurate (and pricier) vision model for the single retry when
    # the primary model's extraction is weak; see src/ai_engine.py.
    OPENAI_FALLBACK_MODEL: str = "gpt-6.1-terra"
    # Optional: any OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama, ...);
    # empty means the official https://api.openai.com
    OPENAI_BASE_URL: str = ""

    # --- DeepSeek (settings for the "deepseek" provider) ---
    # DeepSeek serves an OpenAI-compatible chat completions API, and
    # deepseek-flash (DeepSeek-V4.1) reads receipt photos directly in it
    # (see "Model choice" in the README). The key is checked in src/llm.py.
    # Key: https://platform.deepseek.com/api_keys
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_MODEL: str = "deepseek-flash"
    # The vision model for the single weak-extraction retry. deepseek-flash
    # is currently the only DeepSeek model with vision, so by default the
    # retry re-asks the same model (its default sampling may still give a
    # better second answer).
    DEEPSEEK_FALLBACK_MODEL: str = "deepseek-flash"
    # Override only when using a proxy/relay in front of the DeepSeek API
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"

    # --- Google Sheets ---
    GOOGLE_SHEET_ID: str
    GOOGLE_CREDENTIALS_PATH: str = "credentials.json"

    # --- Monthly report ---
    TIMEZONE: str = "UTC"
    REPORT_HOUR: int = Field(default=9, ge=0, le=23)

    # --- ReAct agent ---
    AGENT_HISTORY_LIMIT: int = Field(default=20, ge=4, le=100)

    # --- Logging (see src/logging_config.py) ---
    # Log level for the root logger: DEBUG, INFO, WARNING, ERROR, CRITICAL
    LOG_LEVEL: str = "INFO"
    # Folder for log files: absolute, or relative to the project root
    LOG_DIR: str = "logs"
    # Rotate the current log file early when it grows past this size
    # (0 disables the size cap). Default: 10 MB
    LOG_MAX_BYTES: int = Field(default=10 * 1024 * 1024, ge=0)
    # How many rotated files to keep (roughly days, without daily overflows)
    LOG_BACKUP_DAYS: int = Field(default=14, ge=1)

    @field_validator("LLM_PROVIDER")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        """Validate the provider name at load time, with a typo suggestion.

        The factory in src/llm.py would fail later anyway, but a typo here
        (say, 'deepseekkk') used to look like ".env is not being read at all"
        — now it fails immediately at Settings() with the closest known name.
        """
        provider = value.strip().lower()
        known = ("openai", "deepseek", "anthropic", "gemini")
        if not provider:
            raise ValueError(
                "LLM_PROVIDER is empty — set it to openai or deepseek, "
                "or remove the line to use the default"
            )
        if provider not in known:
            matches = difflib.get_close_matches(provider, known, n=1)
            hint = f" Did you mean {matches[0]!r}?" if matches else ""
            raise ValueError(
                f"LLM_PROVIDER must be one of {', '.join(known)} — got {value!r}.{hint}"
            )
        return provider

    @field_validator("LOG_LEVEL")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        """Uppercase the level name; only the standard levels are allowed."""
        level = value.strip().upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(
                "LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL — "
                f"got {value!r}"
            )
        return level

    @field_validator("ALLOWED_USER_IDS", mode="before")
    @classmethod
    def _parse_user_ids(cls, value: object) -> object:
        """Allow a comma-separated id list in .env: '111, 222' or just '111'."""
        if isinstance(value, str):
            items: list[object] = value.replace(";", ",").split(",")
        elif isinstance(value, (list, tuple, set, frozenset)):
            items = list(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            items = [value]
        else:
            return value
        try:
            ids = {int(str(item).strip()) for item in items if str(item).strip()}
        except ValueError as exc:
            raise ValueError(f"ALLOWED_USER_IDS must be numbers, got: {value!r}") from exc
        if not ids:
            raise ValueError("ALLOWED_USER_IDS is empty — add at least one Telegram user id")
        return ids

    @property
    def primary_model(self) -> str:
        """The primary model name of the active provider (vision, agent, digest).

        Lives here so the rest of the code stays provider-agnostic: the
        factory in src/llm.py and the log lines in src/ai_engine.py both
        resolve the name through this property instead of OPENAI_/DEEPSEEK_
        fields scattered around.
        """
        if self.LLM_PROVIDER == "deepseek":
            return self.DEEPSEEK_MODEL
        return self.OPENAI_MODEL

    @property
    def fallback_model(self) -> str:
        """The vision model for the single weak-extraction retry
        (see src/ai_engine.py), resolved for the active provider."""
        if self.LLM_PROVIDER == "deepseek":
            return self.DEEPSEEK_FALLBACK_MODEL
        return self.OPENAI_FALLBACK_MODEL

    @property
    def google_credentials_file(self) -> Path:
        """Path to the service account JSON key (absolute or relative to the project root)."""
        path = Path(self.GOOGLE_CREDENTIALS_PATH)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def log_dir(self) -> Path:
        """Folder for log files (absolute or relative to the project root)."""
        path = Path(self.LOG_DIR)
        return path if path.is_absolute() else BASE_DIR / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings singleton: .env is read only once per run."""
    return Settings()
