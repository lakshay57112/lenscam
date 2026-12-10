"""Settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-3.5-flash").removeprefix("models/"))
    max_upload_bytes: int = field(default_factory=lambda: _env_int("LENS_MAX_UPLOAD_MB", 4) * 1024 * 1024)
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("LENS_RATE_LIMIT", 6))
    max_concurrent: int = field(default_factory=lambda: _env_int("LENS_MAX_CONCURRENT", 2))
    timeout_s: int = field(default_factory=lambda: _env_int("LENS_TIMEOUT_S", 120))

    @property
    def demo_mode(self) -> bool:
        """Without a Gemini key the Lens answers from the browser's detection only."""
        return not self.gemini_api_key
