"""Pilihan provider STT & LLM yang bisa diganti dari web tanpa restart server.

Default diambil dari `.env`/env (Settings). Perubahan dari halaman /settings disimpan ke
`runtime/provider_settings.json` (folder runtime/ di-.gitignore) dan menimpa default.
API key disimpan apa adanya di server, tetapi TIDAK pernah dikirim balik utuh ke browser (`masked()`).

Provider cloud (Groq, DeepSeek) mengirim audio/teks ke luar mesin: hanya untuk data fiktif.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import Settings

log = logging.getLogger(__name__)

SttProvider = Literal["local", "groq"]
LlmProvider = Literal["ollama", "deepseek", "llamacpp", "none"]
SECRET_FIELDS = ("groq_api_key", "deepseek_api_key")


class ProviderConfig(BaseModel):
    stt_provider: SttProvider = "local"
    groq_api_key: str = Field(default="", repr=False)
    groq_model: str = "whisper-large-v3-turbo"
    llm_provider: LlmProvider = "ollama"
    ollama_model: str = "qwen2.5:3b"
    deepseek_api_key: str = Field(default="", repr=False)
    deepseek_model: str = "deepseek-chat"


def mask_secret(value: str) -> str:
    if not value:
        return ""
    return f"{value[:3]}…{value[-4:]}" if len(value) > 10 else "…"


class ProviderStore:
    def __init__(self, path: Path, settings: Settings) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._defaults = ProviderConfig(
            stt_provider="local",
            groq_api_key=settings.groq_api_key,
            groq_model=settings.groq_model,
            llm_provider=settings.llm_backend,
            ollama_model=settings.ollama_model,
            deepseek_api_key=settings.deepseek_api_key,
            deepseek_model=settings.deepseek_model,
        )
        self._config = self._load()

    def _load(self) -> ProviderConfig:
        data = self._defaults.model_dump()
        if self.path.is_file():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                data.update({k: v for k, v in saved.items() if k in data})
            except (OSError, ValueError) as exc:
                log.warning("provider_settings.json tidak terbaca (%s); memakai default .env", exc)
        return ProviderConfig.model_validate(data)

    def get(self) -> ProviderConfig:
        with self._lock:
            return self._config.model_copy()

    def update(self, patch: dict[str, Any]) -> tuple[ProviderConfig, set[str]]:
        """Terapkan perubahan. Key rahasia kosong = tidak diubah; "-" = hapus key.

        Return (config baru, nama slot model yang harus dimuat ulang: {"asr","llm"}).
        """
        with self._lock:
            data = self._config.model_dump()
            for key, value in patch.items():
                if key not in data or value is None:
                    continue
                if key in SECRET_FIELDS:
                    value = str(value).strip()
                    if value == "":
                        continue
                    if value == "-":
                        value = ""
                data[key] = value
            new = ProviderConfig.model_validate(data)
            old = self._config
            changed: set[str] = set()
            if (new.stt_provider, new.groq_api_key, new.groq_model) != (old.stt_provider, old.groq_api_key, old.groq_model):
                changed.add("asr")
            if (new.llm_provider, new.ollama_model, new.deepseek_api_key, new.deepseek_model) != (
                    old.llm_provider, old.ollama_model, old.deepseek_api_key, old.deepseek_model):
                changed.add("llm")
            self._config = new
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(new.model_dump(), indent=2), encoding="utf-8")
            return new.model_copy(), changed

    def masked(self) -> dict[str, Any]:
        cfg = self.get().model_dump()
        for key in SECRET_FIELDS:
            cfg[key] = mask_secret(cfg[key])
        return cfg

    def describe(self) -> dict[str, str]:
        c = self.get()
        stt = "whisper-lokal" if c.stt_provider == "local" else f"groq:{c.groq_model}"
        llm = {"ollama": f"ollama:{c.ollama_model}", "deepseek": f"deepseek:{c.deepseek_model}",
               "llamacpp": "llamacpp", "none": "none"}[c.llm_provider]
        return {"stt": stt, "llm": llm}
