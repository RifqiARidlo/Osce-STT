"""Pengaturan provider STT/LLM dari web (berlaku tanpa restart). Dilindungi token akses yang sama."""
from __future__ import annotations

import asyncio
import time

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.api.deps import get_services
from app.core.providers import LlmProvider, SttProvider
from app.core.services import Services

router = APIRouter(prefix="/api/settings", tags=["pengaturan"])


class ProvidersIn(BaseModel):
    stt_provider: SttProvider | None = None
    groq_api_key: str | None = None      # kosong = tidak diubah, "-" = hapus
    groq_model: str | None = None
    llm_provider: LlmProvider | None = None
    ollama_model: str | None = None
    deepseek_api_key: str | None = None
    deepseek_model: str | None = None


def _view(svc: Services) -> dict:
    return {"config": svc.providers.masked(), "active": svc.providers.describe(),
            "gpu_swap_policy": svc.settings.gpu_swap_policy, "whisper_local": svc.settings.whisper_model}


@router.get("/providers")
def get_providers(svc: Services = Depends(get_services)) -> dict:
    return _view(svc)


@router.put("/providers")
def put_providers(payload: ProvidersIn, svc: Services = Depends(get_services)) -> dict:
    svc.update_providers(payload.model_dump(exclude_none=True))
    return _view(svc)


class TestIn(BaseModel):
    target: str  # "stt" | "llm"


@router.post("/providers/test")
async def test_provider(payload: TestIn, svc: Services = Depends(get_services)) -> dict:
    if payload.target not in ("stt", "llm"):
        raise HTTPException(400, "target harus 'stt' atau 'llm'.")

    def run() -> dict:
        t0 = time.perf_counter()
        if payload.target == "llm":
            if not svc.ctx.has_llm:
                return {"ok": False, "detail": "LLM = none"}
            with svc.ctx.slot.use("llm") as llm:
                out = llm.chat("Jawab sangat singkat.", [{"role": "user", "content": "Balas dengan kata: siap"}],
                               temperature=0, max_tokens=10)
                name = getattr(llm, "name", "llm")
            return {"ok": True, "detail": f"{name} menjawab: {out[:60]!r}", "seconds": round(time.perf_counter() - t0, 2)}
        with svc.ctx.slot.use("asr") as asr:
            tone = (0.05 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
            asr.transcribe(tone)
            name = getattr(asr, "model_name", "asr")
        return {"ok": True, "detail": f"{name} siap (uji 1 detik audio)", "seconds": round(time.perf_counter() - t0, 2)}

    try:
        return await asyncio.to_thread(run)
    except Exception as exc:  # tampilkan pesan apa adanya di UI pengaturan
        return {"ok": False, "detail": str(exc)[:400]}
