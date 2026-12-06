"""STT cloud lewat Groq (Whisper large-v3 / large-v3-turbo, API OpenAI-compatible).

Antarmuka sama dengan `WhisperASR.transcribe` -> bisa dipakai pipeline rekam (Mode A) dan simulasi.
- Mode A butuh timestamp per kata: diminta `timestamp_granularities[]=word`. Bila respons tidak memuat
  `words`, kata dibagi rata di dalam durasi tiap segmen (perkiraan, ditandai probability 0.5).
- Batas ukuran file Groq -> audio dipotong per CHUNK_S detik, timestamp digeser.
- Free tier Groq dibatasi request/menit (20 RPM saat diuji 2026-12-06). HTTP 429 ditunggu sesuai
  `retry-after` / "try again in Xs" lalu diulang, maks RATE_LIMIT_MAX_WAIT_S total, agar satu giliran
  simulasi tidak langsung gagal saat beberapa mahasiswa bicara bersamaan.
Audio dikirim ke server Groq (tidak offline): hanya untuk data fiktif.
"""
from __future__ import annotations

import io
import json
import logging
import math
import re
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np

from app.schemas.pipeline import Word

log = logging.getLogger(__name__)

SR = 16000
CHUNK_S = 600  # 10 menit WAV 16 kHz mono 16-bit ≈ 19 MB (di bawah batas upload Groq)
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class SttError(RuntimeError):
    pass


def wav_bytes(audio: np.ndarray, sr: int = SR) -> bytes:
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _multipart(fields: list[tuple[str, str]], file_bytes: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                 f"Content-Type: audio/wav\r\n\r\n".encode() + file_bytes + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


RATE_LIMIT_MAX_WAIT_S = 20.0


class _RateLimited(Exception):
    def __init__(self, retry_after: float, detail: str) -> None:
        super().__init__(detail)
        self.retry_after, self.detail = retry_after, detail


def _retry_after(header: str | None, detail: str) -> float:
    """Detik tunggu dari header `retry-after` atau pesan "Please try again in 3.5s"/"in 1m2s"."""
    try:
        if header:
            return float(header)
    except ValueError:
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", detail)
    return (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else 3.0


class GroqASR:
    def __init__(self, api_key: str, model: str = "whisper-large-v3-turbo", language: str = "id",
                 timeout_s: int = 120, url: str = GROQ_URL) -> None:
        if not api_key:
            raise SttError("API key Groq belum diisi (halaman Pengaturan).")
        self._api_key = api_key
        self.model_name = f"groq:{model}"
        self.model = model
        self.language = language
        self.timeout_s = timeout_s
        self.url = url

    def _request(self, audio: np.ndarray, prompt: str) -> dict:
        waited = 0.0
        while True:
            try:
                return self._request_once(audio, prompt)
            except _RateLimited as exc:
                delay = min(max(exc.retry_after, 1.0), RATE_LIMIT_MAX_WAIT_S - waited)
                if delay <= 0:
                    raise SttError(f"Groq rate limit (429) setelah menunggu {waited:.0f} s: {exc.detail}") from exc
                log.warning("Groq 429, tunggu %.1f s", delay)
                time.sleep(delay)
                waited += delay

    def _request_once(self, audio: np.ndarray, prompt: str) -> dict:
        fields = [("model", self.model), ("language", self.language), ("response_format", "verbose_json"),
                  ("temperature", "0"), ("timestamp_granularities[]", "word"),
                  ("timestamp_granularities[]", "segment")]
        if prompt:
            fields.append(("prompt", prompt))
        body, ctype = _multipart(fields, wav_bytes(audio))
        req = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Authorization": f"Bearer {self._api_key}", "Content-Type": ctype,
            "User-Agent": "osce-stt/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 429:
                raise _RateLimited(_retry_after(exc.headers.get("retry-after"), detail), detail) from exc
            raise SttError(f"Groq HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise SttError(f"Groq tidak dapat dihubungi: {exc}") from exc

    @staticmethod
    def _parse(data: dict, offset: float) -> list[Word]:
        words: list[Word] = []
        if data.get("words"):
            seg_prob = {}
            for seg in data.get("segments") or []:
                seg_prob[(seg.get("start", 0), seg.get("end", 0))] = math.exp(min(0.0, seg.get("avg_logprob", 0.0)))
            for w in data["words"]:
                text = str(w.get("word", "")).strip()
                if text:
                    start, end = float(w.get("start", 0)), float(w.get("end", 0))
                    prob = next((p for (s, e), p in seg_prob.items() if s <= start <= e), 0.9)
                    words.append(Word(start=offset + start, end=offset + end, text=text, probability=prob))
            return words
        for seg in data.get("segments") or []:  # fallback: kata dibagi rata dalam segmen
            toks = str(seg.get("text", "")).split()
            if not toks:
                continue
            s, e = float(seg.get("start", 0)), float(seg.get("end", 0))
            step = max(e - s, 0.01) / len(toks)
            for i, t in enumerate(toks):
                words.append(Word(start=offset + s + i * step, end=offset + s + (i + 1) * step, text=t, probability=0.5))
        if not words and str(data.get("text", "")).strip():
            toks = str(data["text"]).split()
            words = [Word(start=offset + i * 0.3, end=offset + (i + 1) * 0.3, text=t, probability=0.5)
                     for i, t in enumerate(toks)]
        return words

    def transcribe(self, audio: np.ndarray, initial_prompt: str = "") -> list[Word]:
        audio = np.asarray(audio, dtype=np.float32).ravel()
        words: list[Word] = []
        step = CHUNK_S * SR
        for i in range(0, max(audio.size, 1), step):
            chunk = audio[i: i + step]
            if chunk.size < SR // 4:  # < 0.25 s: tidak perlu dikirim
                continue
            words += self._parse(self._request(chunk, initial_prompt), offset=i / SR)
        return words

    def close(self) -> None:
        pass
