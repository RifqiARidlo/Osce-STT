"""API simulasi OSCE: mahasiswa = dokter (push-to-talk / ketik), LLM = pasien, sistem = penguji."""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.deps import get_services, save_upload
from app.core.audio_io import SAMPLE_RATE, AudioLoadError, load_audio
from app.core.services import Services
from app.llm.backends import LLMError
from app.ml.audio_features import extract_segment_features
from app.ml.speaker_role import DoctorAnchor
from app.nlp.pii import scrub
from app.osce.engine import detect_triggers, draft_script_from_case, evaluate, patient_reply
from app.osce.script import Hasil, OsceScript
from app.pipeline.stage1_preprocess import spectral_gate
from app.pipeline.stt_groq import SttError

router = APIRouter(prefix="/api/sim", tags=["simulasi"])
MAX_TURN_MB = 20
MAX_TURN_S = 90


def _script(svc: Services, script_id: str) -> OsceScript:
    try:
        return svc.scripts.get(script_id)
    except KeyError:
        raise HTTPException(404, f"Script '{script_id}' tidak ditemukan / tidak valid.")


def _session(svc: Services, sid: str) -> dict:
    sess = svc.repo.get_sim_session(sid)
    if sess is None:
        raise HTTPException(404, "Sesi simulasi tidak ditemukan.")
    return sess


def _hasil_card(script_id: str, h: Hasil) -> dict:
    return {"id": h.id, "nama": h.nama, "kategori": h.kategori, "isi": h.isi,
            "gambar": [f"/api/sim/scripts/{script_id}/images/{g}" for g in h.gambar]}


# ------------------------------------------------------------------ scripts
@router.get("/scripts")
def list_scripts(svc: Services = Depends(get_services)) -> dict:
    return {"scripts": [s.student_view() for s in svc.scripts.scripts.values()], "errors": svc.scripts.errors,
            "folder": str(svc.scripts.root)}


@router.post("/scripts/reload")
def reload_scripts(svc: Services = Depends(get_services)) -> dict:
    return svc.scripts.reload()


@router.get("/scripts/{script_id}/images/{filename}")
def script_image(script_id: str, filename: str, svc: Services = Depends(get_services)) -> FileResponse:
    try:
        return FileResponse(svc.scripts.image_path(script_id, filename), headers={"Cache-Control": "no-store"})
    except KeyError:
        raise HTTPException(404, "Gambar tidak ditemukan.")


class GenerateIn(BaseModel):
    case_id: str


@router.post("/scripts/generate")
async def generate_script(payload: GenerateIn, svc: Services = Depends(get_services)) -> dict:
    """Draft script dari Bank Kasus (status 'draft', wajib direview dosen)."""
    case = svc.repo.get_case(payload.case_id)
    if case is None:
        raise HTTPException(404, "Kasus tidak ditemukan.")
    if not svc.ctx.has_llm:
        raise HTTPException(409, "LLM tidak aktif (Pengaturan).")
    script_id = f"draft_{re.sub(r'[^a-z0-9]', '', payload.case_id.lower())[:20]}"

    def run() -> OsceScript:
        with svc.ctx.slot.use("llm") as llm:
            return draft_script_from_case(case, llm, script_id)

    try:
        script = await asyncio.to_thread(run)
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    folder = svc.scripts.root / script_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
    svc.scripts.reload()
    return {"id": script_id, "folder": str(folder), "status": "draft"}


# ------------------------------------------------------------------ sesi
class SessionIn(BaseModel):
    script_id: str
    student_name: str = Field(min_length=1, max_length=100)
    doctor_id: str | None = None


def _session_view(svc: Services, sess: dict) -> dict:
    script = svc.scripts.scripts.get(sess["script_id"])
    out = {**sess, "script": script.student_view() if script else None}
    if script:
        out["revealed_cards"] = [_hasil_card(script.id, h) for h in script.hasil if h.id in sess["revealed"]]
    return out


@router.post("/sessions")
def create_session(payload: SessionIn, svc: Services = Depends(get_services)) -> dict:
    _script(svc, payload.script_id)
    if payload.doctor_id and svc.repo.get_doctor(payload.doctor_id) is None:
        raise HTTPException(404, "Profil suara tidak ditemukan.")
    sess = svc.repo.create_sim_session(payload.script_id, payload.student_name.strip(), payload.doctor_id,
                                       svc.providers.describe())
    return _session_view(svc, sess)


@router.get("/sessions")
def list_sessions(svc: Services = Depends(get_services)) -> list[dict]:
    return svc.repo.list_sim_sessions()


@router.get("/sessions/{sid}")
def get_session(sid: str, svc: Services = Depends(get_services)) -> dict:
    return _session_view(svc, _session(svc, sid))


def _voice_distance(audio: np.ndarray, anchor_path: str) -> float | None:
    """Jarak suara giliran ini ke profil enrollment (rata-rata |z|; makin kecil makin mirip)."""
    try:
        anchor = DoctorAnchor.load(Path(anchor_path))
        v = extract_segment_features(audio)
        z = np.clip(np.abs((v - anchor.mean) / anchor.scale), 0, 10)
        return round(float(z.mean()), 3)
    except Exception:  # fitur opsional: tidak boleh menggagalkan giliran
        return None


def _reveal(svc: Services, sess: dict, script: OsceScript, hits: list[Hasil], how: str) -> list[dict]:
    cards = []
    revealed = list(sess["revealed"])
    for h in hits:
        if h.id in revealed:
            continue
        revealed.append(h.id)
        card = _hasil_card(script.id, h)
        idx = svc.repo.add_sim_turn(sess["id"], "SISTEM", f"{h.nama}: {h.isi}", {"hasil_id": h.id, "how": how})
        cards.append({**card, "idx": idx})
    if cards:
        svc.repo.update_sim_session(sess["id"], revealed=revealed)
        sess["revealed"] = revealed
    return cards


@router.post("/sessions/{sid}/turn")
async def turn(sid: str, audio: UploadFile | None = File(None), text: str = Form(""),
               to: str = Form("pasien"), svc: Services = Depends(get_services)) -> dict:
    sess = _session(svc, sid)
    if sess["status"] != "active":
        raise HTTPException(409, "Sesi sudah selesai.")
    if to not in ("pasien", "penguji"):
        raise HTTPException(400, "to harus 'pasien' atau 'penguji'.")
    script = _script(svc, sess["script_id"])
    s = svc.settings
    path = None
    if audio is not None and audio.filename:
        path = await save_upload(audio, s.uploads_dir / f"sim_{sid}_{uuid.uuid4().hex[:8]}", MAX_TURN_MB)
    elif not text.strip():
        raise HTTPException(400, "Kirim audio atau teks.")

    def run() -> dict:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        meta: dict = {"to": to, "mode": "text"}
        student_text = text.strip()
        if path is not None:
            try:
                raw = load_audio(path, max_minutes=MAX_TURN_S / 60)
            finally:
                path.unlink(missing_ok=True)  # audio giliran tidak disimpan
            if raw.size < SAMPLE_RATE * 0.3:
                raise HTTPException(400, "Rekaman terlalu pendek. Tahan tombol selama berbicara.")
            clean = spectral_gate(raw) if s.denoise else raw
            with svc.ctx.slot.use("asr") as asr:
                words = asr.transcribe(clean, svc.ctx.glossary_prompt)
                meta["stt"] = getattr(asr, "model_name", "asr")
            student_text = " ".join(w.text for w in words).strip()
            timings["stt"] = round(time.perf_counter() - t0, 2)
            meta.update(mode="voice", audio_s=round(raw.size / SAMPLE_RATE, 1))
            if sess["doctor_id"]:
                doc = svc.repo.get_doctor(sess["doctor_id"])
                if doc:
                    meta["voice_distance"] = _voice_distance(raw, doc["anchor_path"])
            if not student_text:
                return {"student": None, "cards": [], "patient": None, "timings": timings,
                        "warning": "Tidak ada ucapan yang terdengar. Coba lagi lebih dekat ke mikrofon."}
        student_text, pii = scrub(student_text)
        if pii:
            meta["pii"] = pii
        label, conf, _probs, src = svc.ctx.intent_clf.predict([student_text], ["DOKTER"])[0]
        meta.update(intent=label, intent_conf=round(conf, 3), intent_src=src)
        idx = svc.repo.add_sim_turn(sid, "MAHASISWA", student_text, meta)
        student = {"idx": idx, "speaker": "MAHASISWA", "text": student_text, "meta": meta}

        cards = _reveal(svc, sess, script, detect_triggers(script, student_text, set(sess["revealed"])), "otomatis")

        patient = None
        if to == "pasien":
            t1 = time.perf_counter()
            if svc.ctx.has_llm:
                turns = svc.repo.get_sim_session(sid)["turns"]
                try:
                    with svc.ctx.slot.use("llm") as llm:
                        reply = patient_reply(llm, script, turns)
                        llm_name = getattr(llm, "name", "llm")
                except LLMError as exc:
                    reply, llm_name = f"(LLM gagal: {exc})", "error"
            else:
                reply, llm_name = "(LLM tidak aktif: pilih provider LLM di halaman Pengaturan)", "none"
            timings["llm"] = round(time.perf_counter() - t1, 2)
            pidx = svc.repo.add_sim_turn(sid, "PASIEN", reply, {"llm": llm_name})
            patient = {"idx": pidx, "speaker": "PASIEN", "text": reply, "meta": {"llm": llm_name}}
        timings["total"] = round(time.perf_counter() - t0, 2)
        return {"student": student, "cards": cards, "patient": patient, "timings": timings}

    try:
        return await asyncio.to_thread(run)
    except (AudioLoadError, SttError) as exc:
        raise HTTPException(502 if isinstance(exc, SttError) else 400, str(exc))


class RevealIn(BaseModel):
    hasil_id: str


@router.post("/sessions/{sid}/reveal")
def reveal(sid: str, payload: RevealIn, svc: Services = Depends(get_services)) -> dict:
    sess = _session(svc, sid)
    script = _script(svc, sess["script_id"])
    hits = [h for h in script.hasil if h.id == payload.hasil_id]
    if not hits:
        raise HTTPException(404, "Hasil pemeriksaan tidak ada di script.")
    return {"cards": _reveal(svc, sess, script, hits, "manual")}


@router.post("/sessions/{sid}/finish")
async def finish(sid: str, svc: Services = Depends(get_services)) -> dict:
    sess = _session(svc, sid)
    script = _script(svc, sess["script_id"])

    def run() -> dict:
        if svc.ctx.has_llm:
            with svc.ctx.slot.use("llm") as llm:
                return evaluate(script, sess["turns"], llm)
        return evaluate(script, sess["turns"], None)

    evaluation = await asyncio.to_thread(run)
    svc.repo.update_sim_session(sid, status="finished", evaluation=evaluation)
    return _session_view(svc, _session(svc, sid))
