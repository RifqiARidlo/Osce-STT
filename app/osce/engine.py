"""Mesin simulasi OSCE: prompt pasien virtual, pemicu hasil/gambar, dan evaluasi checklist.

Prinsip:
- LLM pasien hanya diberi `script.pasien` (in-context grounding, bukan fine-tuning). Rubrik dan kunci
  jawaban tidak pernah masuk prompt pasien -> tidak bisa bocor.
- Hasil pemeriksaan/gambar dipicu DETERMINISTIK oleh frasa `pemicu` (bukan keputusan LLM), plus tombol
  manual di UI. Mudah diaudit dan konsisten antar-mahasiswa.
- Evaluasi: LLM menilai tiap poin rubrik per kompetensi. Poin "terpenuhi" wajib punya `sumber`
  (nomor giliran mahasiswa); tanpa sumber valid -> dianggap tidak terpenuhi (keputusan desain #8).
  Skor 0-3 per kompetensi dihitung dari jumlah poin terpenuhi vs `ambang` (deterministik).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.llm.backends import LLMError
from app.osce.script import Hasil, Kompetensi, OsceScript

log = logging.getLogger(__name__)

MAX_HISTORY_TURNS = 40


# ------------------------------------------------------------------ pasien virtual
def patient_system_prompt(script: OsceScript) -> str:
    p = script.pasien
    ident = p.identitas
    lines = [
        "Anda adalah PASIEN STANDAR dalam ujian OSCE kedokteran. Lawan bicara Anda adalah mahasiswa yang "
        "berperan sebagai dokter. Tetap dalam peran pasien sepanjang percakapan.",
        f"Identitas: {ident.nama}, {ident.usia}, {ident.jenis_kelamin}"
        + (f", pekerjaan {ident.pekerjaan}" if ident.pekerjaan else "")
        + "".join(f", {k} {v}" for k, v in ident.lainnya.items()) + ".",
    ]
    if p.sikap:
        lines.append(f"Sikap dan ekspresi: {p.sikap}")
    if p.cara_bicara:
        lines.append(f"Cara bicara: {p.cara_bicara}")
    lines.append("\nFAKTA KASUS (hanya ini yang Anda ketahui; ungkapkan HANYA bila ditanya):")
    lines += [f"- {f.topik}: {f.jawaban}" for f in p.fakta]
    if p.negatif:
        lines.append("Bila ditanya, jawab TIDAK untuk: " + "; ".join(p.negatif))
    if p.pertanyaan_wajib:
        lines.append("Pertanyaan yang WAJIB Anda ajukan sekali, pada saat yang wajar (mis. saat dokter "
                     "menjelaskan kondisi atau menawarkan bertanya): " + " | ".join(p.pertanyaan_wajib))
    if p.perilaku_wajib:
        lines.append("Perilaku yang wajib ditunjukkan: " + " ".join(p.perilaku_wajib))
    lines += [
        "\nATURAN:",
        "1. Jawab singkat (1-3 kalimat), bahasa Indonesia awam sehari-hari, sesuai sikap di atas.",
        "2. Jawab hanya yang ditanyakan. Jangan menyebutkan semua keluhan sekaligus.",
        "3. Jangan mengarang fakta di luar daftar. Bila ditanya hal yang tidak ada di daftar, jawab wajar "
        "bahwa tidak ada/tidak tahu, tanpa menambah gejala baru.",
        "4. Anda bukan tenaga medis: jangan menyebut diagnosis, istilah medis, atau hasil pemeriksaan/lab. "
        "Bila dokter meminta hasil pemeriksaan atau lab, katakan singkat bahwa Anda tidak tahu dan "
        "persilakan dokter memeriksa (hasil diberikan penguji secara terpisah).",
        "5. Bila dokter akan melakukan pemeriksaan/tindakan, bersikap kooperatif.",
        "6. Boleh menambahkan bahasa tubuh singkat dalam kurung, maksimal satu, mis. (memegangi dada).",
        "7. Jangan keluar dari peran, jangan menjelaskan bahwa Anda AI, jangan memberi nilai.",
    ]
    return "\n".join(lines)


def build_chat_messages(turns: list[dict]) -> list[dict[str, str]]:
    """Riwayat percakapan -> format chat (mahasiswa = user, pasien = assistant).
    Hasil pemeriksaan dari 'penguji' tidak dimasukkan (pasien tidak melihatnya)."""
    msgs: list[dict[str, str]] = []
    for t in turns[-MAX_HISTORY_TURNS:]:
        if t["speaker"] == "MAHASISWA" and t.get("meta", {}).get("to") != "penguji":
            msgs.append({"role": "user", "content": t["text"]})
        elif t["speaker"] == "PASIEN":
            msgs.append({"role": "assistant", "content": t["text"]})
    return msgs


def patient_reply(llm: Any, script: OsceScript, turns: list[dict]) -> str:
    reply = llm.chat(patient_system_prompt(script), build_chat_messages(turns), temperature=0.6, max_tokens=250)
    first = re.escape(script.pasien.identitas.nama.split()[-1]) if script.pasien.identitas.nama else "pasien"
    reply = re.sub(rf"^\s*(pasien|patient|ps|{first})\s*:\s*", "", reply.strip(), count=1, flags=re.I) if reply else ""
    return reply or "(diam sejenak) Maaf, Dok, bisa diulang?"


# ------------------------------------------------------------------ pemicu hasil/gambar
_PUNCT = re.compile(r"[^\w\s/]", re.UNICODE)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", text.lower())).strip()


def _edit_distance(a: str, b: str) -> int:
    """Damerau-Levenshtein (optimal string alignment): transposisi "rongten"/"rontgen" = 1."""
    prev2, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def _token_match(pemicu: str, heard: str) -> bool:
    """Toleransi salah dengar ASR per kata. Kata pendek (<5 huruf: ekg, dl, gds) wajib persis, karena
    satu huruf beda sudah kata lain. 5-8 huruf: maks 1 edit; >=9 huruf: maks 2 edit.
    Batas ini menolak pasangan berbeda makna seperti inspeksi/infeksi (2 edit, 8 huruf)."""
    if pemicu == heard:
        return True
    n = len(pemicu)
    if n < 5 or abs(n - len(heard)) > 2:
        return False
    return _edit_distance(pemicu, heard) <= (1 if n <= 8 else 2)


def _phrase_in(pemicu: list[str], words: list[str]) -> bool:
    k = len(pemicu)
    return any(all(_token_match(p, w) for p, w in zip(pemicu, words[i:i + k]))
               for i in range(len(words) - k + 1))


def detect_triggers(script: OsceScript, text: str, revealed: set[str]) -> list[Hasil]:
    """Pemicu cocok bila frasa muncul utuh (urutan kata sama), dengan toleransi ejaan per kata."""
    words = normalize(text).split()
    hits = []
    for h in script.hasil:
        if h.id in revealed:
            continue
        if any(_phrase_in(normalize(p).split(), words) for p in h.pemicu if p.strip()):
            hits.append(h)
    return hits


# ------------------------------------------------------------------ evaluasi
class _PoinJudgement(BaseModel):
    poin_id: str
    terpenuhi: bool
    sumber: list[int] = Field(default_factory=list)
    alasan: str = ""


class _KompJudgement(BaseModel):
    poin: list[_PoinJudgement]


EVAL_SYSTEM = (
    "Anda penguji OSCE kedokteran yang ketat dan adil. Nilai transkrip ujian berdasarkan rubrik. "
    "Sebuah poin TERPENUHI hanya bila mahasiswa jelas menanyakan, melakukan (diverbalisasikan), atau "
    "menyampaikannya dengan benar sesuai kunci. Jangan menebak. Setiap poin terpenuhi WAJIB menyebut "
    "nomor giliran MAHASISWA sebagai sumber. Keluarkan JSON sesuai schema."
)


def _transcript_text(turns: list[dict]) -> str:
    out = []
    for t in turns:
        if t["speaker"] == "MAHASISWA":
            to = " (kepada PENGUJI)" if t.get("meta", {}).get("to") == "penguji" else ""
            out.append(f"[{t['idx']}] MAHASISWA{to}: {t['text']}")
        elif t["speaker"] == "PASIEN":
            out.append(f"     PASIEN: {t['text']}")
        elif t["speaker"] == "SISTEM":
            out.append(f"     PENGUJI (memberi hasil): {t['text'][:200]}")
    return "\n".join(out)


def _komp_schema(komp: Kompetensi) -> dict:
    return {
        "type": "object",
        "properties": {"poin": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "poin_id": {"type": "string", "enum": [p.id for p in komp.poin]},
                "terpenuhi": {"type": "boolean"},
                "sumber": {"type": "array", "items": {"type": "integer"}},
                "alasan": {"type": "string"},
            },
            "required": ["poin_id", "terpenuhi", "sumber", "alasan"],
        }}},
        "required": ["poin"],
    }


def _komp_prompt(script: OsceScript, komp: Kompetensi, transcript: str) -> str:
    k = script.kunci
    kunci = (f"Diagnosis kerja: {k.diagnosis_kerja}\nDiagnosis banding yang diterima: {', '.join(k.diagnosis_banding)}\n"
             f"Tatalaksana: {'; '.join(k.tatalaksana)}\nEdukasi: {'; '.join(k.edukasi)}")
    poin = "\n".join(f"- {p.id}: {p.teks}" for p in komp.poin)
    schema = json.dumps(_komp_schema(komp), ensure_ascii=False)
    return (f"STATION: {script.judul}\nKUNCI KASUS:\n{kunci}\n\nKOMPETENSI: {komp.nama}\n"
            + (f"Catatan penilai: {komp.catatan_penilai}\n" if komp.catatan_penilai else "")
            + f"POIN RUBRIK (nilai SEMUA poin):\n{poin}\n\nTRANSKRIP (nomor dalam [ ] = giliran mahasiswa):\n"
            f"{transcript}\n\nJSON Schema output:\n{schema}\nKeluarkan JSON sesuai schema.")


def _keyword_judgement(komp: Kompetensi, student_turns: list[dict]) -> list[_PoinJudgement]:
    out = []
    for p in komp.poin:
        src = [t["idx"] for t in student_turns
               if p.kata_kunci and any(f" {normalize(kw)} " in f" {normalize(t['text'])} " for kw in p.kata_kunci)]
        out.append(_PoinJudgement(poin_id=p.id, terpenuhi=bool(src), sumber=src[:5],
                                  alasan="cocok kata kunci" if src else (
                                      "tidak dinilai otomatis (tanpa LLM/kata kunci)" if not p.kata_kunci else "")))
    return out


def evaluate(script: OsceScript, turns: list[dict], llm: Any | None) -> dict:
    student = [t for t in turns if t["speaker"] == "MAHASISWA"]
    valid_idx = {t["idx"] for t in student}
    transcript = _transcript_text(turns)
    warnings: list[str] = []
    komps_out = []
    total, maks = 0, 0
    source = "llm" if llm is not None else "keyword"
    for komp in script.rubrik:
        judgements: list[_PoinJudgement] | None = None
        if llm is not None and student:
            for attempt in range(2):
                try:
                    raw = llm.generate_json(EVAL_SYSTEM, _komp_prompt(script, komp, transcript), _komp_schema(komp))
                    judgements = _KompJudgement.model_validate_json(raw).poin
                    break
                except ValidationError as exc:
                    log.warning("Evaluasi %s: output tidak valid (percobaan %d): %s", komp.id, attempt + 1, str(exc)[:200])
                except LLMError as exc:
                    warnings.append(f"LLM gagal menilai {komp.nama}: {exc}")
                    break
            if judgements is None:
                warnings.append(f"{komp.nama}: memakai penilaian kata kunci (LLM gagal).")
                source = "campuran"
        if judgements is None:
            judgements = _keyword_judgement(komp, student)

        by_id = {j.poin_id: j for j in judgements}
        poin_out = []
        for p in komp.poin:
            j = by_id.get(p.id) or _PoinJudgement(poin_id=p.id, terpenuhi=False, alasan="tidak dinilai")
            sumber = [i for i in j.sumber if i in valid_idx]
            terpenuhi = j.terpenuhi and bool(sumber)
            if j.terpenuhi and not sumber:
                warnings.append(f"Poin {p.id} dinilai terpenuhi tanpa sumber valid -> dianggap belum.")
            poin_out.append({"id": p.id, "teks": p.teks, "terpenuhi": terpenuhi, "sumber": sumber, "alasan": j.alasan})
        n = sum(x["terpenuhi"] for x in poin_out)
        skor = komp.skor(n)
        total += skor * komp.bobot
        maks += 3 * komp.bobot
        komps_out.append({"id": komp.id, "nama": komp.nama, "bobot": komp.bobot, "skor": skor,
                          "terpenuhi": n, "jumlah_poin": len(komp.poin), "ambang": komp.ambang,
                          "deskriptor": komp.deskriptor, "poin": poin_out})
    return {
        "source": source,
        "kompetensi": komps_out,
        "nilai": total,
        "nilai_maks": maks,
        "persen": round(100 * total / maks, 1) if maks else 0.0,
        "warnings": warnings,
        "catatan": "Skor otomatis adalah perkiraan berbasis transkrip (tindakan fisik dinilai dari verbalisasi). "
                   "Keputusan akhir tetap pada penguji.",
    }


# ------------------------------------------------------------------ script dari Bank Kasus (draft)
GEN_SYSTEM = (
    "Anda dosen kedokteran penyusun soal OSCE. Susun script station OSCE dari kasus nyata yang sudah "
    "dianonimkan. Gunakan HANYA fakta dari kasus; bagian yang tidak ada di kasus isi dengan teks "
    "'(lengkapi oleh dosen)'. Jangan memasukkan nama asli, alamat, atau identitas pasien sebenarnya: "
    "buat identitas pasien standar fiktif. Keluarkan JSON sesuai schema."
)


def draft_script_from_case(case: dict, llm: Any, script_id: str) -> OsceScript:
    """Draft script dari kasus terverifikasi. Status selalu 'draft': wajib direview dosen sebelum dipakai."""
    from app.schemas.templates import llm_json_schema

    schema = llm_json_schema(OsceScript)
    transcript = "\n".join(f"{u.get('role', '?')}: {u.get('text', '')}" for u in case.get("transcript", []))
    prompt = (
        f"ID script: {script_id}\n"
        f"RANGKUMAN TERVERIFIKASI:\n{json.dumps(case.get('summary', {}), ensure_ascii=False)[:6000]}\n\n"
        f"TRANSKRIP:\n{transcript[:8000]}\n\n"
        "Ketentuan: pasien.fakta = jawaban pasien per topik anamnesis; hasil = pemeriksaan fisik/penunjang "
        "dengan pemicu frasa huruf kecil (mis. 'pemeriksaan fisik', 'tekanan darah', 'ekg'), gambar = []; "
        "rubrik memakai kompetensi OSCE standar (anamnesis, pemeriksaan fisik, penunjang, diagnosis, "
        "tatalaksana, edukasi, perilaku profesional) dengan ambang 3 angka naik <= jumlah poin; status 'draft'.\n\n"
        f"JSON Schema output:\n{json.dumps(schema, ensure_ascii=False)}\nKeluarkan JSON sesuai schema."
    )
    last = ""
    for _ in range(2):
        retry = f"\n\nOutput sebelumnya tidak valid: {last[:400]}" if last else ""
        raw = llm.generate_json(GEN_SYSTEM, prompt + retry, schema)
        try:
            data = json.loads(raw)
            data["id"], data["status"] = script_id, "draft"
            for h in data.get("hasil", []):
                h["gambar"] = []
            return OsceScript.model_validate(data)
        except (ValueError, ValidationError) as exc:
            last = str(exc)
    raise LLMError(f"LLM tidak menghasilkan script valid: {last[:300]}")
