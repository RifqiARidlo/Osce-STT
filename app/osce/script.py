"""Format script soal OSCE terstruktur + loader folder `data/osce_scripts/<id>/script.json`.

Satu folder = satu station. Gambar diletakkan di folder yang sama dan dirujuk dengan nama file
relatif di `hasil[].gambar`. Loader memvalidasi schema dan keberadaan file gambar, sehingga kesalahan
nama file ketahuan saat server start / tombol "Muat ulang", bukan saat ujian berjalan.

Pembagian informasi (penting agar LLM pasien tidak membocorkan jawaban):
- `pasien`   -> SATU-SATUNYA bagian yang masuk ke prompt LLM pasien.
- `hasil`    -> hasil pemeriksaan/penunjang, hanya ditampilkan bila dipicu (peran penguji).
- `rubrik`, `kunci` -> hanya untuk evaluator di akhir sesi.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

log = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


class Identitas(BaseModel):
    nama: str
    usia: str
    jenis_kelamin: str
    pekerjaan: str = ""
    lainnya: dict[str, str] = Field(default_factory=dict)


class Fakta(BaseModel):
    topik: str
    jawaban: str


class Pasien(BaseModel):
    identitas: Identitas
    sikap: str = ""                 # bahasa tubuh + ekspresi
    cara_bicara: str = ""
    fakta: list[Fakta]              # jawaban baku anamnesis (hanya dibuka bila ditanya)
    negatif: list[str] = Field(default_factory=list)          # "TIDAK demam", dst.
    pertanyaan_wajib: list[str] = Field(default_factory=list)  # pertanyaan yang wajib diajukan pasien
    perilaku_wajib: list[str] = Field(default_factory=list)


class Hasil(BaseModel):
    """Hasil pemeriksaan yang diberikan 'penguji' bila mahasiswa memintanya."""
    id: str
    nama: str
    kategori: Literal["tanda_vital", "fisik", "penunjang", "prosedur"]
    isi: str
    gambar: list[str] = Field(default_factory=list)
    pemicu: list[str] = Field(default_factory=list)  # frasa (huruf kecil); salah satu cocok -> tampil


class Poin(BaseModel):
    id: str
    teks: str
    kata_kunci: list[str] = Field(default_factory=list)  # dipakai fallback tanpa LLM


class Kompetensi(BaseModel):
    id: str
    nama: str
    bobot: int = Field(ge=0)
    poin: list[Poin]
    # jumlah poin minimal untuk skor 1, 2, 3 (deskriptor rubrik 0-3)
    ambang: list[int] = Field(min_length=3, max_length=3)
    deskriptor: list[str] = Field(default_factory=list)  # teks skor 0..3 dari lembar rubrik
    catatan_penilai: str = ""

    @model_validator(mode="after")
    def _check_ambang(self) -> "Kompetensi":
        a = self.ambang
        if not (1 <= a[0] <= a[1] <= a[2] <= len(self.poin)):
            raise ValueError(f"ambang {a} harus naik dan <= jumlah poin ({len(self.poin)}) di kompetensi {self.id}")
        return self

    def skor(self, n_terpenuhi: int) -> int:
        return sum(n_terpenuhi >= t for t in self.ambang)


class Kunci(BaseModel):
    diagnosis_kerja: str
    diagnosis_banding: list[str] = Field(default_factory=list)
    tatalaksana: list[str] = Field(default_factory=list)
    edukasi: list[str] = Field(default_factory=list)


class OsceScript(BaseModel):
    id: str
    judul: str
    sistem: str
    waktu_menit: int = 15
    tingkat_skdi: str = ""
    skenario: str                    # dibacakan ke mahasiswa
    tugas: list[str]
    pasien: Pasien
    hasil: list[Hasil] = Field(default_factory=list)
    rubrik: list[Kompetensi]
    kunci: Kunci
    sumber: str = ""                 # dokumen asal
    status: Literal["draft", "final"] = "final"

    @model_validator(mode="after")
    def _unique_ids(self) -> "OsceScript":
        if not _ID_RE.match(self.id):
            raise ValueError("id hanya huruf kecil/angka/_/- (2-64 karakter)")
        hasil_ids = [h.id for h in self.hasil]
        poin_ids = [p.id for k in self.rubrik for p in k.poin]
        for name, ids in (("hasil", hasil_ids), ("poin rubrik", poin_ids), ("kompetensi", [k.id for k in self.rubrik])):
            dup = {i for i in ids if ids.count(i) > 1}
            if dup:
                raise ValueError(f"id {name} duplikat: {sorted(dup)}")
        return self

    def student_view(self) -> dict:
        """Yang boleh dilihat mahasiswa sebelum/saat ujian (tanpa fakta pasien, rubrik, kunci)."""
        return {"id": self.id, "judul": self.judul, "sistem": self.sistem, "waktu_menit": self.waktu_menit,
                "skenario": self.skenario, "tugas": self.tugas, "status": self.status,
                "pasien": {"nama": self.pasien.identitas.nama, "usia": self.pasien.identitas.usia,
                           "jenis_kelamin": self.pasien.identitas.jenis_kelamin},
                "hasil": [{"id": h.id, "nama": h.nama, "kategori": h.kategori} for h in self.hasil]}


class ScriptLibrary:
    """Memuat semua script valid dari folder. Script rusak dilaporkan di `errors`, tidak menghentikan server."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.scripts: dict[str, OsceScript] = {}
        self.folders: dict[str, Path] = {}
        self.errors: dict[str, str] = {}
        self.reload()

    def reload(self) -> dict:
        scripts, folders, errors = {}, {}, {}
        if self.root.is_dir():
            for path in sorted(self.root.glob("*/script.json")):
                folder = path.parent
                try:
                    script = OsceScript.model_validate(json.loads(path.read_text(encoding="utf-8")))
                    missing = [g for h in script.hasil for g in h.gambar if not (folder / g).is_file()]
                    if missing:
                        raise ValueError(f"file gambar tidak ditemukan di {folder.name}/: {missing}")
                    if script.id in scripts:
                        raise ValueError(f"id '{script.id}' sudah dipakai {folders[script.id].name}")
                    scripts[script.id] = script
                    folders[script.id] = folder
                except (ValueError, ValidationError, OSError) as exc:
                    errors[folder.name] = str(exc)[:600]
                    log.warning("Script OSCE %s tidak valid: %s", folder.name, str(exc)[:200])
        self.scripts, self.folders, self.errors = scripts, folders, errors
        return {"loaded": sorted(scripts), "errors": errors}

    def get(self, script_id: str) -> OsceScript:
        if script_id not in self.scripts:
            raise KeyError(script_id)
        return self.scripts[script_id]

    def image_path(self, script_id: str, filename: str) -> Path:
        script = self.get(script_id)
        allowed = {g for h in script.hasil for g in h.gambar}
        if filename not in allowed or Path(filename).suffix.lower() not in IMAGE_EXT:
            raise KeyError(filename)
        return self.folders[script_id] / filename
