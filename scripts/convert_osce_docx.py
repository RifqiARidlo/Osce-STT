"""Konversi soal OSCE .docx -> folder script terstruktur `data/osce_scripts/<id>/`.

Tahap 1 (deterministik, selalu): ekstrak teks berurutan (paragraf + tabel) ke `source.txt` dan semua
gambar ke `gambar_XX.<ext>`. Posisi gambar ditandai `[GAMBAR: gambar_XX.png]` di teks, sehingga dosen
tahu gambar mana milik pemeriksaan apa.
Tahap 2 (opsional, --llm): LLM aktif (Pengaturan web / .env) menyusun draft `script.json` dari
`source.txt`. Hasil SELALU status "draft" dan wajib direview manusia: cek fakta pasien, pemicu, ambang
rubrik, dan pasangkan nama file gambar ke `hasil[].gambar`. Setelah benar, ubah status ke "final".

Contoh:
    python scripts/convert_osce_docx.py "SOAL OSCE Cardio.docx" --id kardio_baru
    python scripts/convert_osce_docx.py "SOAL OSCE Cardio.docx" --id kardio_baru --llm
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extract_docx(docx: Path, out_dir: Path) -> tuple[str, list[str]]:
    """Return (teks dengan penanda gambar, daftar file gambar). Tanpa dependency python-docx."""
    import xml.etree.ElementTree as ET

    z = zipfile.ZipFile(docx)
    rels_xml = z.read("word/_rels/document.xml.rels").decode("utf-8")
    rels = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="(media/[^"]+)"', rels_xml))
    root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(f"{W_NS}body")
    images: list[str] = []
    media_to_name: dict[str, str] = {}
    lines: list[str] = []

    def para_text(p) -> str:
        parts = []
        for node in p.iter():
            if node.tag == f"{W_NS}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{W_NS}tab":
                parts.append("\t")
            elif node.tag.endswith("}blip"):
                rid = next((v for k, v in node.attrib.items() if k.endswith("}embed")), None)
                media = rels.get(rid or "")
                if media:
                    if media not in media_to_name:
                        name = f"gambar_{len(images) + 1:02d}{Path(media).suffix.lower()}"
                        (out_dir / name).write_bytes(z.read(f"word/{media}"))
                        images.append(name)
                        media_to_name[media] = name
                    parts.append(f" [GAMBAR: {media_to_name[media]}] ")
        return "".join(parts).strip()

    for block in body:
        if block.tag == f"{W_NS}p":
            lines.append(para_text(block))
        elif block.tag == f"{W_NS}tbl":
            for row in block.iter(f"{W_NS}tr"):
                cells = [" / ".join(filter(None, (para_text(p) for p in cell.iter(f"{W_NS}p"))))
                         for cell in row.iter(f"{W_NS}tc")]
                lines.append(" | ".join(c for c in cells if c))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    return text, images


SYSTEM = (
    "Anda dosen kedokteran yang mengubah lembar soal OSCE menjadi data terstruktur. Salin fakta apa adanya "
    "dari dokumen, jangan mengarang. Bagian yang tidak ada di dokumen isi '(lengkapi oleh dosen)'. "
    "Keluarkan JSON sesuai schema."
)


def draft_with_llm(source: str, script_id: str, images: list[str]) -> dict:
    from app.config import get_settings
    from app.core.services import _model_factories
    from app.osce.script import OsceScript
    from app.schemas.templates import llm_json_schema

    schema = llm_json_schema(OsceScript)
    prompt = (
        f"ID script: {script_id}\nFile gambar tersedia: {images}\n"
        "Ketentuan: pasien = HANYA bagian instruksi pasien standar (identitas, sikap, fakta per topik, jawaban "
        "'TIDAK' masuk negatif, pertanyaan wajib PS). hasil = tiap hasil pemeriksaan fisik/penunjang yang diberikan "
        "penguji, dengan pemicu frasa huruf kecil yang mungkin diucapkan mahasiswa, dan gambar = nama file dari "
        "penanda [GAMBAR: ...] terdekat (kosongkan bila ragu). rubrik = tiap kompetensi pada tabel penilaian: "
        "bobot dari kolom BOBOT, poin dari daftar poin skor 3, ambang = jumlah poin minimal untuk skor 1/2/3 dari "
        "deskriptor, deskriptor = teks skor 0..3. kunci = diagnosis kerja, banding, tatalaksana, edukasi. "
        f"status 'draft'.\n\nDOKUMEN:\n{source[:30000]}\n\nJSON Schema output:\n"
        f"{json.dumps(schema, ensure_ascii=False)}\nKeluarkan JSON sesuai schema."
    )
    llm = _model_factories(get_settings())["llm"]()
    if hasattr(llm, "max_tokens"):
        llm.max_tokens = 8192  # satu script penuh ±5-6 ribu token (DeepSeek maks 8K output)
    try:
        raw = llm.generate_json(SYSTEM, prompt, schema)
    finally:
        llm.close()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(f"Output LLM bukan JSON utuh (terpotong?): {exc}") from exc
    data["id"], data["status"] = script_id, "draft"
    for h in data.get("hasil", []):
        h["gambar"] = [g for g in h.get("gambar", []) if g in images]
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--id", required=True, help="id script: huruf kecil/angka/_/-, mis. kardio_ima_inferior")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "osce_scripts")
    ap.add_argument("--llm", action="store_true", help="susun draft script.json dengan LLM aktif")
    ap.add_argument("--force", action="store_true", help="timpa script.json yang sudah ada")
    args = ap.parse_args()
    if not re.match(r"^[a-z0-9][a-z0-9_-]{1,63}$", args.id):
        sys.exit("--id hanya huruf kecil/angka/_/- (2-64 karakter)")

    folder = args.out / args.id
    folder.mkdir(parents=True, exist_ok=True)
    text, images = extract_docx(args.docx, folder)
    (folder / "source.txt").write_text(text, encoding="utf-8")
    print(f"Teks: {folder / 'source.txt'} ({len(text)} karakter), gambar: {images}")

    if args.llm:
        target = folder / "script.json"
        if target.exists() and not args.force:
            sys.exit(f"{target} sudah ada. Pakai --force untuk menimpa.")
        from pydantic import ValidationError

        from app.osce.script import OsceScript
        try:
            data = draft_with_llm(text, args.id, images)
        except RuntimeError as exc:
            sys.exit(f"Draft LLM gagal: {exc}. Tulis script.json manual dari source.txt.")
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            OsceScript.model_validate(data)
            print(f"Draft valid: {target}. Review manual lalu ubah status ke 'final'.")
        except ValidationError as exc:
            print(f"Draft tersimpan tetapi BELUM valid (perbaiki manual):\n{exc}")
    else:
        print("Langkah berikutnya: tulis script.json (lihat contoh di data/osce_scripts/*/script.json) "
              "atau jalankan ulang dengan --llm untuk draft otomatis.")


if __name__ == "__main__":
    main()
