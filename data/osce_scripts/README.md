# data/osce_scripts — bank script soal OSCE (lokal)

Satu folder = satu station:
```
data/osce_scripts/
  kardio_ima_inferior/
    script.json            # wajib, format: app/osce/script.py (OsceScript)
    ekg_stemi_inferior.png # gambar yang dirujuk hasil[].gambar
    source.txt             # opsional: teks hasil konversi docx
```

Isi folder ini **tidak di-commit** (`.gitignore`), karena soal OSCE adalah materi ujian fakultas.
Untuk memindahkan ke komputer lab, salin folder secara manual (flashdisk/drive), lalu klik
"Muat ulang script" di halaman Simulasi OSCE.

Format, cara konversi dari .docx, dan alur review: [`docs/SIMULASI_OSCE.md`](../../docs/SIMULASI_OSCE.md).
