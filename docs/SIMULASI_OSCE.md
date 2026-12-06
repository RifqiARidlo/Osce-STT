# SIMULASI OSCE — pasien virtual, hasil terpicu, penilaian rubrik

Mode baru di samping "Rekam Sesi": **mahasiswa berperan sebagai dokter, LLM berperan sebagai pasien
standar**, dan sistem berperan sebagai penguji. Penguji di sini berarti dua hal: memberi hasil
pemeriksaan/gambar saat diminta, dan menilai dengan rubrik di akhir sesi.

Halaman: **`/sim`** (Simulasi OSCE) dan **`/settings`** (Pengaturan provider STT/LLM).

---

## 1. Siklus lengkap ("pipeline panjang")

```
[A] Rekam Sesi (mode lama) ── review & verifikasi ──► Bank Kasus (/cases)
                                                         │ tombol "Buat script soal OSCE (draft, LLM)"
[docx soal dosen] ── scripts/convert_osce_docx.py ──►   ▼
                                               data/osce_scripts/<id>/script.json  (draft → review dosen → final)
                                                         │
[C] Simulasi (/sim):  pilih script → mahasiswa push-to-talk ─► STT ─► PII scrub ─► ML-2 intent
                                                                   ├─► pemicu hasil/gambar (aturan)
                                                                   └─► LLM pasien (bila bicara ke pasien)
                      "Selesai & Nilai" ─► LLM menilai tiap poin rubrik + sumber ─► skor 0–3 × bobot
```

Ketiga mode memakai komponen bersama (STT, LLM, PII scrub, ML-2, database). Mereka tidak dijadikan satu
proses besar karena kebutuhan waktunya berbeda:
- Rekam Sesi boleh diproses beberapa menit di antrean.
- Simulasi harus menjawab dalam hitungan detik per giliran.

---

## 2. Cara pakai (mahasiswa/penguji)

1. **Pengaturan** (`/settings`), sekali saja: pilih STT dan LLM, isi API key bila memakai cloud, lalu
   klik **Tes STT** / **Tes LLM**.
2. (Opsional) **Enrollment Suara**: rekam 1–3 kalimat (minimal ±8 detik ucapan). Profil ini dipakai
   untuk menandai giliran yang suaranya jauh dari profil, misalnya bila penguji ikut bicara.
3. **Simulasi OSCE** (`/sim`): pilih script, isi nama mahasiswa, klik **Mulai simulasi**.
   - Skenario dan tugas tampil di kiri, timer menghitung mundur sesuai `waktu_menit`.
   - **Tahan tombol 🎙 (atau tahan Spasi) selama berbicara**, lalu lepas. Ucapan dikirim, ditranskrip,
     dan pasien menjawab dalam bentuk teks.
   - Pilih **"Bicara kepada: Penguji"** untuk meminta hasil pemeriksaan, menyampaikan diagnosis, atau
     interpretasi. Pasien tidak menjawab giliran yang ditujukan ke penguji.
   - Kotak ketik dipakai untuk **resep**, atau untuk menguji tanpa mikrofon (Ctrl+Enter = kirim).
   - **Tindakan fisik diverbalisasikan**, misalnya "Saya palpasi iktus kordis…". Penilaian otomatis
     hanya bisa melihat ucapan.
   - Hasil pemeriksaan muncul otomatis sebagai kartu "Penguji" (teks + gambar, klik gambar untuk
     memperbesar). Tombol di panel "Hasil pemeriksaan" adalah cadangan manual.
4. **Selesai & Nilai**: muncul skor per kompetensi (0–3), bobot, poin ✓/✗, dan nilai tertimbang.
   Klik chip `#n` untuk melompat ke kalimat yang menjadi bukti.
5. Riwayat semua sesi ada di halaman awal `/sim`, dan bisa dibuka ulang.

---

## 3. Provider STT & LLM (bisa diganti tanpa restart)

| | Lokal | Cloud (uji coba/demo cepat) |
|---|---|---|
| STT | Whisper `small` di GPU/CPU server | **Groq**: `whisper-large-v3-turbo` / `whisper-large-v3` |
| LLM | Ollama `qwen2.5:3b` (atau model lain) | **DeepSeek**: `deepseek-chat` |

- Pilihan disimpan di `runtime/provider_settings.json` dan menimpa default `.env`. API key tidak pernah
  dikirim balik utuh ke browser; yang tampil hanya versi tersamar `sk-…1234`. Isi `-` untuk menghapus key.
- Semua pemakai token akses bisa mengubah pengaturan ini. Ini sesuai keputusan: 1 akun admin, yang juga
  dokter/penguji, dan mahasiswa memakai token yang sama.
- **Provider cloud = sistem tidak offline.** Audio (Groq) atau teks (DeepSeek) dikirim ke server luar.
  Pakai hanya untuk skenario fiktif/soal latihan, dan sebutkan di laporan.
- Provider cloud tidak memakai VRAM. `GpuModelSlot` hanya saling melepas model yang benar-benar di GPU,
  jadi kombinasi Whisper lokal + DeepSeek tidak memuat ulang Whisper setiap giliran.
- Simulasi dengan dua model lokal: set `APP_GPU_SWAP_POLICY=coexist` di `.env` bila VRAM cukup
  (Whisper small + qwen2.5:3b ±4 GB di RTX 4050 6 GB). Dengan `swap`, setiap giliran memuat ulang model
  (+beberapa detik).
- Rekam Sesi (mode lama) juga memakai pilihan yang sama. Groq memberi timestamp per kata
  (`timestamp_granularities=word`); bila tidak tersedia, waktu kata diperkirakan dari segmen.
  `scripts/eval_wer.py` ikut memakai provider aktif, jadi WER Groq vs Whisper lokal bisa dibandingkan.

**Hasil uji 2026-12-06** (server lokal, audio TTS Microsoft Andika id-ID, bukan mikrofon asli):

| | Whisper small lokal (GPU) + DeepSeek | Groq `whisper-large-v3-turbo` + DeepSeek |
|---|---|---|
| STT per giliran | 0,23 s setelah termuat; pemuatan pertama 7–15 s | ±1,1 s stabil (jaringan), tanpa pemuatan |
| Balasan pasien | 0,7–2,1 s | 0,7–1,5 s |
| Penilaian 9 kompetensi | ±15 s | ±16 s |
| WER, 12 kalimat klinis (`eval_wer.py`) | 20,3% | 21,1% |

- WER keduanya setara pada audio TTS. Sebagian besar "salah" adalah format, bukan salah dengar:
  `miligram -> mg`, `dua belas -> 12`, `kordis -> cordis`.
- Salah dengar nyata pada keduanya: `lead -> lea/lehat`, `aVF -> nafe def`, `ST -> test T`.
- Audio TTS terlalu bersih untuk membedakan model. Perbedaan model kecil vs besar baru terlihat pada
  mikrofon asli (noise, logat, bicara cepat), jadi WER pada rekaman asli tetap perlu diukur.
- Penilaian LLM tidak sepenuhnya deterministik: transkrip identik pernah menghasilkan skor auskultasi
  3/3 dan 2/3 pada dua run.

---

## 4. Format script (`data/osce_scripts/<id>/script.json`)

Schema lengkap: `app/osce/script.py` (`OsceScript`). Contoh lengkap: `kardio_ima_inferior`,
`endokrin_ulkus_diabetikum`.

| Bagian | Isi | Siapa yang melihat |
|---|---|---|
| `skenario`, `tugas`, `waktu_menit` | Instruksi peserta | Mahasiswa |
| `pasien` | Identitas, sikap, cara bicara, `fakta` (topik → jawaban), `negatif` (jawab TIDAK), `pertanyaan_wajib`, `perilaku_wajib` | **Hanya** LLM pasien |
| `hasil[]` | Hasil pemeriksaan: `isi`, `gambar` (nama file di folder yang sama), `pemicu` (frasa huruf kecil) | Muncul bila dipicu |
| `rubrik[]` | Kompetensi: `bobot`, `poin[]` (+`kata_kunci` untuk fallback), `ambang` [skor1, skor2, skor3], `deskriptor` | Evaluator |
| `kunci` | Diagnosis kerja/banding, tatalaksana, edukasi | Evaluator |
| `status` | `draft` / `final` | Draft ditandai [DRAFT] di daftar |

**Kenapa dipisah:** LLM pasien hanya menerima `pasien`, sehingga kunci jawaban, rubrik, dan hasil lab
secara teknis tidak bisa bocor lewat jawaban pasien. Ini diuji di `tests/test_osce_sim.py`.

**Pemicu (`pemicu`):**
- Cocok bila frasa muncul utuh di ucapan mahasiswa, setelah huruf kecil dan tanda baca dibuang.
- Tambahkan ejaan yang sering salah dengar oleh ASR. Contoh: Whisper menulis "EKG" sebagai "GKG",
  sehingga pemicu EKG berisi `"ekg", "e k g", "gkg"`.
- Satu frasa umum seperti `"pemeriksaan fisik"` boleh dipasang di beberapa hasil sekaligus.

**Skor:** jumlah poin terpenuhi `n` → skor = jumlah ambang yang terlampaui (0–3).
- Contoh: anamnesis 10 poin dengan `ambang [1,4,8]` berarti 1–3 poin = 1, 4–7 = 2, 8–10 = 3. Ini sama
  dengan deskriptor rubrik.
- Nilai = Σ skor × bobot. Persen = nilai / (3 × Σ bobot).
- Deskriptor bersyarat ("ATAU", "DAN") dipetakan ke poin. Contoh: "EKG wajib untuk skor 3" ditulis
  sebagai poin + `catatan_penilai`. Hasilnya **perkiraan**, dan keputusan akhir tetap pada penguji.

---

## 5. Menambah soal baru dari .docx

```powershell
# 1) Ekstrak teks + gambar (deterministik). Gambar diberi nama gambar_01.png, ... dan
#    posisinya ditandai [GAMBAR: ...] di source.txt
.venv\Scripts\python scripts\convert_osce_docx.py "SOAL OSCE Baru.docx" --id respirasi_pneumonia
# 2) (opsional) draft script.json otomatis dengan LLM aktif (disarankan DeepSeek; model 3B lokal terlalu kecil
#    untuk dokumen ±25 ribu karakter)
.venv\Scripts\python scripts\convert_osce_docx.py "SOAL OSCE Baru.docx" --id respirasi_pneumonia --llm
```

3. **Review manual oleh dosen/kelompok:**
   - fakta pasien sesuai instruksi PS;
   - `pemicu` cukup lengkap;
   - gambar terpasang di hasil yang benar;
   - `ambang` sesuai deskriptor;
   - hapus gambar yang tidak dipakai (mis. denah ruangan).
4. Ubah `"status": "final"`, lalu klik **Muat ulang script** di `/sim`. Script rusak tampil sebagai
   pesan error merah; server tetap jalan.

Uji draft LLM 2026-12-06 pada soal Kardio:
- schema valid;
- EKG dan rontgen terpasang ke gambar yang benar;
- ambang rubrik diagnosis berbeda dari versi review manual.

Karena itu review tetap wajib.

**Dari Bank Kasus:** tombol "Buat script soal OSCE (draft, LLM)" di `/cases` menyusun draft dari kasus
terverifikasi (identitas pasien dibuat fiktif). Hasilnya disimpan ke `data/osce_scripts/draft_<id>/`
untuk direview dengan cara yang sama.

---

## 6. Data, privasi, dan keterbatasan

- Teks giliran mahasiswa melewati **PII scrub** sebelum disimpan. Audio giliran dihapus setelah STT.
  Tabel baru `sim_sessions` dan `sim_turns` bersifat aditif; tabel lama tidak berubah.
- Soal asli tidak di-commit (`.gitignore`). Salin `data/osce_scripts/` ke komputer lab secara manual.
- **Penilaian otomatis bukan pengganti penguji:**
  - tindakan fisik hanya dinilai dari verbalisasi;
  - LLM bisa salah menilai (setiap ✓ wajib menyebut giliran bukti, dan ✓ tanpa bukti valid dibatalkan);
  - penilaian berbasis kata kunci (fallback tanpa LLM) jauh lebih kasar.
- Balasan pasien berupa **teks** (belum TTS). Push-to-talk dipilih agar suara pasien/penguji tidak ikut
  terekam.
- Enrollment 1–3 kalimat lebih pendek dari desain anchor 15 s, jadi indikator "suara" per giliran
  hanya informatif.
