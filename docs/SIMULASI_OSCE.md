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

| | Lokal | Cloud |
|---|---|---|
| STT | Whisper `small` di GPU/CPU server (faster-whisper) | **Groq**: `whisper-large-v3` (default) / `whisper-large-v3-turbo` |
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
- **Rate limit Groq free tier: 20 request/menit** (teramati 2026-12-06, HTTP 429). Satu giliran suara
  = 1 request. `GroqASR` menunggu sesuai `retry-after` lalu mengulang (maks 20 s), jadi giliran
  melambat tetapi tidak gagal. Lebih dari ±3 mahasiswa aktif bersamaan → perlu tier berbayar atau
  STT lokal.

### 3.1 Hasil uji 2026-12-06 (bahan diskusi)

Kondisi: server lokal RTX 4050 6 GB, audio **TTS** Microsoft Andika id-ID (bukan mikrofon asli),
12 kalimat klinis / 128 kata, spectral gating aktif. WER dihitung `scripts/eval_wer.py` setelah
normalisasi format: `tiga ratus dua puluh miligram` = `320mg`, `dua belas` = `12`.

| STT | WER | STT per giliran | Catatan |
|---|---|---|---|
| **Groq `whisper-large-v3` + glossary** | **6,2%** (8/128) | ±0,9 s | Terbaik |
| Groq `whisper-large-v3` tanpa glossary | 11,7% | ±0,9 s | Glossary memangkas error ±separuh |
| Groq `whisper-large-v3-turbo` + glossary | 12,5% | ±0,8–1,1 s | Default lama |
| Whisper `small` lokal + glossary | 11,7% | 0,23 s setelah termuat; pemuatan pertama 7–15 s | Tanpa internet |

| LLM (DeepSeek `deepseek-chat`) | Waktu |
|---|---|
| Balasan pasien | 0,7–2,1 s |
| Penilaian 9 kompetensi | ±15–16 s |

Total satu giliran suara (Groq + DeepSeek): ±2–2,5 s.

Interpretasi:
- Error yang tersisa sebagian ejaan (`kordis -> cordis`, `iktus -> ictus`). Salah dengar nyata:
  `lead -> lea/layout`, `aVF`, `ST -> test`. Pemicu hasil kini toleran ejaan per kata (1 edit untuk kata
  5–8 huruf, 2 edit untuk ≥9 huruf; kata <5 huruf seperti `ekg` wajib persis), jadi `rongten torax`
  tetap memicu rontgen. `inspeksi`/`infeksi` sengaja tidak dianggap sama.
- Audio TTS bersih dan seragam. Angka ini **batas atas** akurasi; pada mikrofon asli (noise, logat,
  bicara cepat) WER semua model naik, dan model kecil biasanya turun lebih jauh. Wajib diulang dengan
  rekaman asli (`docs/TUTORIAL_TESTING.md` §8) sebelum dijadikan klaim di laporan.
- Penilaian LLM tidak sepenuhnya deterministik: transkrip identik pernah menghasilkan skor auskultasi
  3/3 dan 2/3 pada dua run. Skor otomatis = perkiraan, penguji tetap memutuskan.

### 3.2 Rekomendasi konfigurasi

| Situasi | STT | LLM | Alasan |
|---|---|---|---|
| **Demo, presentasi, pameran (internet ada)** | **Groq `whisper-large-v3`** | **DeepSeek** | Paling akurat, ±2,5 s per giliran, VRAM kosong |
| Internet tidak ada / tidak stabil | Whisper lokal | Ollama `qwen2.5:3b`, `APP_GPU_SWAP_POLICY=coexist` | Satu-satunya opsi offline; balasan pasien lebih lemah (model 3B) |
| Data pasien nyata | Whisper lokal | Ollama | Data tidak boleh keluar server (keputusan desain #4, premis offline) |
| >3 mahasiswa bicara bersamaan | Whisper lokal, atau Groq berbayar | DeepSeek | Batas 20 request/menit Groq free tier |

Siapkan dua-duanya saat pameran: Groq+DeepSeek aktif, profil lokal teruji sebagai cadangan. Ganti dari
`/settings` tanpa restart. Sebelum pameran, cek internet lokasi dan kuota/saldo kedua API.

### 3.3 Rancangan: Whisper lokal model besar (BELUM dijalankan)

Tujuan: cadangan offline yang akurasinya mendekati Groq `whisper-large-v3`. Dijalankan hanya bila Groq
tidak bisa dipakai (internet, rate limit, privasi, biaya). **Butuh persetujuan unduh model besar.**

Kandidat (faster-whisper 1.2.1 terpasang, alias model sudah tersedia):

| Kandidat | `APP_WHISPER_MODEL` | Unduhan | VRAM (int8_float16) | Muat bersama qwen2.5:3b (±2,5 GB)? |
|---|---|---|---|---|
| A | `large-v3-turbo` | ±1,6 GB | perkiraan ±1,5–2 GB | Kemungkinan ya (`coexist`) |
| B | `large-v3` | ±3 GB | perkiraan ±3 GB | Mepet di 6 GB → `swap` (+beberapa detik per giliran) atau LLM cloud |
| C | `medium` | ±1,5 GB | perkiraan ±1,5 GB | Ya |

- `distil-large-v3` tidak dipakai: hanya bahasa Inggris.
- Angka VRAM di atas perkiraan, bukan hasil ukur. Wajib diukur dengan `nvidia-smi`.
- Di Groq, `turbo` kalah dari `large-v3` (12,5% vs 6,2%). Jadi kandidat A bisa jadi tidak lebih baik dari
  `small`. Ini yang harus dibuktikan oleh pengukuran.

Langkah uji (per kandidat, ±30 menit):
1. `.env`: `APP_WHISPER_MODEL=large-v3-turbo` (atau `large-v3`/`medium`). Model diunduh otomatis ke
   `models/whisper/` saat pertama dipakai.
2. `/settings` → STT "Whisper lokal" → **Tes STT**.
3. `python scripts/eval_wer.py --dir <folder audio+teks>` pada set TTS yang sama dan ≥20 rekaman
   mikrofon asli. Catat WER dan RTF.
4. Jalankan satu simulasi penuh dengan Ollama lokal + `APP_GPU_SWAP_POLICY=coexist`. Catat puncak VRAM
   (`nvidia-smi -l 1`) dan waktu per giliran.

Kriteria pilih: WER ≤ WER Groq `large-v3` + 3 poin pada rekaman asli, giliran ≤ 3 s, VRAM puncak
≤ 5,5 GB saat bersama LLM lokal. Bila tidak ada yang lolos: Groq tetap utama untuk demo, `small` tetap
cadangan offline, dan keterbatasannya dicatat di laporan.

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
- Cocok bila frasa muncul utuh (urutan kata sama) di ucapan mahasiswa, setelah huruf kecil dan tanda baca
  dibuang. Tiap kata boleh beda ejaan sedikit (lihat §3.1); kata <5 huruf wajib persis.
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
