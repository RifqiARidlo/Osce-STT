@echo off
REM ==========================================================================================
REM  OSCE-STT di LAPTOP PRIBADI (uji coba) - cukup klik dua kali file ini.
REM   - Pertama kali: instal otomatis (.venv, paket Python, Whisper small, .env + token acak).
REM     Butuh Python 3.10-3.12 dan internet. +-10-20 menit.
REM   - Server hanya di http://127.0.0.1:8000 (tidak bisa diakses laptop lain).
REM   - Browser terbuka dan login otomatis (token dibaca dari .env, tidak perlu diketik).
REM   - API key Groq/DeepSeek diisi di halaman Pengaturan (/settings), disimpan di runtime\
REM     (tidak ikut git). Tidak ada key/token di file ini.
REM  Provider cloud = audio/teks dikirim ke luar: pakai data fiktif / soal latihan saja.
REM  Panduan: docs\INSTALASI_LAB.md bagian 9.
REM ==========================================================================================
setlocal
cd /d "%~dp0"
set "PORT=8000"

REM ---------- 1. Instalasi pertama (dilewati bila sudah pernah) ----------
if not exist ".venv\Scripts\python.exe" goto install
if not exist ".env" goto install
goto installed
:install
echo [OSCE-STT] Instalasi pertama. Jangan tutup jendela ini...
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\windows\setup_lab.ps1" -SkipOllama -SkipTests
if errorlevel 1 (
  echo.
  echo [GAGAL] Instalasi berhenti. Baca pesan merah di atas. Python belum ada? Jalankan:
  echo         winget install --id Python.Python.3.11 -e   lalu buka ulang file ini.
  pause >nul
  exit /b 1
)
:installed

REM ---------- 2. Token akses dari .env ----------
set "TOKEN="
for /f "tokens=1,* delims==" %%a in ('findstr /b /c:"APP_ACCESS_TOKEN=" .env') do set "TOKEN=%%b"
if not defined TOKEN (
  echo [ERROR] APP_ACCESS_TOKEN kosong di .env. Isi dengan frasa minimal 4 kata, lalu buka ulang.
  pause >nul
  exit /b 1
)

REM ---------- 3. Halaman awal ----------
REM Belum pernah menyimpan Pengaturan -> buka /settings dulu untuk mengisi API key.
set "PAGE=sim"
if not exist "runtime\provider_settings.json" set "PAGE=settings"
set "OSCE_URL=http://127.0.0.1:%PORT%/%PAGE%#token=%TOKEN%"

set "HAS_SCRIPT="
for /d %%d in ("data\osce_scripts\*") do if exist "%%d\script.json" set "HAS_SCRIPT=1"
if not defined HAS_SCRIPT (
  echo [PERINGATAN] Bank soal kosong: data\osce_scripts\ tidak ada di GitHub ^(materi ujian^).
  echo              Salin folder soal dari laptop server ke data\osce_scripts\ agar /sim berisi soal.
  echo.
)

REM ---------- 4. Server sudah jalan? cukup buka browser ----------
powershell -NoProfile -Command "try{Invoke-RestMethod http://127.0.0.1:%PORT%/api/health -TimeoutSec 2 | Out-Null; exit 0}catch{exit 1}"
if not errorlevel 1 (
  echo [OSCE-STT] Server sudah berjalan. Membuka browser...
  powershell -NoProfile -Command "Start-Process $env:OSCE_URL"
  exit /b 0
)

REM ---------- 5. Jalankan server ----------
REM Default LLM sebelum Pengaturan disimpan: DeepSeek (laptop pribadi biasanya tanpa Ollama).
REM Pilihan yang disimpan di /settings selalu menang atas nilai ini.
set "APP_LLM_BACKEND=deepseek"

echo ============================================================
echo  OSCE-STT laptop : http://127.0.0.1:%PORT%/%PAGE%
echo  Token akses     : ada di .env (APP_ACCESS_TOKEN), login otomatis
echo  Langkah pertama : /settings - pilih Groq + DeepSeek, isi API key,
echo                    Simpan, Tes STT, Tes LLM. Lalu buka Simulasi OSCE.
echo  Matikan server  : tutup jendela ini (atau Ctrl+C)
echo ============================================================
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 90;$i++){try{Invoke-RestMethod http://127.0.0.1:%PORT%/api/health -TimeoutSec 2 | Out-Null; Start-Process $env:OSCE_URL; break}catch{Start-Sleep 2}}"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%

echo.
echo Server berhenti. Tekan tombol apa saja untuk menutup jendela ini.
pause >nul
endlocal
