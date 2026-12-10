// Tur interaktif: menyorot elemen satu per satu + kartu penjelasan "ini untuk apa".
// Tanpa library (sistem offline). Langkah yang elemennya tidak tampil (hidden / belum dimuat) dilewati otomatis,
// jadi tur menyesuaikan keadaan halaman (mis. /sim sebelum vs saat sesi berjalan).
// Data langkah: { sel, up?, title, text }. `up` = naik ke ancestor terdekat (mis. ".card") untuk menyorot satu kelompok.
import { el } from "./api.js";

const NAV = [
  { sel: "header.top nav", title: "Menu halaman", text: "Pindah antarhalaman. Item yang disorot biru adalah halaman yang sedang dibuka." },
  { sel: "header.top .nav-toggle", title: "Menu (HP)", text: "Di layar kecil, menu halaman ada di balik tombol ☰ ini." },
  { sel: "header.top .health", title: "Status server", text: "Mesin yang sedang aktif: STT (suara → teks) dan LLM. Arahkan kursor untuk detail lengkap. Bila tertulis \"tidak terjangkau\", server mati." },
];

export const TOURS = {
  "/": [
    ...NAV,
    { sel: "#doctor", title: "Profil dokter", text: "Ciri suara dokter dari Enrollment. Modul ML-1 memakainya untuk membedakan kalimat dokter dan pasien." },
    { sel: "#template", title: "Template penulisan", text: "Menentukan bentuk rangkuman (mis. SOAP Umum, OSCE Kardiovaskular). Form di halaman Review mengikuti pilihan ini." },
    { sel: "#locked", title: "Parameter terkunci", text: "Opsional. Isi nilai yang sudah pasti (mis. onset). Biarkan \"otomatis\" agar diisi dari percakapan." },
    { sel: "#names", title: "Nama yang dianonimkan", text: "Tulis nama pasien/keluarga. Nama ini pasti dihapus dari transkrip sebelum disimpan." },
    { sel: "#wave", title: "Gelombang suara", text: "Bergerak saat mikrofon menangkap suara. Bila datar saat bicara, cek izin atau pilihan mikrofon browser." },
    { sel: "#btn-start", title: "Mulai rekam", text: "Mulai merekam. Dokter dan pasien bicara bergantian, sebaiknya dengan jeda singkat." },
    { sel: "#btn-stop", title: "Selesai & Proses", text: "Menghentikan rekaman dan mengirimnya ke antrean server untuk diproses." },
    { sel: "#btn-upload", title: "Unggah file", text: "Alternatif rekam langsung: pilih file audio (wav/mp3/m4a/webm), lalu klik tombol ini." },
    { sel: "#queue", title: "Antrean server", text: "Job yang sedang diproses dan yang menunggu. Server memproses satu job sekaligus (GPU terbatas)." },
    { sel: "#jobs", up: "table", title: "Job saya", text: "Status tiap rekaman Anda. Setelah status done, klik \"Review →\" untuk memeriksa hasilnya." },
  ],
  "/review": [
    { sel: "#toggle-ml", up: "label", title: "Panel ML", text: "Tampilkan/sembunyikan detail ML (probabilitas tiap kelas, keyakinan). Matikan agar tampilan lebih sederhana." },
    { sel: "#ml-summary", title: "Ringkasan keyakinan", text: "Jumlah kalimat yang keyakinannya rendah. Kalimat ini paling perlu dicek." },
    { sel: "#chat .bubble", title: "Satu kalimat", text: "Tombol DOKTER/PASIEN menukar peran. Dropdown mengganti kelas S/O/A/P/CHITCHAT. Teks bisa diedit langsung. Persen merah (< 65%) berarti model ragu." },
    { sel: "#chat", title: "Transkrip", text: "Seluruh percakapan dalam bentuk chat. Kiri = dokter, kanan = pasien." },
    { sel: "#form", title: "Rangkuman terstandar", text: "Form dari template. Chip #nomor menunjuk kalimat sumber; klik chip untuk melompat ke kalimat itu." },
    { sel: "#btn-draft", title: "Simpan Draft", text: "Menyimpan perbaikan tanpa mengunci. Bisa dilanjutkan nanti." },
    { sel: "#btn-verify", title: "Verifikasi & Ekspor", text: "Mengunci kasus dan memasukkannya ke Bank Kasus OSCE. Koreksi Anda menjadi data latih baru." },
  ],
  "/sim": [
    ...NAV,
    { sel: "#script", title: "Pilih soal", text: "Station OSCE yang akan dikerjakan. Info di bawahnya: waktu, identitas pasien, jumlah hasil pemeriksaan." },
    { sel: "#student", title: "Nama mahasiswa", text: "Dicatat di riwayat dan hasil penilaian." },
    { sel: "#voice", title: "Profil suara", text: "Opsional. Giliran yang suaranya berbeda dari profil ini akan ditandai (deteksi joki)." },
    { sel: "#btn-start", title: "Mulai simulasi", text: "Membuka sesi dan memulai hitung mundur station." },
    { sel: "#btn-reload", title: "Muat ulang script", text: "Membaca ulang folder soal setelah dosen mengubah script.json." },
    { sel: "#history", up: "table", title: "Riwayat", text: "Sesi sebelumnya beserta nilainya. Status active berarti sesi belum dinilai." },
    { sel: "#countdown", title: "Hitung mundur", text: "Sisa waktu station. Tanda minus (-) berarti waktu sudah habis." },
    { sel: "#providers", title: "Mesin aktif", text: "STT dan LLM yang dipakai sesi ini." },
    { sel: "#scenario", up: ".card", title: "Skenario & tugas", text: "Situasi pasien dan tugas yang harus dikerjakan, seperti lembar soal OSCE." },
    { sel: "#hasil-list", up: ".card", title: "Hasil pemeriksaan", text: "Muncul otomatis saat Anda memintanya (tanda ✓). Tombolnya cadangan manual untuk penguji." },
    { sel: "#chat", title: "Percakapan", text: "Kiri = Anda (dokter), kanan = pasien virtual. Kartu bergaris putus-putus adalah hasil dari penguji." },
    { sel: "#composer .row", title: "Bicara kepada", text: "Pasien: anamnesis & edukasi. Penguji: minta hasil pemeriksaan, sampaikan diagnosis, terapi, dan resep." },
    { sel: "#ptt", title: "Tombol bicara", text: "Tahan tombol ini (atau Spasi), bicara, lalu lepas untuk mengirim." },
    { sel: "#typed", title: "Ketik", text: "Alternatif tanpa mikrofon, mis. untuk menulis resep. Ctrl+Enter untuk mengirim." },
    { sel: "#btn-finish", title: "Selesai & Nilai", text: "Mengakhiri sesi dan menilai jawaban dengan rubrik." },
    { sel: "#evaluation .tiles", title: "Nilai akhir", text: "Nilai tertimbang, skor × bobot, dan sumber penilaian (LLM atau aturan)." },
    { sel: "#evaluation .komp", title: "Per kompetensi", text: "✓ poin terpenuhi, ✗ belum. Chip #nomor menunjuk giliran yang menjadi bukti; klik untuk melompat." },
  ],
  "/enroll": [
    ...NAV.slice(0, 2),
    { sel: "#name", title: "Nama", text: "Nama dokter atau mahasiswa pemilik suara." },
    { sel: ".reading", title: "Teks bacaan", text: "Bacakan teks ini dengan suara normal, memakai mikrofon dan posisi yang sama dengan saat konsultasi." },
    { sel: ".level", title: "Level suara", text: "Bar bergerak saat suara tertangkap. Bila tidak bergerak, cek mikrofon." },
    { sel: "#btn-rec", title: "Mulai rekam", text: "Merekam selama 15 detik (hitung mundur di sebelah kiri)." },
    { sel: "#preview", title: "Dengarkan", text: "Putar ulang rekaman sebelum disimpan." },
    { sel: "#btn-save", title: "Simpan profil", text: "Menyimpan ciri suara (statistik fitur), bukan rekamannya." },
    { sel: "#list", up: "table", title: "Profil terdaftar", text: "Profil yang bisa dipilih di Rekam Sesi dan Simulasi." },
  ],
  "/cases": [
    ...NAV.slice(0, 2),
    { sel: "#list", up: "table", title: "Kasus terverifikasi", text: "Hasil Rekam Sesi yang sudah di-Verifikasi & Ekspor. Klik satu baris untuk melihat isinya." },
    { sel: "#detail", title: "Dual view", text: "Kiri: skrip percakapan. Kanan: kunci jawaban (rangkuman). Inilah bahan soal OSCE." },
    { sel: "#detail button", title: "Jadikan soal", text: "Mengubah kasus menjadi draft soal Simulasi OSCE (30–90 detik). Dosen lalu melengkapi dan memfinalkannya." },
    { sel: "#btn-export", title: "Ekspor JSONL", text: "Mengunduh semua kasus dalam satu file (satu baris JSON per kasus)." },
  ],
  "/metrics": [
    ...NAV.slice(0, 2),
    { sel: "#al", title: "Active learning", text: "Jumlah data latih baru dari koreksi manusia di halaman Review." },
    { sel: "#btn-reload", title: "Muat ulang model", text: "Klik setelah melatih ulang model agar server memakai versi terbaru." },
    { sel: "#speaker_role", title: "Modul 1 · peran pembicara", text: "Menebak DOKTER/PASIEN dari audio. Kosong sampai ada data role-play terverifikasi dan model dilatih." },
    { sel: "#text_intent .tiles", title: "Angka utama", text: "Accuracy = persentase benar. Macro F1 = rata-rata F1 semua kelas (adil untuk kelas kecil). CV = rata-rata ± simpangan validasi silang." },
    { sel: "#text_intent .cm-wrap", title: "Confusion matrix", text: "Baris = label sebenarnya, kolom = tebakan. Diagonal biru = benar. Sel merah = tertukar, mis. CHITCHAT yang terbaca sebagai S_KELUHAN." },
    { sel: "#text_intent h3 + table", title: "Per kelas", text: "Precision: dari yang ditebak kelas X, berapa yang benar. Recall: dari yang sebenarnya X, berapa yang ditemukan. F1: gabungan keduanya." },
  ],
  "/settings": [
    ...NAV.slice(0, 2),
    { sel: "main > .notice", title: "Peringatan", text: "Provider cloud mengirim data ke internet, jadi sistem tidak offline. Pakai hanya untuk data fiktif atau role-play." },
    { sel: "#groq_model", up: ".card", title: "Speech-to-Text", text: "Whisper lokal (offline, GPU server) atau Groq (cloud, lebih akurat, gratis dibatasi 20 request/menit)." },
    { sel: "#groq_api_key", title: "API key Groq", text: "Kosongkan = tidak diubah. Isi - untuk menghapus. Key tidak pernah ditampilkan utuh lagi." },
    { sel: "#test-stt", title: "Tes STT", text: "Memeriksa apakah STT terpilih berjalan dan berapa lama." },
    { sel: "#deepseek_model", up: ".card", title: "LLM", text: "Ollama (lokal, offline), DeepSeek (cloud, cepat), atau tanpa LLM (aturan sederhana). Dipakai untuk pasien virtual, penilaian, dan rangkuman." },
    { sel: "#test-llm", title: "Tes LLM", text: "Memeriksa apakah LLM terpilih menjawab." },
    { sel: "#save", title: "Simpan & terapkan", text: "Berlaku untuk giliran/job berikutnya tanpa restart server." },
    { sel: "#active", title: "Yang sedang aktif", text: "Provider yang benar-benar dipakai server saat ini." },
  ],
};

const visible = (n) => n && n.getClientRects().length > 0 && !n.closest("[hidden]");
const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function resolve(step) {
  let n = document.querySelector(step.sel);
  if (n && step.up) n = n.closest(step.up) || n;
  return visible(n) ? n : null;
}

let active = null; // tur yang sedang berjalan

export function startTour(path = location.pathname) {
  const steps = (TOURS[path] || []).filter((s) => resolve(s));
  if (!steps.length || active) return;
  const spot = el("div", { class: "tour-spot", "aria-hidden": "true" });
  const blocker = el("div", { class: "tour-blocker" });
  const title = el("h2", { class: "tour-title", id: "tour-title" });
  const text = el("p", { class: "tour-text" });
  const count = el("span", { class: "tour-count" });
  const back = el("button", { type: "button", class: "small", text: "← Kembali" });
  const next = el("button", { type: "button", class: "small primary" });
  const close = el("button", { type: "button", class: "tour-close", "aria-label": "Tutup tur", text: "✕" });
  const pop = el("div", { class: "tour-pop", role: "dialog", "aria-modal": "true", "aria-labelledby": "tour-title", tabindex: "-1" },
    el("div", { class: "tour-head" }, count, close), title, text, el("div", { class: "tour-actions" }, back, next));
  document.body.append(blocker, spot, pop);
  let i = 0;
  let target = null;

  const place = () => {
    if (!target) return;
    const r = target.getBoundingClientRect();
    const pad = 6, vw = innerWidth, vh = innerHeight, gap = 12;
    const top = Math.max(r.top - pad, 4), bottom = Math.min(r.bottom + pad, vh - 4);
    Object.assign(spot.style, { top: `${top}px`, left: `${r.left - pad}px`, width: `${r.width + 2 * pad}px`, height: `${Math.max(bottom - top, 0)}px` });
    const pw = pop.offsetWidth, ph = pop.offsetHeight;
    let y;
    if (bottom + gap + ph <= vh) y = bottom + gap;            // di bawah elemen
    else if (top - gap - ph >= 0) y = top - gap - ph;          // di atas elemen
    else y = vh - ph - gap;                                     // elemen besar: tempel di bawah layar
    const x = Math.min(Math.max(r.left, gap), vw - pw - gap);
    Object.assign(pop.style, { top: `${y}px`, left: `${x}px` });
  };

  // dir = arah pencarian bila elemen langkah k sudah tidak tampil (lewati ke langkah berikut/sebelumnya).
  const show = (k, dir = 1) => {
    let j = k;
    while (j >= 0 && j < steps.length && !resolve(steps[j])) j += dir;
    if (j < 0 || j >= steps.length) { if (dir > 0) end(); return; }
    i = j;
    const s = steps[i];
    target = resolve(s);
    title.textContent = s.title;
    text.textContent = s.text;
    count.textContent = `${i + 1} / ${steps.length}`;
    back.disabled = i === 0;
    next.textContent = i === steps.length - 1 ? "Selesai ✓" : "Lanjut →";
    pop.classList.remove("in"); void pop.offsetWidth; pop.classList.add("in");
    target.scrollIntoView({ block: "center", behavior: reduceMotion() ? "auto" : "smooth" });
    place();
    pop.focus({ preventScroll: true });
  };

  const onKey = (e) => {
    if (e.key === "Escape") { e.preventDefault(); end(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); next.click(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); if (!back.disabled) back.click(); }
    // Spasi tidak boleh memicu push-to-talk di /sim selama tur berjalan.
    if (e.code === "Space") e.stopPropagation();
  };
  const onKeyUp = (e) => { if (e.code === "Space") e.stopPropagation(); };

  function end() {
    removeEventListener("keydown", onKey, true);
    removeEventListener("keyup", onKeyUp, true);
    removeEventListener("resize", place);
    removeEventListener("scroll", place, true);
    spot.remove(); blocker.remove(); pop.remove();
    localStorage.setItem(`osce_tour_done:${path}`, "1");
    active = null;
  }

  back.onclick = () => show(i - 1, -1);
  next.onclick = () => (i === steps.length - 1 ? end() : show(i + 1));
  close.onclick = end;
  addEventListener("keydown", onKey, true);
  addEventListener("keyup", onKeyUp, true);
  addEventListener("resize", place);
  addEventListener("scroll", place, true);
  active = { end };
  show(0);
}

export const hasTour = (path = location.pathname) => Boolean(TOURS[path]);
export const tourDone = (path = location.pathname) => localStorage.getItem(`osce_tour_done:${path}`) === "1";
