// Panduan per halaman: panel yang bisa dibuka/tutup di atas konten.
// Kunjungan pertama: terbuka. Setelah ditutup, tetap tertutup (localStorage) sampai dibuka lagi.
// Isi panduan hanya di objek GUIDES; tidak ada logika halaman yang berubah.
import { el } from "./api.js";
import { hasTour, startTour, tourDone } from "./tour.js";

const GUIDES = {
  "/": {
    title: "Rekam Sesi",
    intro: "Mode 1 (Bank Kasus OSCE). Halaman ini merekam percakapan dokter dan pasien, lalu server mengubahnya " +
      "menjadi transkrip berlabel dan rangkuman. Hasilnya diperiksa di halaman Review sebelum masuk Bank Kasus.",
    steps: [
      "Pilih profil dokter. Belum ada? Buat dulu di Enrollment Suara. Tanpa profil, peran DOKTER/PASIEN dikoreksi manual saat review.",
      "Pilih standar template penulisan (mis. SOAP Umum). Template menentukan isi form rangkuman.",
      "Opsional: kunci parameter yang sudah pasti, dan tulis nama yang wajib dianonimkan (pisahkan koma).",
      "Klik ● Mulai Rekam. Dokter dan pasien bicara bergantian. Klik ■ Selesai & Proses. Bisa juga memilih file audio lalu klik Unggah & Proses.",
      "Pantau tabel \"Antrean server & job saya\". Setelah status done, klik Review → untuk memeriksa hasil.",
    ],
    tips: [
      "Satu mikrofon di tengah meja. Hindari bicara bersamaan dan beri jeda singkat saat bergantian.",
      "Nama dan identitas dihapus otomatis setelah transkripsi. Rekaman mentah dihapus setelah diproses.",
    ],
    next: ["/cases", "Hasil yang sudah diverifikasi masuk ke Bank Kasus OSCE"],
  },
  "/review": {
    title: "Review Sesi",
    intro: "Periksa dan perbaiki hasil otomatis sebelum disimpan sebagai kasus. Setiap koreksi Anda juga menjadi data latih baru bagi model ML.",
    steps: [
      "Kolom kiri: transkrip dalam bentuk chat. Klik tombol peran untuk menukar DOKTER ⟷ PASIEN, ubah kelas lewat dropdown, dan edit teks bila salah dengar.",
      "Angka persen adalah keyakinan model. Label berwarna merah (< 65%) perlu dicek lebih dulu.",
      "Kolom kanan: rangkuman terstandar. Chip #nomor menunjukkan kalimat sumber. Klik chip untuk melompat ke kalimat itu.",
      "Klik Simpan Draft bila ingin melanjutkan nanti.",
      "Klik Verifikasi & Ekspor bila sudah benar. Kasus dikunci dan masuk Bank Kasus OSCE.",
    ],
    tips: [
      "Centang \"Academic ML Evaluation Panel\" untuk menampilkan detail ML (probabilitas tiap kelas, keyakinan ASR, timing). Hapus centangnya agar tampilan lebih sederhana.",
    ],
    next: ["/cases", "Lihat kasus di Bank Kasus OSCE"],
  },
  "/sim": {
    title: "Simulasi OSCE",
    intro: "Mode 2. Anda berperan sebagai dokter, dan pasiennya adalah pasien virtual (AI) yang menjawab sesuai naskah soal. " +
      "Di akhir sesi, nilai dihitung otomatis memakai rubrik.",
    steps: [
      "Pilih script soal OSCE, isi nama mahasiswa, lalu klik Mulai simulasi. Profil suara boleh dikosongkan.",
      "Pilih tujuan bicara: Pasien untuk anamnesis dan edukasi, Penguji untuk meminta hasil pemeriksaan, menyampaikan diagnosis, atau resep.",
      "Tahan tombol 🎙 (atau tombol Spasi), bicara, lalu lepas untuk mengirim. Bisa juga mengetik lalu klik Kirim.",
      "Minta pemeriksaan dengan menyebutnya, mis. \"saya periksa tanda vital\" atau \"minta EKG\". Kartu hasil dan gambar muncul otomatis. Tombol di \"Hasil pemeriksaan\" hanya cadangan manual untuk penguji.",
      "Klik Selesai & Nilai. Nilai tampil per kompetensi: ✓ terpenuhi, ✗ belum. Chip #nomor menunjuk giliran bicara yang menjadi bukti; klik chip untuk melompat ke giliran itu.",
    ],
    tips: [
      "Timer menghitung mundur. Tanda minus (-) berarti waktu station sudah habis.",
      "Provider cloud (Groq/DeepSeek) mengirim suara dan teks ke internet. Gunakan hanya untuk data fiktif atau role-play.",
    ],
    next: ["/settings", "Ganti mesin STT/LLM di Pengaturan"],
  },
  "/enroll": {
    title: "Enrollment Suara",
    intro: "Menyimpan ciri suara dokter atau mahasiswa. Di Rekam Sesi, ciri suara ini membantu sistem membedakan dokter dan pasien. " +
      "Di Simulasi, ciri suara ini dipakai untuk menandai giliran yang suaranya berbeda dari profil.",
    steps: [
      "Isi nama dokter atau mahasiswa.",
      "Pakai mikrofon dan posisi duduk yang SAMA dengan saat konsultasi atau simulasi nanti.",
      "Klik ● Mulai Rekam, lalu bacakan teks di kotak dengan suara normal sampai hitungan 15 detik selesai.",
      "Dengarkan rekaman. Bila jelas, klik Simpan Profil. Bila tidak, rekam ulang.",
    ],
    tips: [
      "Yang disimpan hanya statistik ciri suara, bukan rekaman audionya.",
    ],
    next: ["/", "Lanjut ke Rekam Sesi"],
  },
  "/cases": {
    title: "Bank Kasus OSCE",
    intro: "Kumpulan kasus yang sudah diverifikasi dari Rekam Sesi (Mode 1). Daftar ini kosong sampai ada rekaman yang " +
      "di-Verifikasi & Ekspor. Soal docx dosen tidak ada di sini; soal itu ada di Simulasi OSCE.",
    steps: [
      "Klik satu baris kasus. Panel kanan menampilkan dua sisi: skrip percakapan dan kunci jawaban (rangkuman).",
      "Klik \"Buat script soal OSCE (draft, LLM)\" untuk mengubah kasus menjadi draft soal simulasi (30–90 detik). Draft tampil di Simulasi OSCE dengan tanda [DRAFT].",
      "Dosen melengkapi script.json, lalu mengubah status menjadi final agar soal siap dipakai ujian.",
      "Klik Ekspor JSONL untuk mengunduh semua kasus.",
    ],
    tips: [],
    next: ["/sim", "Pakai soal di Simulasi OSCE"],
  },
  "/metrics": {
    title: "Evaluasi ML",
    intro: "Bukti akademik dua modul ML buatan sendiri. Modul 1 menebak peran pembicara dari audio; Modul 2 menebak jenis kalimat dari teks (S/O/A/P/CHITCHAT).",
    steps: [
      "Kartu angka: Accuracy adalah persentase tebakan benar. Macro F1 adalah rata-rata F1 semua kelas, sehingga kelas kecil ikut dihitung adil. N test adalah jumlah data uji. CV macro F1 adalah rata-rata ± simpangan dari validasi silang.",
      "Confusion matrix: baris adalah label sebenarnya, kolom adalah tebakan model. Diagonal (biru, tebal) berarti benar. Sel merah berarti tertukar; mis. baris CHITCHAT di kolom S_KELUHAN berarti basa-basi yang terbaca sebagai keluhan.",
      "Tabel per kelas: Precision menjawab \"dari yang ditebak kelas X, berapa yang benar\". Recall menjawab \"dari yang sebenarnya X, berapa yang ditemukan\". F1 menggabungkan keduanya.",
      "Perbandingan baseline: model dianggap berguna bila mengalahkan baseline mayoritas dan baseline kata kunci.",
      "Setelah melatih ulang model, klik Muat ulang model.",
    ],
    tips: [
      "Data uji dipisah per grup/template, sehingga model diuji pada pola kalimat yang belum pernah dilihat.",
      "Bila data masih dominan sintetis, skor ini adalah batas atas yang optimistis. Uji ulang dengan data role-play.",
      "Modul 1 kosong sampai ada data role-play terverifikasi dan model dilatih.",
    ],
    next: null,
  },
  "/settings": {
    title: "Pengaturan Provider",
    intro: "Memilih mesin pengubah suara ke teks (STT) dan mesin bahasa (LLM). Perubahan berlaku untuk giliran atau job berikutnya tanpa restart.",
    steps: [
      "STT: Whisper lokal berjalan offline di server. Groq berjalan di cloud, lebih akurat, tetapi butuh internet dan API key (gratis dibatasi 20 request/menit).",
      "LLM: Ollama lokal berjalan offline. DeepSeek berjalan di cloud dan lebih cepat. \"Tanpa LLM\" memakai aturan sederhana.",
      "Isi API key bila memakai cloud. Kosongkan bila tidak ingin mengubah key, atau isi - untuk menghapusnya. Key tidak pernah ditampilkan utuh lagi.",
      "Klik Simpan & terapkan, lalu Tes STT dan Tes LLM untuk memastikan semuanya berjalan.",
    ],
    tips: [
      "Rekomendasi demo: Groq whisper-large-v3 + DeepSeek. Untuk data nyata atau tanpa internet: Whisper lokal + Ollama.",
      "Provider cloud membuat sistem tidak offline. Gunakan hanya untuk data fiktif atau role-play.",
    ],
    next: ["/sim", "Kembali ke Simulasi OSCE"],
  },
};

export function mountGuide(path = location.pathname) {
  const g = GUIDES[path];
  const main = document.querySelector("main");
  if (!g || !main) return;
  const key = `osce_guide_closed:${path}`;
  const box = el("details", { class: "guide", open: localStorage.getItem(key) !== "1" },
    el("summary", {},
      el("span", { class: "guide-icon", "aria-hidden": "true", text: "?" }),
      el("span", { class: "guide-title", text: `Panduan: ${g.title}` }),
      el("span", { class: "guide-hint", text: "klik untuk buka/tutup" }),
      hasTour(path) ? el("button", { type: "button", class: `tour-btn${tourDone(path) ? "" : " new"}`,
        title: "Sorot elemen halaman satu per satu beserta fungsinya", text: "▶ Tur interaktif",
        onclick: (e) => { e.preventDefault(); e.stopPropagation(); e.currentTarget.classList.remove("new"); startTour(path); } }) : null),
    el("div", { class: "guide-body" },
      el("p", { class: "guide-intro", text: g.intro }),
      el("div", { class: "guide-cols" },
        el("div", {}, el("h3", { text: "Langkah" }),
          el("ol", { class: "guide-steps" }, g.steps.map((s) => el("li", { text: s })))),
        g.tips.length ? el("div", {}, el("h3", { text: "Perlu diketahui" }),
          el("ul", { class: "guide-tips" }, g.tips.map((s) => el("li", { text: s })))) : null),
      g.next ? el("p", { class: "guide-next" }, el("a", { href: g.next[0], text: `${g.next[1]} →` })) : null));
  box.addEventListener("toggle", () => localStorage.setItem(key, box.open ? "0" : "1"));
  // Taruh di bawah judul halaman (h1) bila ada; selain itu di paling atas konten.
  const titleBlock = [...main.children].find((c) => c.matches("h1") || c.querySelector(":scope > h1"));
  if (titleBlock && !titleBlock.closest("[hidden]")) titleBlock.after(box); else main.prepend(box);
}
