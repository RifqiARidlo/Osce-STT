// Simulasi OSCE: push-to-talk -> STT (server) -> pasien LLM; hasil/gambar terpicu; evaluasi checklist.
import { api, el, header, notice } from "/static/js/api.js";
import { StreamResampler, encodeWav } from "/static/js/recorder.js";

header("/sim");
const $ = (id) => document.getElementById(id);
const TOKEN_KEY = "osce_access_token";
let session = null;
let scripts = [];
let countdownTimer = null;
const imageCache = new Map();

// ------------------------------------------------------------------ push-to-talk recorder
// Mikrofon dibuka sekali lalu tetap hidup; tombol hanya membuka/menutup "rekam". Pre-roll 0.3 s
// mencegah suku kata pertama terpotong saat tombol ditekan bersamaan dengan mulai bicara.
class PushToTalk {
  constructor() { this.ready = false; this.recording = false; this.chunks = []; this.samples = 0; this.preroll = []; }
  async init() {
    if (this.ready) return;
    if (!(navigator.mediaDevices && window.isSecureContext)) {
      throw new Error("Mikrofon butuh HTTPS atau localhost (lihat docs/INSTALASI_LAB.md).");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: false } });
    this.ctx = new AudioContext();
    await this.ctx.audioWorklet.addModule("/static/js/recorder-worklet.js");
    const source = this.ctx.createMediaStreamSource(this.stream);
    const node = new AudioWorkletNode(this.ctx, "recorder-processor");
    const resampler = new StreamResampler(this.ctx.sampleRate, 16000);
    node.port.onmessage = (ev) => {
      const out = resampler.process(ev.data);
      const pcm = new Int16Array(out.length);
      for (let i = 0; i < out.length; i++) {
        const v = Math.max(-1, Math.min(1, out[i]));
        pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
      }
      if (this.recording) { this.chunks.push(pcm); this.samples += pcm.length; }
      else { this.preroll.push(pcm); while (this.preroll.length > 2) this.preroll.shift(); }  // ~0.5 s
    };
    source.connect(node);
    const mute = this.ctx.createGain(); mute.gain.value = 0;
    node.connect(mute).connect(this.ctx.destination);
    this.ready = true;
  }
  start() {
    this.chunks = [...this.preroll]; this.samples = this.chunks.reduce((n, c) => n + c.length, 0);
    this.recording = true; this.t0 = performance.now();
  }
  stop() {
    this.recording = false;
    return { blob: encodeWav(this.chunks, this.samples, 16000), seconds: (performance.now() - this.t0) / 1000 };
  }
}
const ptt = new PushToTalk();

// ------------------------------------------------------------------ util
async function imageUrl(path) {
  if (imageCache.has(path)) return imageCache.get(path);
  const token = localStorage.getItem(TOKEN_KEY);
  const res = await fetch(path, { headers: token ? { "X-Access-Token": token } : {} });
  if (!res.ok) throw new Error(`gambar ${res.status}`);
  const url = URL.createObjectURL(await res.blob());
  imageCache.set(path, url);
  return url;
}

function target() { return document.querySelector("input[name=to]:checked").value; }
function setStatus(text) { $("status").textContent = text; }
function scrollChat() { const c = $("chat"); c.scrollTop = c.scrollHeight; }

// ------------------------------------------------------------------ render
function bubble(turn) {
  const m = turn.meta || {};
  if (turn.speaker === "SISTEM") return null;  // kartu hasil dirender terpisah
  const isStudent = turn.speaker === "MAHASISWA";
  const metaBits = [];
  if (isStudent) {
    if (m.to === "penguji") metaBits.push(el("span", { class: "pill", text: "→ penguji" }));
    if (m.intent) metaBits.push(el("span", { class: "conf", title: "Clinical intent (ML-2)", text: `${m.intent} ${Math.round(100 * (m.intent_conf || 0))}%` }));
    if (m.mode === "voice") metaBits.push(el("span", { class: "muted", text: `🎙 ${m.audio_s ?? ""}s` }));
    if (m.voice_distance !== undefined && m.voice_distance !== null)
      metaBits.push(el("span", { class: `conf ${m.voice_distance > 2.5 ? "low" : ""}`, title: "Jarak suara ke profil enrollment (makin kecil makin mirip)", text: `suara ${m.voice_distance}` }));
  }
  return el("div", { class: `bubble ${isStudent ? "DOKTER" : "PASIEN"}`, id: `turn-${turn.idx}` },
    el("div", { class: "meta" }, el("b", { text: isStudent ? `[${turn.idx}] Mahasiswa` : "Pasien" }), ...metaBits),
    turn.text);
}

async function hasilCard(card) {
  const imgs = await Promise.all((card.gambar || []).map(async (src) => {
    try {
      const url = await imageUrl(src);
      return el("img", { src: url, alt: card.nama, class: "hasil-img", onclick: () => { $("zoom-img").src = url; $("zoom").showModal(); } });
    } catch (e) { return el("div", { class: "muted", text: `(gagal memuat gambar: ${e.message})` }); }
  }));
  return el("div", { class: "hasil-card", id: card.idx ? `turn-${card.idx}` : undefined },
    el("div", { class: "meta" }, el("b", { text: `Penguji · ${card.nama}` }), el("span", { class: "pill", text: card.kategori })),
    el("div", { text: card.isi }), imgs.length ? el("div", { class: "hasil-imgs" }, imgs) : null);
}

async function renderTranscript() {
  const cardsById = Object.fromEntries((session.revealed_cards || []).map((c) => [c.id, c]));
  const nodes = [];
  for (const t of session.turns) {
    if (t.speaker === "SISTEM") {
      const card = cardsById[t.meta.hasil_id];
      if (card) nodes.push(await hasilCard({ ...card, idx: t.idx }));
    } else nodes.push(bubble(t));
  }
  $("chat").replaceChildren(...nodes.filter(Boolean));
  scrollChat();
}

function renderHasilButtons() {
  const revealed = new Set(session.revealed);
  $("hasil-list").replaceChildren(...session.script.hasil.map((h) => el("button", {
    class: `small ${revealed.has(h.id) ? "revealed" : ""}`, disabled: revealed.has(h.id) || session.status !== "active",
    title: h.kategori, text: `${revealed.has(h.id) ? "✓ " : ""}${h.nama}`,
    onclick: async () => {
      try { const r = await api(`/api/sim/sessions/${session.id}/reveal`, { method: "POST", json: { hasil_id: h.id } });
        await appendCards(r.cards); } catch (e) { notice($("msg"), e.message, "err"); }
    } })));
}

async function appendCards(cards) {
  for (const c of cards) {
    session.revealed.push(c.id);
    session.revealed_cards.push(c);
    $("chat").append(await hasilCard(c));
  }
  renderHasilButtons();
  scrollChat();
}

function startCountdown(minutes, createdAt) {
  clearInterval(countdownTimer);
  const end = new Date(createdAt).getTime() + minutes * 60000;
  const tick = () => {
    const left = Math.round((end - Date.now()) / 1000);
    const s = Math.abs(left);
    $("countdown").textContent = `${left < 0 ? "-" : ""}${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
    $("countdown").classList.toggle("over", left < 0);
  };
  tick(); countdownTimer = setInterval(tick, 1000);
}

async function openSession(s) {
  session = s;
  history.replaceState(null, "", `/sim?id=${s.id}`);
  $("setup").hidden = true;
  if (!s.script) { notice($("msg"), `Script '${s.script_id}' tidak lagi tersedia.`, "err"); return; }
  $("session").hidden = false;
  $("title").textContent = `${s.script.judul} · ${s.student_name}`;
  $("scenario").textContent = s.script.skenario;
  $("tasks").replaceChildren(...s.script.tugas.map((t) => el("li", { text: t })));
  $("providers").textContent = `STT ${s.providers.stt} · LLM ${s.providers.llm}`;
  renderHasilButtons();
  await renderTranscript();
  if (s.status === "active") {
    startCountdown(s.script.waktu_menit, s.created_at);
    $("composer").hidden = false; $("btn-finish").hidden = false;
  } else {
    clearInterval(countdownTimer); $("countdown").textContent = "";
    $("composer").hidden = true; $("btn-finish").hidden = true;
  }
  if (s.evaluation) renderEvaluation(s.evaluation);
}

function renderEvaluation(ev) {
  const box = $("evaluation");
  box.hidden = false;
  const chip = (i) => el("span", { class: "chip", text: `#${i}`, onclick: () => {
    const n = document.getElementById(`turn-${i}`); if (n) { n.scrollIntoView({ behavior: "smooth", block: "center" }); n.classList.add("flash"); setTimeout(() => n.classList.remove("flash"), 1500); } } });
  box.replaceChildren(
    el("div", { class: "card" },
      el("h2", { text: "Hasil evaluasi otomatis" }),
      el("div", { class: "tiles" },
        el("div", { class: "tile" }, el("div", { class: "v", text: `${ev.persen}%` }), el("div", { class: "k", text: "nilai tertimbang" })),
        el("div", { class: "tile" }, el("div", { class: "v", text: `${ev.nilai}/${ev.nilai_maks}` }), el("div", { class: "k", text: "Σ skor × bobot" })),
        el("div", { class: "tile" }, el("div", { class: "v", text: ev.source }), el("div", { class: "k", text: "sumber penilaian" }))),
      el("div", { class: "notice", text: ev.catatan }),
      ev.warnings.length ? el("details", {}, el("summary", { text: `${ev.warnings.length} peringatan` }), el("ul", {}, ev.warnings.map((w) => el("li", { text: w })))) : null,
      ...ev.kompetensi.map((k) => el("div", { class: "komp" },
        el("div", { class: "komp-head" },
          el("b", { text: k.nama }),
          el("span", { class: `score s${k.skor}`, text: `skor ${k.skor}/3` }),
          el("span", { class: "muted", text: `bobot ${k.bobot} · ${k.terpenuhi}/${k.jumlah_poin} poin (ambang ${k.ambang.join("/")})` })),
        k.deskriptor[k.skor] ? el("div", { class: "muted", text: k.deskriptor[k.skor] }) : null,
        el("ul", { class: "checklist" }, k.poin.map((p) => el("li", { class: p.terpenuhi ? "ok" : "no" },
          el("span", { text: p.terpenuhi ? "✓ " : "✗ " }), p.teks, " ", ...p.sumber.map(chip),
          p.alasan ? el("div", { class: "muted", text: p.alasan }) : null)))))));
  box.scrollIntoView({ behavior: "smooth" });
}

// ------------------------------------------------------------------ aksi
async function sendTurn({ blob, text }) {
  const form = new FormData();
  if (blob) form.append("audio", blob, "giliran.wav");
  if (text) form.append("text", text);
  form.append("to", target());
  setStatus(blob ? "Mengenali ucapan…" : "Mengirim…");
  $("ptt").disabled = true; $("btn-send").disabled = true;
  try {
    const r = await api(`/api/sim/sessions/${session.id}/turn`, { method: "POST", form });
    if (r.warning) { setStatus(r.warning); return; }
    session.turns.push(r.student);
    $("chat").append(bubble(r.student));
    if (r.cards.length) await appendCards(r.cards);
    if (r.patient) { session.turns.push(r.patient); $("chat").append(bubble(r.patient)); }
    scrollChat();
    const t = r.timings;
    setStatus(`STT ${t.stt ?? "-"} s · pasien ${t.llm ?? "-"} s · total ${t.total} s`);
  } catch (e) { setStatus(""); notice($("msg"), e.message, "err"); }
  finally { $("ptt").disabled = false; $("btn-send").disabled = false; }
}

let pressing = false;
async function pttDown() {
  if (pressing || !session || session.status !== "active" || $("ptt").disabled) return;
  pressing = true;
  try { await ptt.init(); } catch (e) { pressing = false; notice($("msg"), e.message, "err"); return; }
  if (!pressing) return;  // dilepas sebelum mikrofon siap
  ptt.start();
  $("ptt").classList.add("live"); setStatus("● Merekam… lepas untuk mengirim");
}
async function pttUp() {
  if (!pressing) return;
  pressing = false;
  $("ptt").classList.remove("live");
  if (!ptt.recording) return;
  const { blob, seconds } = ptt.stop();
  if (seconds < 0.4) { setStatus("Terlalu singkat: tahan tombol selama berbicara."); return; }
  await sendTurn({ blob });
}
$("ptt").addEventListener("pointerdown", (e) => { e.preventDefault(); pttDown(); });
["pointerup", "pointerleave", "pointercancel"].forEach((ev) => $("ptt").addEventListener(ev, pttUp));
const typing = () => ["TEXTAREA", "INPUT", "SELECT"].includes(document.activeElement?.tagName);
document.addEventListener("keydown", (e) => { if (e.code === "Space" && !e.repeat && !typing() && !$("session").hidden) { e.preventDefault(); pttDown(); } });
document.addEventListener("keyup", (e) => { if (e.code === "Space" && !typing()) { e.preventDefault(); pttUp(); } });

$("btn-send").onclick = () => { const text = $("typed").value.trim(); if (text) { $("typed").value = ""; sendTurn({ text }); } };
$("typed").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("btn-send").click(); });

$("btn-finish").onclick = async () => {
  if (!confirm("Akhiri simulasi dan jalankan penilaian? Setelah ini tidak bisa menambah giliran.")) return;
  $("btn-finish").disabled = true; setStatus("Menilai dengan rubrik… (bisa 10–60 detik)");
  try { await openSession(await api(`/api/sim/sessions/${session.id}/finish`, { method: "POST" })); }
  catch (e) { notice($("msg"), e.message, "err"); }
  finally { $("btn-finish").disabled = false; setStatus(""); }
};

$("btn-start").onclick = async () => {
  const student = $("student").value.trim();
  if (!$("script").value) return notice($("msg"), "Belum ada script soal yang valid.", "err");
  if (!student) return notice($("msg"), "Isi nama mahasiswa.", "err");
  try {
    localStorage.setItem("osce_sim_student", student);
    await openSession(await api("/api/sim/sessions", { method: "POST",
      json: { script_id: $("script").value, student_name: student, doctor_id: $("voice").value || null } }));
  } catch (e) { notice($("msg"), e.message, "err"); }
};

$("btn-reload").onclick = async () => { await api("/api/sim/scripts/reload", { method: "POST" }); await loadSetup(); };

async function loadSetup() {
  const [lib, doctors, sessions] = await Promise.all([api("/api/sim/scripts"), api("/api/doctors"), api("/api/sim/sessions")]);
  scripts = lib.scripts;
  $("script").replaceChildren(...scripts.map((s) => el("option", { value: s.id, text: `${s.judul}${s.status === "draft" ? " [DRAFT]" : ""}` })));
  const info = () => { const s = scripts.find((x) => x.id === $("script").value);
    $("script-info").textContent = s ? `${s.sistem} · ${s.waktu_menit} menit · pasien ${s.pasien.nama} (${s.pasien.usia}) · ${s.hasil.length} hasil pemeriksaan` : ""; };
  $("script").onchange = info; info();
  const errs = Object.entries(lib.errors);
  $("script-errors").replaceChildren(...errs.map(([f, e]) => el("div", { class: "notice err", text: `${f}: ${e}` })));
  $("voice").replaceChildren(el("option", { value: "", text: "— tanpa profil —" }),
    ...doctors.map((d) => el("option", { value: d.id, text: `${d.name} (${d.enroll_seconds}s)` })));
  $("student").value = localStorage.getItem("osce_sim_student") || "";
  $("history").replaceChildren(...(sessions.length ? sessions.map((s) => el("tr", { style: "cursor:pointer", onclick: async () => openSession(await api(`/api/sim/sessions/${s.id}`)) },
    el("td", { class: "mono", text: s.created_at.replace("T", " ").slice(0, 16) }), el("td", { text: s.student_name }),
    el("td", { text: s.script_id }), el("td", { text: s.n_turns }), el("td", { text: s.persen !== null ? `${s.persen}%` : "-" }),
    el("td", {}, el("span", { class: `pill ${s.status === "finished" ? "done" : "processing"}`, text: s.status }))))
    : [el("tr", {}, el("td", { colspan: 6, class: "muted", text: "Belum ada sesi." }))]));
}

(async () => {
  try {
    const id = new URLSearchParams(location.search).get("id");
    if (id) await openSession(await api(`/api/sim/sessions/${id}`));
    else await loadSetup();
  } catch (e) { notice($("msg"), e.message, "err"); await loadSetup().catch(() => {}); }
})();
