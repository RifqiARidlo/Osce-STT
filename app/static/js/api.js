// Utilitas bersama: fetch API (+token), helper DOM, header navigasi.
import { mountGuide } from "./guide.js";
const TOKEN_KEY = "osce_access_token";

// Login otomatis dari launcher lokal: http://127.0.0.1:8000/sim#token=XXXX
// Fragment (#) tidak pernah dikirim ke server/proxy, lalu langsung dihapus dari address bar & history.
{
  const m = location.hash.match(/(?:^#|&)token=([^&]+)/);
  if (m) {
    localStorage.setItem(TOKEN_KEY, decodeURIComponent(m[1]));
    history.replaceState(null, "", location.pathname + location.search);
  }
}

export async function api(path, { method = "GET", json, form } = {}) {
  const headers = {};
  const token = localStorage.getItem(TOKEN_KEY);
  if (token) headers["X-Access-Token"] = token;
  let body;
  if (json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
  if (form !== undefined) body = form;
  const res = await fetch(path, { method, headers, body });
  if (res.status === 401) {
    const t = prompt("Server meminta token akses (APP_ACCESS_TOKEN):");
    if (t) { localStorage.setItem(TOKEN_KEY, t.trim()); return api(path, { method, json, form }); }
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    const detail = data && data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : res.statusText;
    throw new Error(`${res.status}: ${detail}`);
  }
  return data;
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "value") node.value = v; // textarea/select tidak membaca atribut value
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k in node && typeof v !== "string") node[k] = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

export const pct = (x) => `${(100 * (x || 0)).toFixed(0)}%`;
export const fmtTime = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export function notice(container, msg, kind = "") {
  container.replaceChildren(el("div", { class: `notice ${kind}`, text: msg }));
}

export function header(active) {
  const links = [["/", "Rekam Sesi"], ["/sim", "Simulasi OSCE"], ["/enroll", "Enrollment Suara"], ["/cases", "Bank Kasus OSCE"],
    ["/metrics", "Evaluasi ML"], ["/settings", "Pengaturan"]];
  const health = el("span", { class: "health", text: "memeriksa server…" });
  const toggle = el("button", { class: "nav-toggle", type: "button", "aria-label": "Menu navigasi",
    "aria-expanded": "false", "aria-controls": "nav-menu", text: "☰" });
  const bar = el("header", { class: "top" },
    el("span", { class: "title", text: "Medical STT · OSCE Case Bank" }),
    el("div", { class: "menu", id: "nav-menu" },
      el("nav", { "aria-label": "Navigasi utama" }, links.map(([href, label]) =>
        el("a", { href, class: href === active ? "active" : "", "aria-current": href === active ? "page" : null, text: label }))),
      health),
    toggle);
  const setOpen = (open) => { bar.classList.toggle("open", open); toggle.setAttribute("aria-expanded", String(open)); };
  toggle.addEventListener("click", () => setOpen(!bar.classList.contains("open")));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setOpen(false); });
  document.addEventListener("click", (e) => { if (!bar.contains(e.target)) setOpen(false); });
  document.body.prepend(bar);
  mountGuide();
  // Chip navbar: ringkas (provider saja); detail lengkap di tooltip & di menu HP.
  const showHealth = (short, full) => {
    health.replaceChildren(el("span", { class: "short", text: short }), el("span", { class: "full", text: full }));
    health.title = full;
  };
  api("/api/health").then((h) => {
    const name = (s) => String(s || "-").split(":")[0];
    showHealth(`STT ${name(h.stt)} · LLM ${name(h.llm_model)}`,
      `STT ${h.stt} · LLM ${h.llm_model} · intent: ${h.intent_model}`);
  }).catch((e) => { showHealth("Server tidak terjangkau", `server tidak terjangkau (${e.message})`); });
}

const MY_JOBS = "osce_my_jobs";
export function rememberJob(id) {
  const jobs = JSON.parse(localStorage.getItem(MY_JOBS) || "[]").filter((j) => j !== id);
  jobs.unshift(id);
  localStorage.setItem(MY_JOBS, JSON.stringify(jobs.slice(0, 20)));
}
export const myJobs = () => JSON.parse(localStorage.getItem(MY_JOBS) || "[]");
