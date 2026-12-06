"""Simulasi OSCE: loader script, pemicu hasil, evaluasi rubrik, provider store, Groq parser, dan alur API."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.core.model_slot import GpuModelSlot
from app.core.providers import ProviderStore
from app.core.services import build_services
from app.osce.engine import detect_triggers, evaluate, patient_system_prompt
from app.osce.script import OsceScript, ScriptLibrary
from app.pipeline.stt_groq import GroqASR
from test_pipeline import make_settings

TOKEN = "token-uji-123"
AUTH = {"x-access-token": TOKEN}

MINI = {
    "id": "uji_nyeri_dada", "judul": "Uji – Nyeri dada", "sistem": "Kardiovaskular", "waktu_menit": 10,
    "skenario": "Laki-laki 50 tahun nyeri dada.", "tugas": ["Anamnesis", "Usulkan penunjang"],
    "pasien": {"identitas": {"nama": "Pak Uji", "usia": "50 tahun", "jenis_kelamin": "Laki-laki"},
               "fakta": [{"topik": "Keluhan utama", "jawaban": "Nyeri dada kiri"},
                         {"topik": "Onset", "jawaban": "Sejak 2 jam lalu"}],
               "negatif": ["demam"], "pertanyaan_wajib": ["Saya sakit apa, Dok?"]},
    "hasil": [{"id": "ekg", "nama": "EKG", "kategori": "penunjang", "isi": "ST elevasi II, III, aVF",
               "gambar": ["ekg.png"], "pemicu": ["ekg", "rekam jantung"]},
              {"id": "tv", "nama": "Tanda vital", "kategori": "tanda_vital", "isi": "TD 130/80", "pemicu": ["tensi"]}],
    "rubrik": [{"id": "anamnesis", "nama": "Anamnesis", "bobot": 2, "ambang": [1, 2, 3],
                "poin": [{"id": "p_onset", "teks": "Onset", "kata_kunci": ["sejak kapan"]},
                         {"id": "p_karakter", "teks": "Karakter nyeri", "kata_kunci": ["seperti apa"]},
                         {"id": "p_alergi", "teks": "Alergi", "kata_kunci": ["alergi"]}]},
               {"id": "penunjang", "nama": "Penunjang", "bobot": 1, "ambang": [1, 1, 1],
                "poin": [{"id": "p_ekg", "teks": "Usul EKG + interpretasi"}]}],
    "kunci": {"diagnosis_kerja": "IMA inferior", "diagnosis_banding": ["Diseksi aorta"]},
}


def _write_script(root: Path, data=MINI, image=True) -> Path:
    folder = root / data["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "script.json").write_text(json.dumps(data), encoding="utf-8")
    if image:
        (folder / "ekg.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return folder


class SimLLM:
    """LLM palsu: chat = jawaban pasien, generate_json = penilaian (onset terpenuhi di giliran 1)."""
    name = "sim-llm"

    def __init__(self):
        self.chat_calls = []

    def chat(self, system, messages, temperature=0.6, max_tokens=300):
        self.chat_calls.append((system, messages))
        return "Pasien: Sejak dua jam lalu, Dok. (memegangi dada)"

    def generate_json(self, system, user, schema):
        ids = schema["properties"]["poin"]["items"]["properties"]["poin_id"]["enum"]
        out = []
        for pid in ids:
            if pid == "p_onset":
                out.append({"poin_id": pid, "terpenuhi": True, "sumber": [1], "alasan": "ditanya"})
            elif pid == "p_alergi":  # terpenuhi tanpa sumber -> harus ditolak
                out.append({"poin_id": pid, "terpenuhi": True, "sumber": [], "alasan": "?"})
            else:
                out.append({"poin_id": pid, "terpenuhi": False, "sumber": [], "alasan": ""})
        return json.dumps({"poin": out})

    def close(self):
        pass


# ------------------------------------------------------------------ unit
def test_library_validates_and_reports_missing_image(tmp_path):
    _write_script(tmp_path)
    bad = dict(MINI, id="rusak", hasil=[dict(MINI["hasil"][0], gambar=["tidak_ada.png"])])
    _write_script(tmp_path, bad, image=False)
    lib = ScriptLibrary(tmp_path)
    assert list(lib.scripts) == ["uji_nyeri_dada"]
    assert "rusak" in lib.errors and "tidak_ada.png" in lib.errors["rusak"]
    with pytest.raises(KeyError):
        lib.image_path("uji_nyeri_dada", "../script.json")


def test_triggers_prompt_and_student_view_do_not_leak_key():
    script = OsceScript.model_validate(MINI)
    assert [h.id for h in detect_triggers(script, "Saya usulkan pemeriksaan EKG, Pak.", set())] == ["ekg"]
    assert detect_triggers(script, "Saya usulkan pemeriksaan EKG", {"ekg"}) == []
    assert detect_triggers(script, "Bapak merokok?", set()) == []
    prompt = patient_system_prompt(script)
    assert "Nyeri dada kiri" in prompt and "IMA inferior" not in prompt and "Onset" in prompt
    view = json.dumps(script.student_view())
    assert "IMA inferior" not in view and "ST elevasi" not in view and "Sejak 2 jam" not in view


def test_evaluate_requires_valid_source_and_scores_by_threshold():
    script = OsceScript.model_validate(MINI)
    turns = [{"idx": 1, "speaker": "MAHASISWA", "text": "Sejak kapan nyerinya, Pak?", "meta": {}},
             {"idx": 2, "speaker": "PASIEN", "text": "Dua jam lalu.", "meta": {}}]
    ev = evaluate(script, turns, SimLLM())
    anam = ev["kompetensi"][0]
    ok = {p["id"]: p["terpenuhi"] for p in anam["poin"]}
    assert ok == {"p_onset": True, "p_karakter": False, "p_alergi": False}
    assert anam["skor"] == 1 and any("p_alergi" in w for w in ev["warnings"])
    assert ev["nilai"] == 1 * 2 + 0 * 1 and ev["nilai_maks"] == 9

    ev_kw = evaluate(script, turns, None)  # fallback kata kunci
    assert ev_kw["source"] == "keyword" and ev_kw["kompetensi"][0]["poin"][0]["terpenuhi"]


def test_provider_store_masks_and_reports_changes(tmp_path):
    s = make_settings(tmp_path)
    store = ProviderStore(tmp_path / "prov.json", s)
    cfg, changed = store.update({"llm_provider": "deepseek", "deepseek_api_key": "sk-rahasia-1234567890"})
    assert cfg.llm_provider == "deepseek" and changed == {"llm"}
    masked = store.masked()
    assert "rahasia" not in json.dumps(masked) and masked["deepseek_api_key"].endswith("7890")
    _, changed = store.update({"deepseek_api_key": ""})  # kosong = tidak diubah
    assert changed == set() and store.get().deepseek_api_key == "sk-rahasia-1234567890"
    assert ProviderStore(tmp_path / "prov.json", s).get().llm_provider == "deepseek"  # tersimpan
    _, changed = store.update({"stt_provider": "groq"})
    assert changed == {"asr"}


def test_groq_parser_words_and_segment_fallback():
    data = {"words": [{"word": " Selamat", "start": 0.0, "end": 0.4}, {"word": "pagi", "start": 0.4, "end": 0.7}],
            "segments": [{"start": 0.0, "end": 0.7, "avg_logprob": -0.1}]}
    words = GroqASR._parse(data, offset=600.0)
    assert [w.text for w in words] == ["Selamat", "pagi"] and words[0].start == 600.0
    words = GroqASR._parse({"segments": [{"start": 1.0, "end": 2.0, "text": "ada batuk"}]}, offset=0)
    assert [w.text for w in words] == ["ada", "batuk"] and words[1].end == pytest.approx(2.0)
    with pytest.raises(RuntimeError):
        GroqASR(api_key="")


# ------------------------------------------------------------------ API
@pytest.fixture
def sim_client(tmp_path, monkeypatch):
    scripts_dir = tmp_path / "osce_scripts"
    _write_script(scripts_dir)
    settings = make_settings(tmp_path, access_token=TOKEN, osce_scripts_dir=scripts_dir,
                             speaker_model_path=tmp_path / "models/speaker_role/model.joblib",
                             intent_model_path=tmp_path / "models/text_intent/model.joblib")
    llm = SimLLM()

    def fake_build_services(s):
        svc = build_services(s)
        svc.ctx.slot = GpuModelSlot({"asr": lambda: None, "llm": lambda: llm}, "swap")
        return svc

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "build_services", fake_build_services)
    with TestClient(main.app) as c:
        c.llm = llm
        yield c


def test_sim_api_flow(sim_client):
    c = sim_client
    lib = c.get("/api/sim/scripts", headers=AUTH).json()
    assert [s["id"] for s in lib["scripts"]] == ["uji_nyeri_dada"]
    assert "kunci" not in json.dumps(lib) and "rubrik" not in lib["scripts"][0]

    sess = c.post("/api/sim/sessions", headers=AUTH, json={"script_id": "uji_nyeri_dada", "student_name": "Mhs"}).json()
    sid = sess["id"]
    r = c.post(f"/api/sim/sessions/{sid}/turn", headers=AUTH, data={"text": "Sejak kapan nyerinya, Pak?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["student"]["idx"] == 1 and body["patient"]["text"].startswith("Sejak dua jam")  # prefix "Pasien:" dibuang
    assert body["student"]["meta"]["intent"]

    r = c.post(f"/api/sim/sessions/{sid}/turn", headers=AUTH, data={"text": "Saya minta EKG", "to": "penguji"}).json()
    assert r["patient"] is None and [x["id"] for x in r["cards"]] == ["ekg"]
    img = c.get(r["cards"][0]["gambar"][0], headers=AUTH)
    assert img.status_code == 200 and img.content.startswith(b"\x89PNG")
    # giliran ke penguji tidak masuk riwayat chat pasien
    c.post(f"/api/sim/sessions/{sid}/turn", headers=AUTH, data={"text": "Ada alergi obat?"})
    assert all("EKG" not in m["content"] for m in c.llm.chat_calls[-1][1])

    r = c.post(f"/api/sim/sessions/{sid}/reveal", headers=AUTH, json={"hasil_id": "tv"}).json()
    assert r["cards"][0]["id"] == "tv"

    done = c.post(f"/api/sim/sessions/{sid}/finish", headers=AUTH).json()
    assert done["status"] == "finished" and done["evaluation"]["kompetensi"][0]["poin"][0]["terpenuhi"]
    assert set(done["revealed"]) == {"ekg", "tv"}
    assert c.post(f"/api/sim/sessions/{sid}/turn", headers=AUTH, data={"text": "halo"}).status_code == 409
    assert c.get("/api/sim/sessions", headers=AUTH).json()[0]["persen"] is not None


def test_settings_api_masks_keys(sim_client):
    c = sim_client
    v = c.put("/api/settings/providers", headers=AUTH,
              json={"llm_provider": "deepseek", "deepseek_api_key": "sk-abcdef1234567890"}).json()
    assert v["active"]["llm"].startswith("deepseek") and "abcdef" not in json.dumps(v)
    assert c.get("/api/health").json()["llm_backend"] == "deepseek"
    assert c.get("/api/settings/providers").status_code == 401


def test_slot_does_not_evict_gpu_model_for_cloud_provider():
    from app.core.model_slot import GpuModelSlot

    closed = []

    class M:
        def __init__(self, n):
            self.n = n

        def close(self):
            closed.append(self.n)

    gpu = {"asr": True, "llm": False}  # Whisper lokal + LLM cloud
    slot = GpuModelSlot({"asr": lambda: M("asr"), "llm": lambda: M("llm")}, "swap", lambda n: gpu[n])
    with slot.use("asr"):
        pass
    with slot.use("llm"):
        pass
    assert closed == [] and sorted(slot.loaded) == ["asr", "llm"]
    gpu["llm"] = True  # ganti ke LLM lokal -> swap berlaku lagi
    slot.reset("llm")
    with slot.use("llm"):
        pass
    assert closed == ["llm", "asr"] and slot.loaded == ["llm"]


def test_triggers_tolerate_asr_misspelling_but_not_other_words():
    from app.osce.engine import detect_triggers
    from app.osce.script import OsceScript

    data = json.loads(json.dumps(MINI))
    data["hasil"] += [
        {"id": "ro", "nama": "Rontgen", "kategori": "penunjang", "isi": "normal", "pemicu": ["rontgen thorax"]},
        {"id": "insp", "nama": "Inspeksi", "kategori": "fisik", "isi": "simetris", "pemicu": ["inspeksi"]},
        {"id": "trop", "nama": "Troponin", "kategori": "penunjang", "isi": "0,4", "pemicu": ["troponin"]},
    ]
    sc = OsceScript.model_validate(data)
    ids = lambda t: {h.id for h in detect_triggers(sc, t, set())}  # noqa: E731
    assert ids("Saya minta rongten torax ya") == {"ro"}           # transposisi + 1 huruf hilang
    assert ids("cek tropponin") == {"trop"}
    assert ids("Ada riwayat infeksi?") == set()                    # inspeksi vs infeksi: beda makna
    assert ids("periksa egk") == set() and ids("periksa ekg") == {"ekg"}  # kata pendek wajib persis
    assert ids("thorax rontgen") == set()                          # urutan kata frasa tetap dijaga


def test_groq_retries_on_rate_limit(monkeypatch):
    import numpy as np

    from app.pipeline import stt_groq

    assert stt_groq._retry_after("2", "") == 2.0
    assert stt_groq._retry_after(None, "Please try again in 1m2.5s. Need more") == 62.5
    assert stt_groq._retry_after(None, "no hint") == 3.0
    slept, calls = [], []

    def fake_once(self, audio, prompt):
        calls.append(1)
        if len(calls) < 3:
            raise stt_groq._RateLimited(4.0, "rate limit")
        return {"text": "ada batuk", "segments": [{"start": 0.0, "end": 1.0, "text": "ada batuk"}]}

    monkeypatch.setattr(stt_groq.GroqASR, "_request_once", fake_once)
    monkeypatch.setattr(stt_groq.time, "sleep", slept.append)
    asr = stt_groq.GroqASR(api_key="gsk_test")
    assert [w.text for w in asr.transcribe(np.zeros(16000, dtype=np.float32))] == ["ada", "batuk"]
    assert slept == [4.0, 4.0]
    slept.clear()

    def always_limited(self, audio, prompt):
        raise stt_groq._RateLimited(4.0, "rate limit")

    monkeypatch.setattr(stt_groq.GroqASR, "_request_once", always_limited)
    monkeypatch.setattr(stt_groq, "RATE_LIMIT_MAX_WAIT_S", 6.0)
    with pytest.raises(stt_groq.SttError, match="429"):
        asr.transcribe(np.zeros(16000, dtype=np.float32))  # 4 s + 2 s lalu menyerah
    assert slept == [4.0, 2.0]
