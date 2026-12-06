"""Komposisi dependency (dibangun sekali saat startup server)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from app.config import Settings
from app.core.job_queue import JobQueue
from app.core.model_slot import GpuModelSlot
from app.core.providers import ProviderStore
from app.llm.backends import DeepSeekBackend, LlamaCppBackend, OllamaBackend
from app.ml.speaker_embedding import load_embedder
from app.ml.speaker_role import SpeakerRoleClassifier
from app.ml.text_intent import IntentClassifier
from app.nlp.lexicon import MedicalLexicon
from app.osce.script import ScriptLibrary
from app.pipeline.orchestrator import PipelineContext, process_job
from app.pipeline.stage2_asr import WhisperASR, load_glossary_prompt
from app.pipeline.stt_groq import GroqASR
from app.storage.db import Repository

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    repo: Repository
    ctx: PipelineContext
    queue: JobQueue
    embedder: Any | None
    providers: ProviderStore
    scripts: ScriptLibrary

    def update_providers(self, patch: dict[str, Any]) -> dict[str, Any]:
        cfg, changed = self.providers.update(patch)
        for name in changed:
            self.ctx.slot.reset(name)
        self.ctx.has_llm = cfg.llm_provider != "none"
        log.info("Provider diganti: %s (dimuat ulang: %s)", self.providers.describe(), sorted(changed))
        return self.providers.masked()

    def reload_classifiers(self) -> dict[str, str]:
        self.ctx.speaker_clf = SpeakerRoleClassifier.load(self.settings.speaker_model_path)
        self.ctx.intent_clf = IntentClassifier.load(self.settings.intent_model_path)
        return {"speaker": self.ctx.speaker_clf.description, "intent": self.ctx.intent_clf.description}


def _model_factories(s: Settings, providers: ProviderStore | None = None) -> dict[str, Callable[[], Any]]:
    """Factory dibaca saat model dimuat -> provider yang diganti dari web langsung berlaku
    (setelah `GpuModelSlot.reset`). Tanpa `providers`, dipakai default Settings (.env)."""
    providers = providers or ProviderStore(s.provider_settings_path, s)

    def make_asr() -> Any:
        p = providers.get()
        if p.stt_provider == "groq":
            return GroqASR(p.groq_api_key, p.groq_model, s.language)
        device = s.whisper_device
        compute = s.whisper_compute_type
        if device == "cpu" and compute.endswith("float16"):
            compute = "int8"  # float16 tidak didukung CPU
        return WhisperASR(s.whisper_model, device, compute, s.models_dir / "whisper", s.language,
                          s.whisper_beam_size)

    def make_llm() -> Any:
        p = providers.get()
        if p.llm_provider == "ollama":
            return OllamaBackend(s.ollama_url, p.ollama_model, s.llm_ctx, s.llm_timeout_s,
                                 unload_after=s.gpu_swap_policy == "swap")
        if p.llm_provider == "deepseek":
            return DeepSeekBackend(p.deepseek_api_key, p.deepseek_model, s.deepseek_url,
                                   min(s.llm_timeout_s, 180))
        if p.llm_provider == "llamacpp":
            return LlamaCppBackend(s.llamacpp_model_path, s.llamacpp_n_gpu_layers, s.llm_ctx)
        raise RuntimeError("LLM backend = none")

    return {"asr": make_asr, "llm": make_llm}


def _gpu_predicate(s: Settings, providers: ProviderStore) -> Callable[[str], bool]:
    def is_gpu(name: str) -> bool:
        p = providers.get()
        if name == "asr":
            return p.stt_provider == "local" and s.whisper_device != "cpu"
        if name == "llm":
            return p.llm_provider in ("ollama", "llamacpp")
        return True
    return is_gpu


def build_services(s: Settings) -> Services:
    s.ensure_dirs()
    repo = Repository(s.db_path)
    embedder = load_embedder(s.use_ecapa, s.models_dir)
    providers = ProviderStore(s.provider_settings_path, s)
    ctx = PipelineContext(
        settings=s,
        repo=repo,
        slot=GpuModelSlot(_model_factories(s, providers), s.gpu_swap_policy, _gpu_predicate(s, providers)),
        speaker_clf=SpeakerRoleClassifier.load(s.speaker_model_path),
        intent_clf=IntentClassifier.load(s.intent_model_path),
        lexicon=MedicalLexicon.from_file(s.lexicon_path),
        glossary_prompt=load_glossary_prompt(s.glossary_path),
        embedder=embedder,
        has_llm=providers.get().llm_provider != "none",
    )
    queue = JobQueue(lambda job_id: process_job(ctx, job_id))
    return Services(settings=s, repo=repo, ctx=ctx, queue=queue, embedder=embedder, providers=providers,
                    scripts=ScriptLibrary(s.osce_scripts_dir))
