"""
Capability readiness: can Voicebox speak, dictate, transcribe and polish text
right now, and if not, what fixes it.

Each capability maps to the one model it needs and gets exactly one state:

    ready           weights are on disk (they load on first use)
    not_downloaded  weights are missing; fix = download
    downloading     a download is in flight; ``progress`` is 0-100
    loading         weights are on disk and being loaded into memory
    needs_setup     the engine's package or runtime is missing; fix = choose_another
    error           the last download or load failed; fix = retry

Served by ``GET /system/readiness``. The response shape is versioned with
``schema_version``; consumers (the readiness banners, the rail popover and
the first-run wizard) rely on it, so add fields rather than change them.
"""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

SCHEMA_VERSION = 1

DEFAULT_SPEECH_MODEL = "qwen-tts-1.7B"

CAPABILITY_LABELS = {
    "speech": "Speech",
    "dictation": "Dictation",
    "transcription": "Transcription",
    "writing_help": "Writing help",
}


def config_is_downloaded(cfg) -> bool:
    """Same rule as /models/status: main repo plus any auxiliary repos."""
    from ..backends.base import ANY_WEIGHT_EXTENSIONS, is_model_cached

    return all(
        is_model_cached(repo, weight_extensions=ANY_WEIGHT_EXTENSIONS) for repo in (cfg.hf_repo_id, *cfg.aux_hf_repo_ids)
    )


def _download_task(model_name: str):
    from ..utils.tasks import get_task_manager

    return next((t for t in get_task_manager().get_active_downloads() if t.model_name == model_name), None)


def _progress_percent(model_name: str) -> Optional[float]:
    from ..utils.progress import get_progress_manager

    info = get_progress_manager().get_progress(model_name) or {}
    if info.get("status") not in ("downloading", "extracting"):
        return None
    value = info.get("progress")
    if isinstance(value, (int, float)):
        return round(max(0.0, min(100.0, float(value))), 1)
    return None


def _size_text(size_mb: Optional[int]) -> str:
    if not size_mb:
        return ""
    return f" ({size_mb / 1024:.1f} GB)" if size_mb >= 1024 else f" ({size_mb} MB)"


def model_capability(capability: str, cfg, *, loading: Optional[set[str]] = None) -> dict[str, Any]:
    """Readiness of one capability backed by the local model ``cfg``."""
    from ..backends import engine_unavailable_reason
    from ..backends.base import model_load_error, models_loading

    label = CAPABILITY_LABELS[capability]
    entry: dict[str, Any] = {
        "id": capability,
        "label": label,
        "state": "ready",
        "engine": cfg.engine,
        "model_name": cfg.model_name,
        "display_name": cfg.display_name,
        "size_mb": cfg.size_mb or None,
        "progress": None,
        "remote": False,
        "reason": None,
        "fix": None,
    }

    unavailable = engine_unavailable_reason(cfg.engine)
    if unavailable:
        entry.update(
            state="needs_setup",
            reason=f"{label} isn't ready: {cfg.display_name} can't run here. {unavailable}",
            fix="choose_another",
        )
        return entry

    task = _download_task(cfg.model_name)
    if task is not None and task.status == "error":
        entry.update(
            state="error",
            reason=f"{label} isn't ready: downloading {cfg.display_name} failed. {task.error or ''}".strip(),
            fix="retry",
        )
        return entry
    if task is not None:
        entry.update(
            state="downloading",
            progress=_progress_percent(cfg.model_name),
            reason=f"{label} isn't ready: {cfg.display_name} is downloading.",
        )
        return entry

    downloaded = config_is_downloaded(cfg)
    if not downloaded:
        entry.update(
            state="not_downloaded",
            reason=f"{label} isn't ready: {cfg.display_name} isn't downloaded{_size_text(cfg.size_mb)}.",
            fix="download",
        )
        return entry

    load_error = model_load_error(cfg.model_name)
    if load_error and cfg.model_name not in (loading if loading is not None else models_loading()):
        entry.update(
            state="error",
            reason=f"{label} isn't ready: {cfg.display_name} failed to load. {load_error}".strip(),
            fix="retry",
        )
        return entry

    if cfg.model_name in (loading if loading is not None else models_loading()):
        entry.update(state="loading", reason=f"{cfg.display_name} is loading.")
    return entry


def _unknown_model(capability: str, model_name: str) -> dict[str, Any]:
    label = CAPABILITY_LABELS[capability]
    return {
        "id": capability,
        "label": label,
        "state": "needs_setup",
        "engine": None,
        "model_name": model_name,
        "display_name": model_name,
        "size_mb": None,
        "progress": None,
        "remote": False,
        "reason": f"{label} isn't ready: unknown model '{model_name}'.",
        "fix": "choose_another",
    }


def get_readiness(db: Session, speech_model: Optional[str] = None) -> dict[str, Any]:
    from ..backends import get_llm_model_configs, get_model_config, get_stt_model_configs
    from ..backends.base import models_loading
    from . import accelerator
    from . import settings as settings_service

    loading = models_loading()
    capabilities: list[dict[str, Any]] = []

    speech_name = speech_model or DEFAULT_SPEECH_MODEL
    speech_cfg = get_model_config(speech_name)
    non_speech = {c.model_name for c in (*get_stt_model_configs(), *get_llm_model_configs())}
    if speech_cfg is None or speech_name in non_speech:
        capabilities.append(_unknown_model("speech", speech_name))
    else:
        capabilities.append(model_capability("speech", speech_cfg, loading=loading))

    capture = settings_service.get_capture_settings(db)
    stt_cfg = next((c for c in get_stt_model_configs() if c.model_size == capture.stt_model), None)
    for capability in ("dictation", "transcription"):
        if stt_cfg is None:
            capabilities.append(_unknown_model(capability, f"whisper-{capture.stt_model}"))
        else:
            capabilities.append(model_capability(capability, stt_cfg, loading=loading))

    if capture.custom_llm_endpoint and capture.custom_llm_model:
        capabilities.append(
            {
                "id": "writing_help",
                "label": CAPABILITY_LABELS["writing_help"],
                "state": "ready",
                "engine": "custom",
                "model_name": None,
                "display_name": capture.custom_llm_model,
                "size_mb": None,
                "progress": None,
                "remote": True,
                "reason": None,
                "fix": None,
            }
        )
    else:
        llm_cfg = next((c for c in get_llm_model_configs() if c.model_size == capture.llm_model), None)
        if llm_cfg is None:
            capabilities.append(_unknown_model("writing_help", f"qwen-llm-{capture.llm_model}"))
        else:
            capabilities.append(model_capability("writing_help", llm_cfg, loading=loading))

    report = accelerator.get_report()
    return {
        "schema_version": SCHEMA_VERSION,
        "capabilities": capabilities,
        "accelerator": {
            "selected": report["selected"],
            "status": report["status"],
            "fallback_to_cpu": report["fallback_to_cpu"],
            "reason": report["reason"],
            "suggested_fix": report["suggested_fix"],
        },
    }


def require_speech_model_downloaded(engine: str, model_size: Optional[str]) -> None:
    """Raise 409 if the TTS model for ``engine``/``model_size`` isn't on disk.

    Used by /generate when the caller opts out of download-on-generate, so a
    missing model is reported instead of silently fetched.
    """
    from fastapi import HTTPException

    from ..backends import find_model_config, get_tts_model_configs

    cfg = find_model_config(get_tts_model_configs(), engine, model_size or "default")
    if cfg is None:
        return
    entry = model_capability("speech", cfg)
    if entry["state"] in ("ready", "loading"):
        return
    raise HTTPException(
        status_code=409,
        detail={
            "code": f"speech_{entry['state']}",
            "message": entry["reason"],
            "capability": "speech",
            "state": entry["state"],
            "model_name": cfg.model_name,
            "display_name": cfg.display_name,
            "size_mb": cfg.size_mb or None,
        },
    )
