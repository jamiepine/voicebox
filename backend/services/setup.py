"""
First-run setup: the system check, starter-voice tiers and the "has setup run" flag.

The wizard in the app reads everything it shows from here so the tier list,
licences and sizes come from the model registry rather than a copy in the
frontend. Every tier only uses weights whose licence permits commercial use;
the Light tier (Kokoro) is the CPU default.
"""

from __future__ import annotations

import os
import platform
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from .. import models
from ..database import (
    Capture as DBCapture,
    Generation as DBGeneration,
    SetupState as DBSetupState,
    VoiceProfile as DBVoiceProfile,
)

SINGLETON_ID = 1

# Below this much RAM a GPU machine still starts on the Light tier.
BALANCED_MIN_RAM_MB = 8 * 1024
# Headroom kept free on top of a tier's download before it counts as fitting.
DISK_HEADROOM_MB = 500
NETWORK_TIMEOUT_SECONDS = 4.0
# Latency above this is shown amber: downloads will work but feel slow.
SLOW_NETWORK_MS = 1500


@dataclass(frozen=True)
class StarterTier:
    id: str
    model_names: tuple[str, ...]
    engine: str
    voice_id: str
    voice_name: str
    language: str = "en"
    model_size: str | None = None


STARTER_TIERS: tuple[StarterTier, ...] = (
    StarterTier("light", ("kokoro",), engine="kokoro", voice_id="af_heart", voice_name="Heart"),
    StarterTier(
        "balanced",
        ("qwen-custom-voice-0.6B",),
        engine="qwen_custom_voice",
        voice_id="Ryan",
        voice_name="Ryan",
        model_size="0.6B",
    ),
    StarterTier(
        "best",
        ("qwen-custom-voice-1.7B",),
        engine="qwen_custom_voice",
        voice_id="Aiden",
        voice_name="Aiden",
        model_size="1.7B",
    ),
)


def get_tier(tier_id: str) -> StarterTier | None:
    return next((t for t in STARTER_TIERS if t.id == tier_id), None)


# ── Setup state ────────────────────────────────────────────────────────


def _has_existing_data(db: Session) -> bool:
    return any(db.query(model.id).first() is not None for model in (DBVoiceProfile, DBGeneration, DBCapture))


def get_state(db: Session) -> DBSetupState:
    """Return the setup row, creating it on first read.

    The first read decides whether this is a fresh install. An install that
    already has profiles, generations or captures predates the wizard, so it is
    marked complete and the wizard never opens for that user.
    """
    row = db.query(DBSetupState).filter(DBSetupState.id == SINGLETON_ID).first()
    if row is None:
        row = DBSetupState(id=SINGLETON_ID)
        if _has_existing_data(db):
            row.completed_at = datetime.now(UTC)
            row.outcome = "existing_install"
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def to_status(row: DBSetupState) -> models.SetupStatusResponse:
    return models.SetupStatusResponse(
        completed=row.completed_at is not None,
        outcome=row.outcome,
        completed_at=row.completed_at,
        starter_tier=row.starter_tier,
        starter_profile_id=row.starter_profile_id,
    )


def complete(db: Session, request: models.SetupCompleteRequest) -> DBSetupState:
    row = get_state(db)
    row.completed_at = datetime.now(UTC)
    row.outcome = "skipped" if request.skipped else "finished"
    if request.starter_tier is not None:
        row.starter_tier = request.starter_tier
    if request.starter_profile_id is not None:
        row.starter_profile_id = request.starter_profile_id
    db.commit()
    db.refresh(row)
    return row


# ── Starter profile ────────────────────────────────────────────────────


async def ensure_starter_profile(db: Session, tier: StarterTier) -> models.VoiceProfileResponse:
    """Return a preset profile for the tier's voice, creating it if needed.

    Reuses an existing profile for the same engine and preset voice so running
    setup again never piles up duplicates.
    """
    from . import profiles

    existing = (
        db.query(DBVoiceProfile)
        .filter(
            DBVoiceProfile.voice_type == "preset",
            DBVoiceProfile.preset_engine == tier.engine,
            DBVoiceProfile.preset_voice_id == tier.voice_id,
        )
        .first()
    )
    if existing is not None:
        return await profiles.get_profile(existing.id, db)

    taken = {name for (name,) in db.query(DBVoiceProfile.name).all()}
    name = tier.voice_name
    suffix = 2
    while name in taken:
        name = f"{tier.voice_name} {suffix}"
        suffix += 1

    return await profiles.create_profile(
        models.VoiceProfileCreate(
            name=name,
            description="Starter voice added during setup.",
            language=tier.language,
            voice_type="preset",
            preset_engine=tier.engine,
            preset_voice_id=tier.voice_id,
            default_engine=tier.engine,
        ),
        db,
    )


# ── System check ───────────────────────────────────────────────────────


def _cache_dir() -> Path:
    from huggingface_hub import constants as hf_constants

    return Path(hf_constants.HF_HUB_CACHE)


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _ram_total_mb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 * 1024), 1)
    except (AttributeError, ValueError, OSError):
        return None


def _disk_free_mb(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(str(_existing_ancestor(path))).free / (1024 * 1024), 1)
    except OSError:
        return None


def _cache_writable(path: Path) -> tuple[bool, str | None]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".voicebox_setup_probe"
        probe.write_text("ok")
        probe.unlink(missing_ok=True)
        return True, None
    except OSError as e:
        return False, str(e)


def _model_host() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _probe_network() -> tuple[bool, float | None, str | None]:
    """Reach the model host once. Returns (reachable, latency_ms, error)."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        return False, None, "offline mode is on (HF_HUB_OFFLINE)"
    request = urllib.request.Request(_model_host(), method="HEAD", headers={"User-Agent": "voicebox-setup"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=NETWORK_TIMEOUT_SECONDS):
            pass
    except urllib.error.HTTPError:
        # Any HTTP answer means the host is reachable.
        pass
    except Exception as e:
        return False, None, str(getattr(e, "reason", e))
    return True, round((time.perf_counter() - started) * 1000, 0), None


_HEALTH_PREFIXES = (
    ("CUDA", "cuda"),
    ("ROCm", "rocm"),
    ("MPS", "mps"),
    ("Metal", "mlx"),
    ("XPU", "xpu"),
    ("DirectML", "directml"),
)


def _accelerator_from_gpu_type(gpu_type: str | None) -> tuple[str | None, str | None]:
    if not gpu_type:
        return None, None
    for prefix, kind in _HEALTH_PREFIXES:
        if gpu_type.startswith(prefix):
            name = gpu_type[gpu_type.find("(") + 1 : gpu_type.rfind(")")] if "(" in gpu_type else None
            return kind, name
    return None, gpu_type


def _accelerator_from_report(report: Any) -> dict[str, Any] | None:
    """Read the GPU self-test report, if this build has one."""
    if report is None:
        return None
    if hasattr(report, "model_dump"):
        report = report.model_dump()
    if not isinstance(report, dict) or "selected" not in report:
        return None
    selected = report.get("selected") or "cpu"
    kind = None
    if selected != "cpu":
        kind = next(
            (d.get("kind") for d in report.get("available") or [] if d.get("device") == selected),
            selected,
        )
    return {
        "kind": kind,
        "name": report.get("selected_name"),
        "status": report.get("status"),
        "fallback_to_cpu": bool(report.get("fallback_to_cpu")),
        "reason": report.get("reason"),
    }


def _self_test_report(refresh: bool) -> Any:
    try:
        from . import accelerator  # added by the GPU self-test; absent on older builds
    except ImportError:
        return None
    try:
        if refresh and hasattr(accelerator, "run_self_test"):
            accelerator.run_self_test()
        return accelerator.get_report()
    except Exception:
        return None


async def _detect_accelerator(refresh: bool) -> dict[str, Any]:
    import asyncio

    report = await asyncio.to_thread(_self_test_report, refresh)
    from_report = _accelerator_from_report(report)
    if from_report is not None:
        from_report["source"] = "self_test"
        return from_report

    from ..routes.health import health

    try:
        result = await health()
        kind, name = _accelerator_from_gpu_type(result.gpu_type)
    except Exception:
        kind, name = None, None
    return {"kind": kind, "name": name, "status": None, "fallback_to_cpu": False, "reason": None, "source": "health"}


def _tier_payload(tier: StarterTier, free_mb: float | None, online: bool) -> models.SetupTier:
    from ..backends import engine_unavailable_reason, get_model_config, licence_allows_commercial_use
    from ..backends.base import ANY_WEIGHT_EXTENSIONS, is_model_cached

    tier_models: list[models.SetupTierModel] = []
    for name in tier.model_names:
        cfg = get_model_config(name)
        if cfg is None:
            continue
        downloaded = all(
            is_model_cached(repo, weight_extensions=ANY_WEIGHT_EXTENSIONS)
            for repo in (cfg.hf_repo_id, *cfg.aux_hf_repo_ids)
        )
        tier_models.append(
            models.SetupTierModel(
                model_name=cfg.model_name,
                display_name=cfg.display_name,
                size_mb=float(cfg.size_mb or 0),
                licence=cfg.licence or None,
                commercial_use=licence_allows_commercial_use(cfg.licence),
                downloaded=downloaded,
            )
        )

    total_mb = sum(m.size_mb for m in tier_models)
    remaining_mb = sum(m.size_mb for m in tier_models if not m.downloaded)
    unavailable = engine_unavailable_reason(tier.engine)

    disabled_reason = None
    if unavailable or len(tier_models) != len(tier.model_names):
        disabled_reason = "unavailable"
    elif remaining_mb > 0 and free_mb is not None and free_mb < remaining_mb + DISK_HEADROOM_MB:
        disabled_reason = "disk"
    elif remaining_mb > 0 and not online:
        disabled_reason = "offline"

    return models.SetupTier(
        id=tier.id,
        models=tier_models,
        voice=models.SetupTierVoice(
            engine=tier.engine,
            voice_id=tier.voice_id,
            name=tier.voice_name,
            language=tier.language,
            model_size=tier.model_size,
        ),
        total_mb=total_mb,
        remaining_mb=remaining_mb,
        ready=remaining_mb == 0 and bool(tier_models),
        disabled_reason=disabled_reason,
        unavailable_reason=unavailable,
    )


def recommend_tier(tiers: list[models.SetupTier], accelerator: str | None, ram_total_mb: float | None) -> str | None:
    """CPU or under 8 GB RAM → Light; a working GPU → Balanced.

    Falls back to the first tier that can be used when the preferred one is
    disabled (no disk, offline without it cached).
    """
    low_ram = ram_total_mb is not None and ram_total_mb < BALANCED_MIN_RAM_MB
    preferred = "balanced" if accelerator and not low_ram else "light"
    usable = [t for t in tiers if t.disabled_reason is None]
    if any(t.id == preferred for t in usable):
        return preferred
    ready = [t for t in usable if t.ready]
    if ready:
        return ready[0].id
    return usable[0].id if usable else None


async def run_check(refresh: bool = False) -> models.SetupCheckResponse:
    import asyncio

    cache_dir = _cache_dir()
    ram_total_mb = _ram_total_mb()
    free_mb = _disk_free_mb(cache_dir)
    writable, write_error = _cache_writable(cache_dir)
    (online, latency_ms, network_error), accel = await asyncio.gather(
        asyncio.to_thread(_probe_network), _detect_accelerator(refresh)
    )

    tiers = [_tier_payload(t, free_mb, online) for t in STARTER_TIERS]
    light = next(t for t in tiers if t.id == "light")

    probes: list[models.SetupProbe] = [
        models.SetupProbe(
            id="os",
            status="ok",
            value=f"{platform.system()} {platform.release()} · {platform.machine()}",
            detail={"system": platform.system(), "release": platform.release(), "arch": platform.machine()},
        ),
        models.SetupProbe(
            id="ram",
            status="ok" if ram_total_mb is None or ram_total_mb >= BALANCED_MIN_RAM_MB else "warn",
            value=f"{ram_total_mb / 1024:.1f} GB" if ram_total_mb is not None else None,
            detail={"total_mb": ram_total_mb},
        ),
        models.SetupProbe(
            id="disk",
            status=(
                "ok"
                if free_mb is None or free_mb >= light.total_mb + DISK_HEADROOM_MB
                else "error"
                if free_mb < light.remaining_mb + DISK_HEADROOM_MB
                else "warn"
            ),
            value=f"{free_mb / 1024:.1f} GB free" if free_mb is not None else None,
            detail={"free_mb": free_mb, "path": str(cache_dir)},
        ),
        models.SetupProbe(
            id="cache",
            status="ok" if writable else "error",
            value=str(cache_dir),
            detail={"writable": writable, "error": write_error},
        ),
        models.SetupProbe(
            id="accelerator",
            status="ok" if accel["kind"] else "warn",
            value=accel["name"] or accel["kind"],
            detail={
                "kind": accel["kind"],
                "name": accel["name"],
                "source": accel["source"],
                "self_test_status": accel["status"],
                "fallback_to_cpu": accel["fallback_to_cpu"],
                "reason": accel["reason"],
            },
        ),
        models.SetupProbe(
            id="network",
            status="error" if not online else "warn" if (latency_ms or 0) > SLOW_NETWORK_MS else "ok",
            value=_model_host().removeprefix("https://").removeprefix("http://"),
            detail={"reachable": online, "latency_ms": latency_ms, "error": network_error},
        ),
    ]

    return models.SetupCheckResponse(
        probes=probes,
        accelerator=accel["kind"],
        accelerator_name=accel["name"],
        accelerator_source=accel["source"],
        ram_total_mb=ram_total_mb,
        disk_free_mb=free_mb,
        cache_dir=str(cache_dir),
        online=online,
        tiers=tiers,
        recommended_tier=recommend_tier(tiers, accel["kind"], ram_total_mb),
        checked_at=datetime.now(UTC),
    )
