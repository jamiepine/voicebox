"""Pick the dub voice: clone the main speaker from the source, or use a library voice.

D1 has one voice per project. "Main speaker" is the largest cluster of lines
by speaking time, clustered on simple spectral features (MFCC mean and
spread), so a guest's lines don't leak into the host's reference even before
speaker detection exists. From that cluster the cleanest 6-20 s of speech
(highest speech-to-background ratio, lines of at least 1.2 s, no
low-confidence lines) is joined with short gaps; the lines' text becomes the
reference text. Under 3 s of clean speech falls back to the project's library
voice, never to anything else.

The clone is an ordinary cloned VoiceProfile, tagged with the project id so
the Voices list hides it.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from sqlalchemy.orm import Session

from ...database import DubLine, DubProject, DubSpeaker
from ...database import VoiceProfile as DBVoiceProfile
from . import projects, store
from .jobs import JobContext, StageError, stage

logger = logging.getLogger(__name__)

REFERENCE_MIN_SECONDS = 3.0
REFERENCE_TARGET_SECONDS = 12.0
REFERENCE_MAX_SECONDS = 20.0
REFERENCE_LINE_MIN_SECONDS = 1.2
REFERENCE_CLIP_MAX_SECONDS = 10.0
REFERENCE_GAP_SECONDS = 0.15
REFERENCE_RATE = 24000
MAX_CLUSTERS = 4

# Commercially clean engines that clone across languages, best first.
CLONE_ENGINES = (("chatterbox", None), ("qwen", "1.7B"), ("qwen", "0.6B"))


def _features(audio: np.ndarray, sr: int, line: DubLine) -> np.ndarray | None:
    import librosa

    clip = audio[int(line.start * sr):int(line.end * sr)]
    if len(clip) < int(0.5 * sr):
        return None
    mfcc = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=20)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def main_speaker_lines(lines: list[DubLine], audio: np.ndarray, sr: int) -> list[DubLine]:
    """The lines of the cluster with the most speaking time."""
    feats, kept = [], []
    for line in lines:
        f = _features(audio, sr, line)
        if f is not None:
            feats.append(f)
            kept.append(line)
    if len(kept) < 4:
        return kept
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import silhouette_score

    x = np.array(feats)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)
    tree = linkage(x, method="ward")
    best_labels = np.ones(len(kept), dtype=int)
    best_score = 0.15  # below this, one cluster is the better explanation
    for k in range(2, min(MAX_CLUSTERS, len(kept) - 1) + 1):
        labels = fcluster(tree, k, criterion="maxclust")
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(x, labels)
        if score > best_score:
            best_labels, best_score = labels, score
    talk = {}
    for line, label in zip(kept, best_labels):
        talk[label] = talk.get(label, 0.0) + (line.end - line.start)
    main = max(talk, key=talk.get)
    return [line for line, label in zip(kept, best_labels) if label == main]


def _rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9))


def pick_reference(
    lines: list[DubLine], vocals: np.ndarray, sr: int, background: np.ndarray | None = None
) -> tuple[list[DubLine], dict]:
    """Choose reference lines; returns them (in time order) and a summary for the Cast card."""
    candidates = [
        line for line in lines
        if line.end - line.start >= REFERENCE_LINE_MIN_SECONDS
        and "low_confidence" not in (line.flags or [])
    ]
    main = main_speaker_lines(candidates, vocals, sr) if candidates else []
    scored = []
    for line in main:
        a, b = int(line.start * sr), int(line.end * sr)
        speech = _rms_db(vocals[a:b])
        noise = _rms_db(background[a:b]) if background is not None else speech - 20.0
        scored.append((speech - noise, line))
    scored.sort(key=lambda item: item[0], reverse=True)
    chosen, total = [], 0.0
    for snr, line in scored:
        length = min(line.end - line.start, REFERENCE_CLIP_MAX_SECONDS)
        if total + length > REFERENCE_MAX_SECONDS:
            continue
        chosen.append((snr, line))
        total += length
        if total >= REFERENCE_TARGET_SECONDS:
            break
    chosen_lines = sorted((line for _, line in chosen), key=lambda line: line.start)
    quality = float(np.mean([snr for snr, _ in chosen])) if chosen else 0.0
    return chosen_lines, {
        "line_ids": [line.id for line in chosen_lines],
        "seconds": round(total, 2),
        "snr_db": round(quality, 1),
        "main_speaker_lines": len(main),
    }


def build_reference_audio(chosen: list[DubLine], vocals: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    import librosa

    gap = np.zeros(int(REFERENCE_GAP_SECONDS * sr), dtype=np.float32)
    parts, texts = [], []
    for line in chosen:
        a = int(line.start * sr)
        b = int(min(line.end, line.start + REFERENCE_CLIP_MAX_SECONDS) * sr)
        parts.extend([vocals[a:b], gap])
        if line.source_text.strip():
            texts.append(line.source_text.strip())
    audio = np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)
    if sr != REFERENCE_RATE and len(audio):
        audio = librosa.resample(audio, orig_sr=sr, target_sr=REFERENCE_RATE)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio * min(0.9 / peak, 4.0)
    return audio.astype(np.float32), " ".join(texts)


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


def engine_ready(engine: str, model_size: str | None) -> bool:
    from ...backends import get_tts_backend_for_engine

    try:
        backend = get_tts_backend_for_engine(engine)
        return bool(backend._is_model_cached(model_size or "default"))
    except Exception:  # noqa: BLE001 - an engine that can't even construct isn't ready
        return False


def engine_languages(engine: str) -> set[str]:
    from ...backends import get_tts_model_configs

    langs: set[str] = set()
    for cfg in get_tts_model_configs():
        if cfg.engine == engine:
            langs.update(cfg.languages)
    return langs


def model_name_for(engine: str, model_size: str | None) -> str:
    from ...backends import get_tts_model_configs

    configs = [cfg for cfg in get_tts_model_configs() if cfg.engine == engine]
    for cfg in configs:
        if cfg.model_size == (model_size or "default"):
            return cfg.model_name
    return configs[0].model_name if configs else engine


def require_installed(engine: str, model_size: str | None) -> None:
    """Generation never downloads weights: the model must be installed from Models first."""
    if engine_ready(engine, model_size):
        return
    model = model_name_for(engine, model_size)
    raise StageError(
        f"The {model} voice model isn't downloaded. Download it in Models, then resume.",
        code="model_missing",
        action={"kind": "install_model", "model": model},
    )


def choose_engine(language: str, options) -> tuple[str, str | None]:
    """The engine for clone voices: the project's pick, else the best installed clean engine."""
    from ...backends import engine_has_model_sizes

    code = language.split("-")[0]
    if options.engine:
        size = options.model_size or ("1.7B" if engine_has_model_sizes(options.engine) else None)
        if code not in engine_languages(options.engine):
            raise StageError(f"The {options.engine} engine can't speak {language}.", code="engine_language")
        return options.engine, size
    for engine, size in CLONE_ENGINES:
        if code in engine_languages(engine) and engine_ready(engine, size):
            return engine, size
    for engine, size in CLONE_ENGINES:
        if code in engine_languages(engine):
            model = "chatterbox-tts" if engine == "chatterbox" else f"qwen-tts-{size}"
            raise StageError(
                f"No voice engine for {language} is downloaded. Download {model} in Models, then resume.",
                code="model_missing",
                action={"kind": "install_model", "model": model},
            )
    raise StageError(f"No commercially clean engine can speak {language} yet.", code="engine_language")


def clone_name(project: DubProject, speaker: DubSpeaker) -> str:
    return f"Dub · {project.name[:40]} · {speaker.name} · {uuid.uuid4().hex[:6]}"


async def build_clone(db: Session, project: DubProject, speaker: DubSpeaker) -> DBVoiceProfile | None:
    """Create (or reuse) the clone profile for ``speaker``. None when there's too little clean speech."""
    from .. import profiles as profiles_service

    lines = [line for line in projects.lines_of(db, project.id) if line.speaker_id in (speaker.id, None)]
    vocals_path = store.artifact_path(project, "vocals") or store.artifact_path(project, "hq")
    if vocals_path is None:
        raise StageError("The extracted audio is missing; run Prepare again.", code="artifact_missing")
    fp = store.fingerprint("clone", store.artifact_fingerprint(project, "vocals") or store.artifact_fingerprint(project, "hq"),
                           [(line.id, line.start, line.end, line.source_text) for line in lines])
    if speaker.clone_profile_id and (speaker.reference or {}).get("fingerprint") == fp:
        existing = db.get(DBVoiceProfile, speaker.clone_profile_id)
        if existing is not None:
            return existing

    vocals, sr = await asyncio.to_thread(_read_mono, vocals_path)
    background = None
    bg_path = store.artifact_path(project, "background")
    if bg_path is not None:
        background, _ = await asyncio.to_thread(_read_mono, bg_path)
    chosen, summary = await asyncio.to_thread(pick_reference, lines, vocals, sr, background)
    summary["fingerprint"] = fp
    if summary["seconds"] < REFERENCE_MIN_SECONDS:
        summary["fallback"] = "too_little_speech"
        speaker.reference = summary
        db.commit()
        return None

    audio, text = await asyncio.to_thread(build_reference_audio, chosen, vocals, sr)
    folder = store.project_dir(project.id)
    ref_path = folder / f"reference_{speaker.label}.wav"
    await asyncio.to_thread(sf.write, str(ref_path), audio, REFERENCE_RATE)
    if any(not line.source_text.strip() for line in chosen):
        # Lines from target-language subtitles carry no source text; hear it from the clip instead.
        text = await transcribe_reference(ref_path, project)
        summary["text_from"] = "speech_recognition" if text else "none"

    if speaker.clone_profile_id:
        await delete_clone(db, speaker.clone_profile_id)
    profile = DBVoiceProfile(
        name=clone_name(project, speaker),
        description=f"Cloned from {project.name} for dubbing",
        language=project.source_language or project.detected_language or "en",
        voice_type="cloned",
        dub_project_id=project.id,
    )
    db.add(profile)
    db.commit()
    db.refresh(profile)
    try:
        await profiles_service.add_profile_sample(profile.id, str(ref_path), text, db)
    except ValueError as exc:
        db.delete(profile)
        db.commit()
        raise StageError(f"The reference clip couldn't be used: {exc}", code="reference_invalid") from exc
    speaker.clone_profile_id = profile.id
    speaker.reference = summary
    db.commit()
    return profile


async def transcribe_reference(path: Path, project: DubProject) -> str:
    """What the reference clip says, from Whisper when it's installed; empty otherwise."""
    from ...backends import get_stt_backend, load_stt_model, unload_all_loaded_models
    from .transcribe import pick_whisper_size

    stt = await asyncio.to_thread(get_stt_backend)
    size = await asyncio.to_thread(pick_whisper_size, stt, projects.options_of(project).whisper_model)
    if size is None:
        return ""
    await asyncio.to_thread(unload_all_loaded_models)
    try:
        await load_stt_model(stt, size)
        result = await stt.transcribe_timed(str(path), project.source_language or project.detected_language, size,
                                            word_timestamps=False)
        return " ".join(seg.text.strip() for seg in result.segments).strip()
    finally:
        await asyncio.to_thread(unload_all_loaded_models)


async def delete_clone(db: Session, profile_id: str) -> None:
    from .. import profiles as profiles_service

    profile = db.get(DBVoiceProfile, profile_id)
    if profile is None or not profile.dub_project_id:
        return
    try:
        await profiles_service.delete_profile(profile_id, db)
    except Exception as exc:  # noqa: BLE001 - a leftover clone is harmless
        logger.warning("Couldn't delete dub clone %s: %s", profile_id, exc)


def voice_for(db: Session, project: DubProject, speaker: DubSpeaker | None) -> str | None:
    """The profile id a speaker's lines are spoken with right now."""
    options = projects.options_of(project)
    if speaker is not None and speaker.voice_mode == "library" and speaker.profile_id:
        return speaker.profile_id
    if options.voice == "library":
        return options.voice_profile_id
    if speaker is not None and speaker.clone_profile_id:
        return speaker.clone_profile_id
    # Too little clean speech to clone: the project's library voice, if one was picked.
    return options.voice_profile_id


@stage("clone", "Cloning the voice")
async def run_clone(ctx: JobContext) -> None:
    project = ctx.project()
    options = projects.options_of(project)
    for speaker in projects.speakers_of(ctx.db, project.id):
        if options.voice == "library" or speaker.voice_mode == "library":
            continue
        await ctx.progress(0.1, f"Picking the clearest speech for {speaker.name}")
        profile = await build_clone(ctx.db, project, speaker)
        if profile is None:
            if options.voice_profile_id:
                projects.add_warning(project, "clone_fallback",
                                     f"{speaker.name} has under {REFERENCE_MIN_SECONDS:g} s of clean speech, so the "
                                     "project's library voice is used instead.")
            else:
                raise StageError(
                    f"{speaker.name} has under {REFERENCE_MIN_SECONDS:g} s of clean speech to clone. "
                    "Pick a voice from your library for this dub.",
                    code="voice_missing",
                    action={"kind": "pick_voice"},
                )
        else:
            projects.clear_warning(project, "clone_fallback")
        ctx.db.commit()
    await ctx.progress(1.0)


async def save_as_voice(db: Session, project: DubProject, speaker: DubSpeaker, name: str) -> DBVoiceProfile:
    """Promote a speaker's clone to a normal library profile."""
    if not speaker.clone_profile_id:
        raise projects.ProjectError("This speaker has no cloned voice yet.", code="no_clone")
    profile = db.get(DBVoiceProfile, speaker.clone_profile_id)
    if profile is None:
        raise projects.ProjectError("The cloned voice is gone; generate again to rebuild it.", code="no_clone")
    if db.query(DBVoiceProfile).filter(DBVoiceProfile.name == name, DBVoiceProfile.id != profile.id).first():
        raise projects.ProjectError(f"A voice named '{name}' already exists.", status=409, code="name_taken")
    profile.name = name
    profile.dub_project_id = None
    consent = f" Consent recorded {project.consent_at:%Y-%m-%d}." if project.consent_at else ""
    profile.description = f"Cloned from {project.name}.{consent}"
    speaker.voice_mode = "library"
    speaker.profile_id = profile.id
    speaker.clone_profile_id = None
    db.commit()
    return profile
