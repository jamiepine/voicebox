"""Split the source into vocals and background with UVR-MDX-NET-Voc_FT (ONNX).

MDX-Net works on a spectrogram: each ~5.9 s chunk of 44.1 kHz stereo is turned
into a 4-channel (left/right x real/imaginary) STFT of 3072 bins x 256 frames,
the network predicts the vocal spectrogram, and an inverse STFT gives the
vocals. Background is the mix minus the vocals, so nothing in the source is
lost between the two stems. Chunks overlap by half an FFT on each side and
only their centres are kept, which hides the chunk seams.

The model is loaded for this stage only and released when it ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from ...utils import media
from . import models as dub_models
from . import projects, store
from .jobs import JobCancelled, JobContext, StageError, stage

logger = logging.getLogger(__name__)

MODEL_RATE = 44100
N_FFT = 7680
HOP = 1024
DIM_F = 3072
DIM_T = 256
# Voc_FT's output runs slightly quiet; UVR scales it by this.
COMPENSATE = 1.021
CHUNK = HOP * (DIM_T - 1)
TRIM = N_FFT // 2
GEN = CHUNK - 2 * TRIM
OUTPUT_RATE = 48000


class MDXSeparator:
    def __init__(self, model_path: Path, threads: int | None = None):
        import onnxruntime as ort
        import torch

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        providers = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), options, providers=[*providers, "CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.window = torch.hann_window(N_FFT, periodic=True)
        self.n_bins = N_FFT // 2 + 1

    def _stft(self, waves: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(waves.reshape(-1, CHUNK))
        spec = torch.stft(x, N_FFT, hop_length=HOP, window=self.window, center=True, return_complex=True)
        spec = torch.view_as_real(spec).permute(0, 3, 1, 2)  # (B*2, 2, F, T)
        spec = spec.reshape(-1, 2, 2, self.n_bins, DIM_T).reshape(-1, 4, self.n_bins, DIM_T)
        return spec[:, :, :DIM_F].contiguous().numpy()

    def _istft(self, spec: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(spec)
        batch = x.shape[0]
        pad = torch.zeros(batch, 4, self.n_bins - DIM_F, DIM_T)
        x = torch.cat([x, pad], dim=2)
        x = x.reshape(-1, 2, 2, self.n_bins, DIM_T).reshape(-1, 2, self.n_bins, DIM_T)
        x = torch.view_as_complex(x.permute(0, 2, 3, 1).contiguous())
        waves = torch.istft(x, N_FFT, hop_length=HOP, window=self.window, center=True, length=CHUNK)
        return waves.reshape(-1, 2, CHUNK).numpy()

    def vocals(self, chunk: np.ndarray) -> np.ndarray:
        """Vocals for one (2, CHUNK) float32 chunk."""
        spec = self._stft(chunk[np.newaxis].astype(np.float32))
        predicted = self.session.run(None, {self.input_name: spec})[0]
        return self._istft(predicted)[0] * COMPENSATE


def separate_file(model_path: Path, mix_path: Path, vocals_path: Path, background_path: Path, on_progress=None,
                  should_stop=None) -> None:
    """Stream ``mix_path`` (44.1 kHz stereo) through the separator into two WAVs at 44.1 kHz."""
    separator = MDXSeparator(model_path)
    info = sf.info(str(mix_path))
    total = info.frames
    vocals_tmp = media.partial_path(vocals_path)
    background_tmp = media.partial_path(background_path)
    try:
        with sf.SoundFile(str(mix_path)) as mix, \
                sf.SoundFile(str(vocals_tmp), "w", MODEL_RATE, 2, "FLOAT", format="WAV") as v_out, \
                sf.SoundFile(str(background_tmp), "w", MODEL_RATE, 2, "FLOAT", format="WAV") as b_out:
            # Lead-in of TRIM zeros so the first kept sample sits at the chunk centre.
            buffer = np.zeros((2, TRIM), dtype=np.float32)
            done = 0
            eof = False
            while done < total:
                if should_stop is not None:
                    should_stop()
                need = CHUNK - buffer.shape[1]
                if need > 0 and not eof:
                    block = mix.read(need, dtype="float32", always_2d=True).T
                    if block.shape[1] < need:
                        eof = True
                    buffer = np.concatenate([buffer, block], axis=1)
                if buffer.shape[1] < CHUNK:
                    buffer = np.pad(buffer, ((0, 0), (0, CHUNK - buffer.shape[1])))
                chunk = buffer[:, :CHUNK]
                voc = separator.vocals(chunk)
                keep = min(GEN, total - done)
                centre_mix = chunk[:, TRIM:TRIM + keep]
                centre_voc = voc[:, TRIM:TRIM + keep]
                v_out.write(centre_voc.T)
                b_out.write((centre_mix - centre_voc).T)
                done += keep
                buffer = buffer[:, GEN:]
                if on_progress is not None:
                    on_progress(done / total)
        vocals_tmp.replace(vocals_path)
        background_tmp.replace(background_path)
    finally:
        vocals_tmp.unlink(missing_ok=True)
        background_tmp.unlink(missing_ok=True)
        del separator
        gc.collect()


@stage("separate", "Separating voice and background")
async def run_separate(ctx: JobContext) -> None:
    project = ctx.project()
    if project.source_kind == "subtitles":
        await ctx.progress(1.0)
        return
    options = projects.options_of(project)
    if options.background != "separate":
        await ctx.progress(1.0)
        return

    model_path = await asyncio.to_thread(dub_models.local_path, dub_models.SEPARATOR_STANDARD)
    if model_path is None:
        # Never download in a job and never dead-end: fall back to voice-over.
        projects.add_warning(
            project,
            "separation_unavailable",
            "Background separation isn't installed, so this dub plays over the original audio "
            "(voice-over). Install it in Dubbing to keep music and ambience under the dub.",
        )
        project.options = {**(project.options or {}), "background": "voice_over"}
        ctx.db.commit()
        await ctx.progress(1.0)
        return

    src = store.source_path(project)
    fp = store.fingerprint(project.source_fingerprint, dub_models.SEPARATOR_STANDARD)
    if store.artifact_valid(project, "vocals", fp) and store.artifact_valid(project, "background", fp):
        await ctx.progress(1.0)
        return
    if src is None:
        raise StageError("The source file is missing. Locate it to continue.", code="source_missing",
                         action={"kind": "locate_source"})

    folder = store.project_dir(project.id)
    duration = float((project.media_info or {}).get("duration") or 0)
    try:
        # 44.1 kHz input + two 44.1 kHz stems + two 48 kHz stems, float32 stereo.
        await asyncio.to_thread(media.ensure_free_space, folder, int(duration * (3 * 44100 + 2 * 48000) * 8 * 1.2))
        mix44 = await asyncio.to_thread(
            media.extract_audio, src, folder / "separate_input.wav", sample_rate=MODEL_RATE, channels=2,
            codec="pcm_f32le",
        )
    except media.MediaError as exc:
        raise StageError(str(exc), code=exc.code) from exc

    loop = asyncio.get_running_loop()
    state = {"fraction": 0.0}
    # The worker thread stops on its own flag: the runner's cancel flag is cleared as soon as
    # the stage raises, and the thread must not keep writing stems after that.
    stop = threading.Event()

    def on_progress(fraction: float) -> None:
        state["fraction"] = fraction

    def should_stop() -> None:
        if stop.is_set():
            raise JobCancelled()

    task = loop.run_in_executor(
        None, separate_file, model_path, mix44, folder / "vocals44.wav", folder / "background44.wav",
        on_progress, should_stop,
    )
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.5)
            ctx.check_cancel()
            await ctx.progress(state["fraction"] * 0.9, "Separating voice and background")
        await task
    except BaseException:
        stop.set()
        with contextlib.suppress(BaseException):
            await asyncio.shield(task)
        for name in ("vocals44.wav", "background44.wav"):
            (folder / name).unlink(missing_ok=True)
        mix44.unlink(missing_ok=True)
        raise

    try:
        for name in ("vocals", "background"):
            out = await asyncio.to_thread(
                media.extract_audio, folder / f"{name}44.wav", folder / f"{name}.wav",
                sample_rate=OUTPUT_RATE, channels=2, codec="pcm_f32le",
            )
            store.record_artifact(project, name, out, fp)
            (folder / f"{name}44.wav").unlink(missing_ok=True)
    except media.MediaError as exc:
        raise StageError(str(exc), code=exc.code) from exc
    finally:
        mix44.unlink(missing_ok=True)
    projects.clear_warning(project, "separation_unavailable")
    ctx.db.commit()
    await ctx.progress(1.0)
