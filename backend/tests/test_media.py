"""Tests for backend.utils.media: probe, extract, mux with a bit-identical video stream."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.utils import ffmpeg as ffmpeg_util, media

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


def _make_video(path: Path, seconds: float = 3.0, audio: bool = True) -> Path:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=160x120:rate=25:duration={seconds}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=44100:duration={seconds}"]
    cmd += ["-c:v", "mpeg4", "-q:v", "5"]
    if audio:
        cmd += ["-c:a", "aac", "-b:a", "96k", "-shortest"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def _tone_wav(path: Path, seconds: float, sr: int = 48000) -> Path:
    import numpy as np

    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, (0.2 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr)
    return path


def _streams(path: Path) -> list[dict]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path)],
        check=True,
        capture_output=True,
    ).stdout
    return json.loads(out)["streams"]


def test_bundled_dir_wins_over_path(tmp_path, monkeypatch):
    fake = tmp_path / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    fake.write_text("")
    monkeypatch.setenv("VOICEBOX_FFMPEG_DIR", str(tmp_path))
    assert ffmpeg_util.find_ffmpeg("ffmpeg") == str(fake)


def test_frozen_build_looks_next_to_the_server(tmp_path, monkeypatch):
    fake = tmp_path / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
    fake.write_text("")
    monkeypatch.delenv("VOICEBOX_FFMPEG_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "voicebox-server"))
    assert ffmpeg_util.find_ffmpeg("ffprobe") == str(fake)


def test_missing_ffmpeg_raises_media_error(monkeypatch):
    monkeypatch.setattr(media, "find_ffmpeg", lambda name="ffmpeg": None)
    with pytest.raises(media.MediaError) as exc:
        media.require()
    assert exc.value.code == "ffmpeg_missing"


def test_language_tags():
    assert media.language_tag("es") == "spa"
    assert media.language_tag("ja") == "jpn"
    assert media.language_tag("pt-BR") == "por"
    assert media.language_tag(None) is None
    assert media.container_for("a.MOV") == ".mov"
    assert media.container_for("a.webm", "vp9") == ".mp4"
    assert media.container_for("a.webm", "vp8") == ".mkv"
    assert media.container_for("a.webm") == ".mp4"


@needs_ffmpeg
def test_probe_video(tmp_path):
    info = media.probe(_make_video(tmp_path / "v.mp4"))
    assert info.has_video
    assert info.video.codec == "mpeg4"
    assert info.video.width == 160
    assert info.video.fps == 25.0
    assert len(info.audio) == 1
    assert info.audio[0].codec == "aac"
    assert 2.9 < info.duration < 3.2
    assert not info.web_playable
    assert info.video.pix_fmt == "yuv420p"
    assert media.MediaInfo.from_dict(info.to_dict()) == info


@needs_ffmpeg
def test_probe_refuses_video_without_audio(tmp_path):
    with pytest.raises(media.MediaError) as exc:
        media.probe(_make_video(tmp_path / "silent.mp4", audio=False))
    assert exc.value.code == "no_audio"


@needs_ffmpeg
def test_probe_missing_file(tmp_path):
    with pytest.raises(media.MediaError) as exc:
        media.probe(tmp_path / "nope.mp4")
    assert exc.value.code == "not_found"


@needs_ffmpeg
def test_extract_audio_mono_16k(tmp_path):
    src = _make_video(tmp_path / "v.mp4")
    out = media.extract_audio(src, tmp_path / "a.wav", sample_rate=16000, channels=1)
    info = sf.info(out)
    assert info.samplerate == 16000
    assert info.channels == 1
    assert 2.9 < info.duration < 3.2
    assert not list(tmp_path.glob(".*partial*"))


@needs_ffmpeg
def test_extract_audio_window(tmp_path):
    src = _make_video(tmp_path / "v.mp4")
    out = media.extract_audio(src, tmp_path / "w.wav", sample_rate=48000, channels=2, start=1.0, duration=1.0)
    info = sf.info(out)
    assert info.channels == 2
    assert abs(info.duration - 1.0) < 0.05


@needs_ffmpeg
def test_mux_copies_video_bit_for_bit_and_tags_audio(tmp_path):
    src = _make_video(tmp_path / "v.mp4")
    dub = _tone_wav(tmp_path / "dub.wav", 3.0)
    info = media.probe(src)
    out = media.mux_dub(
        src,
        [
            media.AudioTrack(language="es", title="Spanish (dub)", path=dub, default=True),
            media.AudioTrack(language="en", title="Original", source_stream=info.audio[0]),
        ],
        tmp_path / "out.mp4",
    )
    assert media.video_stream_hash(out) == media.video_stream_hash(src)
    audio = [s for s in _streams(out) if s["codec_type"] == "audio"]
    assert [a["tags"]["language"] for a in audio] == ["spa", "eng"]
    assert audio[0]["disposition"]["default"] == 1
    assert audio[1]["disposition"]["default"] == 0
    assert audio[0]["codec_name"] == "aac"
    assert [a["tags"]["handler_name"] for a in audio] == ["Spanish (dub)", "Original"]
    assert not list(tmp_path.glob(".*partial*"))


@needs_ffmpeg
def test_cover_art_is_never_taken_for_the_video(tmp_path, monkeypatch):
    plain = _make_video(tmp_path / "plain.mp4")
    cover = tmp_path / "cover.jpg"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=64x64",
            "-frames:v",
            "1",
            str(cover),
        ],
        check=True,
    )
    src = tmp_path / "with-cover.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(cover),
            "-i",
            str(plain),
            "-map",
            "0",
            "-map",
            "1:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-disposition:v:0",
            "attached_pic",
            str(src),
        ],
        check=True,
    )
    assert any(st["disposition"]["attached_pic"] for st in _streams(src))
    assert media.probe(src).video.codec == "mpeg4"
    dub = _tone_wav(tmp_path / "d.wav", 3.0)
    out = media.mux_dub(src, [media.AudioTrack(language="es", title="Dub", path=dub, default=True)], tmp_path / "o.mp4")
    assert media.video_stream_hash(out) == media.video_stream_hash(plain)
    assert [st["codec_name"] for st in _streams(out) if st["codec_type"] == "video"] == ["mpeg4"]

    # FFmpeg's lowercase "v" would also match a cover placed first; every video map uses "V".
    seen = []

    def stop(cmd: list[str], timeout: float, what: str) -> subprocess.CompletedProcess:
        seen.append(cmd)
        raise media.MediaError("stop")

    monkeypatch.setattr(media, "_run", stop)
    with pytest.raises(media.MediaError):
        media.mux_dub(src, [media.AudioTrack(language="es", title="Dub", path=dub)], tmp_path / "x.mp4")
    assert "0:V:0" in seen[0]
    assert "0:v:0" not in seen[0]


def test_failure_messages_hide_credentials(monkeypatch):
    stderr = (
        b"[https @ 0x1] HTTP error 403 Forbidden\n"
        b"https://user:hunter2@cdn.example.com/a.mp4?sig=1: Server returned 403 Forbidden\n"
        b"Authorization: Bearer sk-live-abcdef1234567890abcdef\n"
    )
    monkeypatch.setattr(
        media.subprocess,
        "run",
        lambda *a, **k: media.subprocess.CompletedProcess(a[0], 1, stdout=b"", stderr=stderr),
    )
    with pytest.raises(media.MediaError) as exc:
        media._run(["ffmpeg"], 30, "Reading the file")
    message = str(exc.value)
    assert "Server returned 403 Forbidden" in message
    assert "hunter2" not in message
    assert "sk-live-abcdef1234567890abcdef" not in message


@needs_ffmpeg
def test_mux_failure_leaves_no_partial_file(tmp_path):
    src = _make_video(tmp_path / "v.mp4")
    bogus = tmp_path / "not-audio.wav"
    bogus.write_text("nope")
    with pytest.raises(media.MediaError):
        media.mux_dub(src, [media.AudioTrack(language="es", title="x", path=bogus)], tmp_path / "out.mp4")
    assert not (tmp_path / "out.mp4").exists()
    assert not list(tmp_path.glob(".*partial*"))


@needs_ffmpeg
def test_thumbnail(tmp_path):
    src = _make_video(tmp_path / "v.mp4")
    thumb = media.thumbnail(src, tmp_path / "t.jpg", at=0.5, width=80)
    assert thumb is not None
    assert thumb.stat().st_size > 0
    short = media.thumbnail(_make_video(tmp_path / "short.mp4", seconds=0.4), tmp_path / "s.jpg", at=1.0, width=80)
    assert short is not None
    assert short.stat().st_size > 0


def test_free_space_check(tmp_path):
    media.ensure_free_space(tmp_path, 1)
    with pytest.raises(media.MediaError) as exc:
        media.ensure_free_space(tmp_path / "missing" / "dir", 10**18)
    assert exc.value.code == "disk_full"
