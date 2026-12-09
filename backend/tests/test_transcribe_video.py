"""Video uploads to /transcribe and /captures: the audio track is extracted with ffmpeg.

Whisper is stubbed; the videos are tiny files generated with ffmpeg's lavfi sources.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf
from fastapi import FastAPI
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import backend.backends as backends
import backend.services.transcribe as transcribe_svc
from backend.routes import transcription
from backend.utils import upload
from backend.utils.upload import BodyLimitMiddleware

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")

VIDEO_CODECS = {
    ".mp4": ["-c:v", "mpeg4", "-c:a", "aac"],
    ".mov": ["-c:v", "mpeg4", "-c:a", "aac"],
    ".m4v": ["-c:v", "mpeg4", "-c:a", "aac"],
    ".mkv": ["-c:v", "mpeg4", "-c:a", "libmp3lame"],
    ".webm": ["-c:v", "libvpx", "-c:a", "libvorbis"],
}


def _make_video(path: Path, seconds: float = 1.0, audio: bool = True) -> Path:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=64x64:rate=10:duration={seconds}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=44100:duration={seconds}"]
    codecs = VIDEO_CODECS[path.suffix]
    cmd += codecs if audio else codecs[:2]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


class _FakeWhisper:
    model_size = "turbo"

    def __init__(self):
        self.seen = []

    def is_loaded(self):
        return True

    def _is_model_cached(self, _size):
        return True

    async def transcribe(self, path, language, model_size):
        info = sf.info(path)
        self.seen.append((Path(path).suffix, info.samplerate, info.channels, info.duration))
        return "from the video"


@pytest.fixture
def whisper(monkeypatch):
    fake = _FakeWhisper()

    async def fake_load(_backend, _size):
        return None

    monkeypatch.setattr(transcribe_svc, "get_whisper_model", lambda: fake)
    monkeypatch.setattr(backends, "load_stt_model", fake_load)
    return fake


@pytest.fixture
def client(whisper):
    app = FastAPI()
    app.include_router(transcription.router)
    return TestClient(app)


@needs_ffmpeg
@pytest.mark.parametrize("ext", [".mp4", ".mov", ".mkv", ".webm", ".m4v"])
def test_video_audio_is_extracted_and_transcribed(client, whisper, tmp_path, ext):
    video = _make_video(tmp_path / f"clip{ext}")
    response = client.post("/transcribe", files={"file": (video.name, video.read_bytes())})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "from the video"
    assert body["duration"] == pytest.approx(1.0, abs=0.2)
    suffix, rate, channels, _ = whisper.seen[0]
    assert (suffix, rate, channels) == (".wav", 16000, 1)


@needs_ffmpeg
@pytest.mark.parametrize("ext", [".mp4", ".mkv", ".webm"])
def test_video_without_audio_fails_clearly(client, whisper, tmp_path, ext):
    video = _make_video(tmp_path / f"silent{ext}", audio=False)
    response = client.post("/transcribe", files={"file": (video.name, video.read_bytes())})
    assert response.status_code == 400
    assert response.json()["detail"] == upload.NO_AUDIO_MESSAGE
    assert whisper.seen == []


@needs_ffmpeg
def test_temp_files_are_removed(client, tmp_path, monkeypatch):
    import tempfile

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    video = _make_video(tmp_path / "clip.mp4")
    assert client.post("/transcribe", files={"file": (video.name, video.read_bytes())}).status_code == 200
    assert list(scratch.iterdir()) == []


@needs_ffmpeg
def test_corrupt_video_is_a_client_error(client):
    response = client.post("/transcribe", files={"file": ("broken.mp4", b"not a video at all")})
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_upload_is_streamed_in_chunks(monkeypatch):
    reads = []

    class _Upload:
        def __init__(self):
            self.data = b"x" * (upload.UPLOAD_CHUNK_SIZE * 2 + 5)

        async def read(self, size=-1):
            reads.append(size)
            chunk, self.data = self.data[:size], self.data[size:]
            return chunk

    path = await upload.save_upload(_Upload(), ".mp4")
    try:
        assert Path(path).stat().st_size == upload.UPLOAD_CHUNK_SIZE * 2 + 5
        assert set(reads) == {upload.UPLOAD_CHUNK_SIZE}
    finally:
        Path(path).unlink(missing_ok=True)


@needs_ffmpeg
@pytest.mark.parametrize("audio", [True, False])
def test_captures_upload_accepts_video(monkeypatch, tmp_path, audio):
    from backend.database import get_db
    from backend.routes import captures
    from backend.services import captures as captures_service, settings as settings_service

    seen = {}

    async def fake_create(**kwargs):
        seen.update(kwargs)
        raise ValueError("stop here")

    class _Saved:
        stt_model = "turbo"
        language = "auto"

    monkeypatch.setattr(captures_service, "create_capture", fake_create)
    monkeypatch.setattr(settings_service, "get_capture_settings", lambda _db: _Saved())
    app = FastAPI()
    app.include_router(captures.router)
    app.dependency_overrides[get_db] = lambda: None
    video = _make_video(tmp_path / "clip.mp4", audio=audio)
    response = TestClient(app).post("/captures", files={"file": (video.name, video.read_bytes())})
    assert response.status_code == 400
    if audio:
        assert response.json()["detail"] == "stop here"
        assert seen["filename"] == "clip.wav"
        assert seen["audio_bytes"][:4] == b"RIFF"
    else:
        assert response.json()["detail"] == upload.NO_AUDIO_MESSAGE


@pytest.mark.asyncio
async def test_failed_upload_leaves_no_temp_file(tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    class _Broken:
        async def read(self, size=-1):
            raise OSError("connection dropped")

    with pytest.raises(OSError, match="connection dropped"):
        await upload.save_upload(_Broken(), ".mp4")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_oversized_upload_is_refused_and_removed(tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    class _Big:
        def __init__(self):
            self.left = 3

        async def read(self, size=-1):
            self.left -= 1
            return b"x" * 10 if self.left >= 0 else b""

    with pytest.raises(upload.UploadTooLargeError):
        await upload.save_upload(_Big(), ".mp4", max_bytes=25)
    assert list(tmp_path.iterdir()) == []


@needs_ffmpeg
def test_overlong_audio_is_refused(client, tmp_path, monkeypatch):
    monkeypatch.setattr(upload, "MAX_AUDIO_SECONDS", 1)
    video = _make_video(tmp_path / "long.mp4", seconds=3)
    response = client.post("/transcribe", files={"file": (video.name, video.read_bytes())})
    assert response.status_code == 400
    assert "longer than" in response.json()["detail"]


@needs_ffmpeg
def test_video_without_duration_header_is_accepted(client, whisper, tmp_path):
    full = _make_video(tmp_path / "full.mkv")
    live = tmp_path / "live.mkv"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(full), "-c", "copy", "-live", "1", str(live)],
        check=True,
    )
    response = client.post("/transcribe", files={"file": (live.name, live.read_bytes())})
    assert response.status_code == 200, response.text


def _limited_client(whisper, max_bytes):
    app = FastAPI()
    app.include_router(transcription.router)
    app.add_middleware(BodyLimitMiddleware, paths=frozenset({"/transcribe"}), max_bytes=max_bytes)
    return TestClient(app)


def test_body_limit_refuses_before_parsing(whisper):
    client = _limited_client(whisper, 1000)
    response = client.post("/transcribe", files={"file": ("clip.mp4", b"x" * 5000)})
    assert response.status_code == 413
    assert "upload limit" in response.json()["detail"]
    assert whisper.seen == []


def test_body_limit_counts_chunked_bodies(whisper):
    client = _limited_client(whisper, 1000)

    def body():
        for _ in range(10):
            yield b"x" * 500

    response = client.post("/transcribe", content=body(), headers={"content-type": "multipart/form-data; boundary=b"})
    assert response.status_code == 413


@needs_ffmpeg
def test_body_limit_lets_small_uploads_through(whisper, tmp_path):
    video = _make_video(tmp_path / "clip.mp4")
    client = _limited_client(whisper, 10 * 1024 * 1024)
    assert client.post("/transcribe", files={"file": (video.name, video.read_bytes())}).status_code == 200


@needs_ffmpeg
def test_overlong_webm_is_refused(client, tmp_path, monkeypatch):
    monkeypatch.setattr(upload, "MAX_AUDIO_SECONDS", 1)
    video = _make_video(tmp_path / "long.webm", seconds=3)
    response = client.post("/transcribe", files={"file": (video.name, video.read_bytes())})
    assert response.status_code == 400
    assert "longer than" in response.json()["detail"]


@needs_ffmpeg
def test_audio_exactly_at_the_limit_is_accepted(client, whisper, tmp_path, monkeypatch):
    monkeypatch.setattr(upload, "MAX_AUDIO_SECONDS", 1)
    wav = tmp_path / "edge.mkv"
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
            "sine=frequency=330:sample_rate=16000:duration=1",
            "-c:a",
            "pcm_s16le",
            str(wav),
        ],
        check=True,
    )
    response = client.post("/transcribe", files={"file": (wav.name, wav.read_bytes())})
    assert response.status_code == 200, response.text


@needs_ffmpeg
def test_audio_only_webm_recording_is_transcribed(client, whisper, tmp_path):
    clip = tmp_path / "recording.webm"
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
            "sine=frequency=330:duration=1",
            "-c:a",
            "libopus",
            str(clip),
        ],
        check=True,
    )
    response = client.post("/transcribe", files={"file": (clip.name, clip.read_bytes())})
    assert response.status_code == 200, response.text
