"""Probe, extract and mux media with ffmpeg for dubbing.

Every helper shells out to the ffmpeg/ffprobe that :mod:`backend.utils.ffmpeg`
finds (the bundled LGPL build on desktop). Video is never re-encoded on the
way out: :func:`mux_dub` stream-copies the picture and encodes only audio, so
an LGPL build with no GPL encoders is enough. :func:`make_proxy` is the one
exception, and it only uses encoders an LGPL build can carry (the OS H.264
encoders, OpenH264 or libvpx).
"""

import contextlib
import functools
import json
import logging
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .ffmpeg import find_ffmpeg, tool_env
from .redact import redact_secrets

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
SUBTITLE_EXTS = {".srt", ".vtt"}

# Codecs every webview Voicebox runs in can decode without a proxy.
WEB_VIDEO_CODECS = {"h264", "vp8", "vp9", "av1"}
# Webviews decode 8-bit 4:2:0 reliably; 10-bit and 4:2:2/4:4:4 variants of the same codecs often fail.
WEB_PIXEL_FORMATS = {"yuv420p", "yuvj420p"}
# Video codecs the MP4 muxer can stream-copy; anything else goes to Matroska.
MP4_VIDEO_COPY_CODECS = {"h264", "hevc", "av1", "vp9", "mpeg4"}
# "V" (capital) skips attached pictures such as cover art, matching what probe() reports.
VIDEO_MAP = "0:V:0"

# Audio codecs MP4/MOV can carry as-is, so an original track is copied, not re-encoded.
MP4_AUDIO_COPY_CODECS = {"aac", "mp3", "alac", "ac3", "eac3", "opus"}
MKV_AUDIO_COPY_CODECS = MP4_AUDIO_COPY_CODECS | {"vorbis", "flac", "pcm_s16le", "pcm_s24le", "dts"}

# ISO 639-1 -> ISO 639-2/B, the form MP4 and Matroska language tags use.
ISO639_2 = {
    "ar": "ara",
    "cs": "cze",
    "da": "dan",
    "de": "ger",
    "el": "gre",
    "en": "eng",
    "es": "spa",
    "fi": "fin",
    "fr": "fre",
    "he": "heb",
    "hi": "hin",
    "hu": "hun",
    "id": "ind",
    "it": "ita",
    "ja": "jpn",
    "ko": "kor",
    "mr": "mar",
    "ms": "may",
    "nl": "dut",
    "no": "nor",
    "pl": "pol",
    "pt": "por",
    "ro": "rum",
    "ru": "rus",
    "sv": "swe",
    "sw": "swa",
    "th": "tha",
    "tr": "tur",
    "uk": "ukr",
    "vi": "vie",
    "zh": "chi",
}


class MediaError(RuntimeError):
    """A media operation failed. ``code`` is stable for the API and UI."""

    def __init__(self, message: str, code: str = "media_error"):
        super().__init__(message)
        self.code = code


FFMPEG_MISSING = (
    "Dubbing needs ffmpeg, which wasn't found. The desktop app ships it; when running "
    "from source install it (macOS: brew install ffmpeg; Windows: winget install "
    "Gyan.FFmpeg; Linux: apt install ffmpeg)."
)


def require(name: str = "ffmpeg") -> str:
    path = find_ffmpeg(name)
    if path is None:
        raise MediaError(FFMPEG_MISSING, code="ffmpeg_missing")
    return path


def available() -> bool:
    return find_ffmpeg("ffmpeg") is not None and find_ffmpeg("ffprobe") is not None


def _run(cmd: list[str], timeout: float, what: str) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(cmd, capture_output=True, check=False, timeout=timeout, env=tool_env())
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"{what} timed out after {int(timeout)} s", code="timeout") from exc
    except OSError as exc:
        raise MediaError(f"{what} could not start: {exc}", code="ffmpeg_missing") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        tail = redact_secrets("\n".join(stderr.splitlines()[-6:]))
        raise MediaError(f"{what} failed: {tail or f'exit {result.returncode}'}")
    return result


@dataclass
class VideoStream:
    index: int
    codec: str
    width: int
    height: int
    fps: float | None = None
    pix_fmt: str | None = None


@dataclass
class AudioStream:
    index: int
    codec: str
    channels: int
    sample_rate: int
    language: str | None = None


@dataclass
class MediaInfo:
    path: str
    format_name: str
    duration: float
    size: int
    video: VideoStream | None = None
    audio: list[AudioStream] = field(default_factory=list)

    @property
    def has_video(self) -> bool:
        return self.video is not None

    @property
    def web_playable(self) -> bool:
        if self.video is None:
            return True
        return self.video.codec in WEB_VIDEO_CODECS and (self.video.pix_fmt or "yuv420p") in WEB_PIXEL_FORMATS

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "format_name": self.format_name,
            "duration": self.duration,
            "size": self.size,
            "video": None if self.video is None else self.video.__dict__.copy(),
            "audio": [a.__dict__.copy() for a in self.audio],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MediaInfo":
        video = data.get("video")
        return cls(
            path=data["path"],
            format_name=data.get("format_name", ""),
            duration=float(data.get("duration") or 0.0),
            size=int(data.get("size") or 0),
            video=VideoStream(**video) if video else None,
            audio=[AudioStream(**a) for a in data.get("audio") or []],
        )


def _fps(rate: str | None) -> float | None:
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        num, _, den = rate.partition("/")
        value = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return round(value, 3) if value > 0 else None


def probe(path: str | Path, timeout: float = 60) -> MediaInfo:
    """Read container and stream facts. Refuses files with no audio stream."""
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"File not found: {path}", code="not_found")
    ffprobe = require("ffprobe")
    result = _run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        timeout,
        "Reading the file",
    )
    try:
        data = json.loads(result.stdout.decode("utf-8", errors="replace") or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError("Couldn't read this file's streams.", code="unsupported") from exc

    fmt = data.get("format") or {}
    video: VideoStream | None = None
    audio: list[AudioStream] = []
    for stream in data.get("streams") or []:
        kind = stream.get("codec_type")
        disposition = stream.get("disposition") or {}
        if kind == "video" and video is None and not disposition.get("attached_pic"):
            video = VideoStream(
                index=int(stream.get("index", 0)),
                codec=str(stream.get("codec_name") or "unknown"),
                width=int(stream.get("width") or 0),
                height=int(stream.get("height") or 0),
                fps=_fps(stream.get("avg_frame_rate")) or _fps(stream.get("r_frame_rate")),
                pix_fmt=stream.get("pix_fmt"),
            )
        elif kind == "audio":
            audio.append(
                AudioStream(
                    index=int(stream.get("index", 0)),
                    codec=str(stream.get("codec_name") or "unknown"),
                    channels=int(stream.get("channels") or 0),
                    sample_rate=int(stream.get("sample_rate") or 0),
                    language=(stream.get("tags") or {}).get("language"),
                )
            )

    if not audio:
        raise MediaError("This file has no audio track, so there's nothing to dub.", code="no_audio")

    duration = 0.0
    with contextlib.suppress(TypeError, ValueError):
        duration = float(fmt.get("duration") or 0.0)
    if duration <= 0:
        raise MediaError("Couldn't tell how long this file is; it may be damaged.", code="unsupported")

    return MediaInfo(
        path=str(path),
        format_name=str(fmt.get("format_name") or ""),
        duration=round(duration, 3),
        size=int(fmt.get("size") or path.stat().st_size),
        video=video,
        audio=audio,
    )


def partial_path(dst: Path) -> Path:
    """A hidden temporary name beside ``dst``, so the final rename never crosses filesystems."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    return dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:8]}.partial{dst.suffix}")


def extract_audio(
    src: str | Path,
    dst: str | Path,
    *,
    sample_rate: int,
    channels: int,
    stream_index: int | None = None,
    start: float | None = None,
    duration: float | None = None,
    codec: str = "pcm_s16le",
    timeout: float = 3600,
) -> Path:
    """Decode one audio stream to WAV at ``sample_rate``/``channels``. Atomic."""
    ffmpeg = require()
    dst = Path(dst)
    tmp = partial_path(dst)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if start is not None:
        cmd += ["-ss", f"{max(start, 0.0):.3f}"]
    cmd += ["-i", str(src)]
    if duration is not None:
        cmd += ["-t", f"{max(duration, 0.0):.3f}"]
    cmd += ["-map", f"0:{stream_index}" if stream_index is not None else "0:a:0", "-vn", "-sn", "-dn"]
    cmd += ["-ac", str(channels), "-ar", str(sample_rate), "-c:a", codec, "-f", "wav", str(tmp)]
    try:
        _run(cmd, timeout, "Extracting audio")
        os.replace(tmp, dst)
        return dst
    finally:
        tmp.unlink(missing_ok=True)


@functools.lru_cache(maxsize=4)
def _encoders(ffmpeg: str) -> frozenset[str]:
    try:
        result = _run([ffmpeg, "-hide_banner", "-encoders"], 30, "Listing encoders")
    except MediaError:
        return frozenset()
    names = set()
    for line in result.stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            names.add(parts[1])
    return frozenset(names)


def encoders() -> frozenset[str]:
    return _encoders(require())


# Encoders an LGPL ffmpeg can carry, in preference order, with the container
# each one writes. libx264 is deliberately absent: it is GPL.
PROXY_ENCODERS = (
    ("h264_videotoolbox", ".mp4", ["-b:v", "1200k"]),
    ("h264_mf", ".mp4", ["-b:v", "1200k"]),
    ("libopenh264", ".mp4", ["-b:v", "1200k"]),
    ("libvpx-vp9", ".webm", ["-b:v", "900k", "-deadline", "realtime", "-cpu-used", "8"]),
    ("libvpx", ".webm", ["-b:v", "1000k", "-deadline", "realtime", "-cpu-used", "8"]),
)


def make_proxy(src: str | Path, dst_stem: str | Path, max_height: int = 480, timeout: float = 3600) -> Path | None:
    """A small web-playable copy for the editor's player, or None when no LGPL-safe
    video encoder is available. Export always uses the original stream."""
    ffmpeg = require()
    available_encoders = encoders()
    for name, ext, extra in PROXY_ENCODERS:
        if name not in available_encoders:
            continue
        dst = Path(dst_stem).with_suffix(ext)
        tmp = partial_path(dst)
        if ext == ".mp4":
            audio = ["-c:a", "aac", "-b:a", "128k"]
        elif "libopus" in available_encoders:
            audio = ["-c:a", "libopus", "-b:a", "96k"]
        else:
            audio = ["-an"]
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(src),
            "-map",
            VIDEO_MAP,
            "-map",
            "0:a:0?",
            "-vf",
            f"scale=-2:'min({max_height},ih)'",
            "-c:v",
            name,
            *extra,
            "-pix_fmt",
            "yuv420p",
            *audio,
            str(tmp),
        ]
        try:
            _run(cmd, timeout, "Making a preview copy")
            os.replace(tmp, dst)
            return dst
        except MediaError as exc:
            logger.warning("Proxy encoder %s failed: %s", name, exc)
        finally:
            tmp.unlink(missing_ok=True)
    return None


def thumbnail(src: str | Path, dst: str | Path, at: float = 1.0, width: int = 320, timeout: float = 60) -> Path | None:
    """A JPEG frame for project lists; None when the file has no picture or no MJPEG encoder."""
    ffmpeg = require()
    if "mjpeg" not in encoders():
        return None
    dst = Path(dst)
    tmp = partial_path(dst)
    try:
        # A seek past the end of a short clip yields no frame, so fall back to the first one.
        for seek in dict.fromkeys((max(at, 0.0), 0.0)):
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-ss",
                f"{seek:.3f}",
                "-i",
                str(src),
                "-map",
                VIDEO_MAP,
                "-frames:v",
                "1",
                "-vf",
                f"scale={width}:-2",
                "-c:v",
                "mjpeg",
                "-q:v",
                "4",
                "-f",
                "image2",
                str(tmp),
            ]
            _run(cmd, timeout, "Making a thumbnail")
            if tmp.is_file() and tmp.stat().st_size > 0:
                os.replace(tmp, dst)
                return dst
        logger.info("No thumbnail for %s: no frame found", src)
        return None
    except MediaError as exc:
        logger.info("No thumbnail for %s: %s", src, exc)
        return None
    finally:
        tmp.unlink(missing_ok=True)


@dataclass
class AudioTrack:
    """One audio track for :func:`mux_dub`.

    ``path`` is a WAV to encode as AAC. ``source_stream`` instead takes that
    stream from the video source (the original track), copied when the output
    container can hold its codec.
    """

    language: str | None
    title: str
    path: Path | None = None
    source_stream: AudioStream | None = None
    default: bool = False


def container_for(src: str | Path, video_codec: str | None = None) -> str:
    """Output extension for a dubbed video, so the video stream can always be copied.

    MOV and MKV keep their container. Others become MP4 when MP4 can carry the
    video codec, and Matroska otherwise (VP8 WebM, for example).
    """
    ext = Path(src).suffix.lower()
    if ext in (".mov", ".mkv"):
        return ext
    if video_codec is not None and video_codec not in MP4_VIDEO_COPY_CODECS:
        return ".mkv"
    return ".mp4"


def language_tag(code: str | None) -> str | None:
    if not code:
        return None
    code = code.lower().split("-")[0]
    return ISO639_2.get(code, code if len(code) == 3 else None)


def mux_dub(
    video_src: str | Path,
    tracks: list[AudioTrack],
    dst: str | Path,
    *,
    bitrate: str = "192k",
    timeout: float = 3600,
) -> Path:
    """Write ``dst`` with the source's video stream copied bit-for-bit and ``tracks``
    as its audio. Written to a temporary file in the destination folder, then renamed."""
    if not tracks:
        raise ValueError("mux_dub needs at least one audio track")
    ffmpeg = require()
    dst = Path(dst)
    ext = dst.suffix.lower()
    copyable = MKV_AUDIO_COPY_CODECS if ext == ".mkv" else MP4_AUDIO_COPY_CODECS

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(video_src)]
    input_of: list[int | None] = []
    next_input = 1
    for track in tracks:
        if track.path is not None:
            cmd += ["-i", str(track.path)]
            input_of.append(next_input)
            next_input += 1
        elif track.source_stream is not None:
            input_of.append(None)
        else:
            raise ValueError("AudioTrack needs a path or a source_stream")

    cmd += ["-map", VIDEO_MAP, "-c:v", "copy"]
    for out_index, (track, input_index) in enumerate(zip(tracks, input_of, strict=True)):
        if input_index is not None:
            cmd += ["-map", f"{input_index}:a:0", f"-c:a:{out_index}", "aac", f"-b:a:{out_index}", bitrate]
        else:
            stream = track.source_stream
            cmd += ["-map", f"0:{stream.index}"]
            if stream.codec in copyable:
                cmd += [f"-c:a:{out_index}", "copy"]
            else:
                cmd += [f"-c:a:{out_index}", "aac", f"-b:a:{out_index}", bitrate]
        tag = language_tag(track.language)
        if tag:
            cmd += [f"-metadata:s:a:{out_index}", f"language={tag}"]
        cmd += [f"-metadata:s:a:{out_index}", f"title={track.title}"]
        if ext in (".mp4", ".mov", ".m4v"):
            # MP4-family players label tracks from the handler name, not the title tag.
            cmd += [f"-metadata:s:a:{out_index}", f"handler_name={track.title}"]
        cmd += [f"-disposition:a:{out_index}", "default" if track.default else "0"]
    if ext in (".mp4", ".mov", ".m4v"):
        cmd += ["-movflags", "+faststart"]
    # Subtitles and chapters stay out; the dub's own SRT/VTT export covers text.
    cmd += ["-map_chapters", "-1", "-sn", "-dn"]

    tmp = partial_path(dst)
    cmd.append(str(tmp))
    try:
        _run(cmd, timeout, "Writing the video")
        os.replace(tmp, dst)
        return dst
    finally:
        tmp.unlink(missing_ok=True)


def video_stream_hash(path: str | Path, timeout: float = 600) -> str:
    """SHA-256 over the first video stream's packets, for proving a stream copy."""
    ffmpeg = require()
    result = _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            VIDEO_MAP,
            "-c",
            "copy",
            "-f",
            "streamhash",
            "-hash",
            "sha256",
            "-",
        ],
        timeout,
        "Hashing the video stream",
    )
    line = result.stdout.decode("utf-8", errors="replace").strip().splitlines()[0]
    return line.split("=", 1)[-1]


def ensure_free_space(directory: str | Path, needed_bytes: int) -> None:
    """Raise ``MediaError(code="disk_full")`` when ``directory`` has less than ``needed_bytes`` free."""
    directory = Path(directory)
    existing = directory
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    if free < needed_bytes:
        raise MediaError(
            f"Not enough disk space in {directory}: about {needed_bytes / 1e6:,.0f} MB needed, "
            f"{free / 1e6:,.0f} MB free.",
            code="disk_full",
        )
