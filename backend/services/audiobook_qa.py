"""Audiobook take verification: Whisper word timestamps, stutter pause points.

A small Whisper (``openai/whisper-base`` by default, override with ``VOICEBOX_AUDIOBOOK_WHISPER``)
transcribes each generated chunk with word-level timestamps. The transcript is used twice: the
word error rate against the script guards against wrong words, and the corrected word of every
deliberate stutter ("ev... evaluate") gets a short real pause inserted before it at stitch time.

The model is a lazy, thread-safe singleton. torch and transformers are imported only when the
first transcription runs, so importing this module stays cheap. A model that fails to load is
logged once and reported with :class:`WhisperUnavailableError`; callers skip verification.
"""

import difflib
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "openai/whisper-base"
MODEL_ENV = "VOICEBOX_AUDIOBOOK_WHISPER"
WHISPER_SAMPLE_RATE = 16000
CHUNK_LENGTH_S = 30

# stutter_cut_points: a transcript token is the corrected word when it equals it or is this similar.
MATCH_SIMILARITY = 0.8
# How many transcript tokens after the expected position are searched for the corrected word.
MATCH_WINDOW = 6
# The pause goes in this long before Whisper's word start (its timestamps run slightly late).
CUT_LEAD_SECONDS = 0.02
# refine_cut: the cut moves to the quietest 5 ms frame within this window around it.
REFINE_BEFORE_SECONDS = 0.08
REFINE_AFTER_SECONDS = 0.03
REFINE_FRAME_SECONDS = 0.005

# Acoustic stutter cut (stutter_cut_points with a ``transcribe`` callback). Whisper's word times
# are only good to ~0.1-0.2 s, and it often drops the fragment altogether ("needs to reassess"
# for "needs to rea... reassess"), so the pause goes into a real quiet break found in the waveform
# near Whisper's estimate, and each candidate break is checked by transcribing either side of it.
ENVELOPE_FRAME_SECONDS = 0.010
ENVELOPE_HOP_SECONDS = 0.005
# A break is at least this much quieter than the loudest speech within VALLEY_REACH_SECONDS on
# both sides of it...
VALLEY_MIN_DEPTH_DB = 6.0
VALLEY_REACH_SECONDS = 0.15
# ...and this far below the take's loud speech (its SPEECH_PERCENTILE frame level): a soft
# syllable is not a break.
QUIET_BELOW_SPEECH_DB = 28.0
SPEECH_PERCENTILE = 95
# Search region. With the fragment heard as a token of its own: from that token to early in the
# corrected word. With the fragment absorbed into the word's span: around the word's start.
REGION_PAD_SECONDS = 0.1
FRAGMENT_REGION_WORD_SHARE = 0.35
ABSORBED_LEAD_SECONDS = 0.2
ABSORBED_REGION_WORD_SHARE = 0.6
# How many of the deepest breaks are checked with Whisper, and how much audio either side.
MAX_CUT_CANDIDATES = 4
VERIFY_AFTER_SECONDS = 1.5
VERIFY_BEFORE_SECONDS = 1.2
# A transcript token is (Whisper's rendering of) the fragment when it is at least this similar.
FRAGMENT_SIMILARITY = 0.5
# quiet_span (how much pause a take already has at a cut) counts only near-silence, stricter than
# the break search, so soft fricatives next to the break are never credited as pause.
QUIET_SPAN_BELOW_SPEECH_DB = 40.0
# Warning text for a stutter that was found but has no clean break (a new take may have one);
# other warnings (corrected word not in the transcript) would repeat on every take.
NO_BREAK_WARNING = "no clean break before the word"
# Endings Whisper tacks onto a word whose clip was cut short; the full word still opens the clip.
_INFLECTIONS = frozenset({"s", "es", "d", "ed", "ing"})


class WhisperUnavailableError(RuntimeError):
    """The verification model could not be loaded (offline, missing, out of memory)."""


@dataclass
class Word:
    """One transcribed word and its time span in seconds."""

    text: str
    start: float
    end: float


@dataclass
class Transcript:
    """Whisper output for one chunk."""

    text: str
    words: list[Word] = field(default_factory=list)


# A failed load is not retried for this long (each chunk would otherwise pay for a failing load).
LOAD_RETRY_SECONDS = 600

_lock = threading.RLock()
_pipeline: Any = None
_load_error: str | None = None
_load_failed_at = 0.0
_warned = False


def model_id() -> str:
    """Hugging Face id of the verification model."""
    return os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL_ID


def _load_pipeline() -> Any:
    import torch  # lazy: heavy
    from transformers import pipeline

    use_cuda = torch.cuda.is_available()
    return pipeline(
        "automatic-speech-recognition",
        model=model_id(),
        dtype=torch.float16 if use_cuda else torch.float32,
        device="cuda:0" if use_cuda else "cpu",
    )


def _get_pipeline() -> Any:
    """The loaded pipeline; loads it on first use. Caller holds ``_lock``."""
    global _pipeline, _load_error, _load_failed_at, _warned
    if _pipeline is not None:
        return _pipeline
    if _load_error is not None and time.monotonic() - _load_failed_at < LOAD_RETRY_SECONDS:
        raise WhisperUnavailableError(_load_error)
    try:
        _pipeline = _load_pipeline()
    except Exception as e:  # any failure (offline, missing weights, CUDA OOM) disables verification
        _load_error = f"{type(e).__name__}: {e}"
        _load_failed_at = time.monotonic()
        log = logger.debug if _warned else logger.warning
        log("Audiobook verification model %s unavailable, skipping checks: %s", model_id(), _load_error)
        _warned = True
        raise WhisperUnavailableError(_load_error) from e
    _load_error = None
    logger.info("Loaded audiobook verification model %s", model_id())
    return _pipeline


def is_loaded() -> bool:
    """Whether the model is currently in memory."""
    return _pipeline is not None


def unload() -> None:
    """Free the model; the next transcription loads it again."""
    global _pipeline
    with _lock:
        had_model = _pipeline is not None
        _pipeline = None
    if not had_model:
        return
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        logger.debug("Whisper unload cleanup failed: %s", e)
    logger.info("Unloaded audiobook verification model")


def _to_16k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=0 if data.shape[0] < data.shape[1] else 1)
    data = data.reshape(-1)
    if sr != WHISPER_SAMPLE_RATE and data.size:
        try:
            import librosa  # lazy: heavy import

            data = librosa.resample(data, orig_sr=sr, target_sr=WHISPER_SAMPLE_RATE)
        except ImportError:
            positions = np.arange(int(round(data.size * WHISPER_SAMPLE_RATE / sr))) * (sr / WHISPER_SAMPLE_RATE)
            data = np.interp(positions, np.arange(data.size), data)
    return np.ascontiguousarray(data, dtype=np.float32)


def parse_pipeline_output(result: Any) -> Transcript:
    """Build a :class:`Transcript` from ``pipeline(..., return_timestamps="word")`` output.

    transformers returns ``{"text": " full text", "chunks": [{"text": " word", "timestamp":
    (start, end)}, ...]}``; an end can be ``None`` for the last word.
    """
    if not isinstance(result, dict):
        return Transcript(text="", words=[])
    words = []
    for chunk in result.get("chunks") or []:
        text = str(chunk.get("text") or "").strip()
        start, end = (tuple(chunk.get("timestamp") or ()) + (None, None))[:2]
        if not text or start is None:
            continue
        start = float(start)
        words.append(Word(text=text, start=start, end=float(end) if end is not None else start))
    return Transcript(text=str(result.get("text") or "").strip(), words=words)


def transcribe_words(audio: np.ndarray, sr: int, language: str | None = None) -> Transcript:
    """Transcribe one chunk with word timestamps (blocking; run it in a thread).

    Args:
        audio: Mono (or multi-channel) float audio.
        sr: Its sample rate; resampled to 16 kHz for Whisper.
        language: Optional language code to skip Whisper's language detection.

    Raises:
        WhisperUnavailableError: The model could not be loaded.
    """
    data = _to_16k_mono(audio, sr)
    if data.size == 0:
        return Transcript(text="", words=[])
    generate_kwargs: dict[str, Any] = {"task": "transcribe"}
    if language:
        generate_kwargs["language"] = language
    with _lock:
        pipe = _get_pipeline()
        result = pipe(
            {"raw": data, "sampling_rate": WHISPER_SAMPLE_RATE},
            return_timestamps="word",
            chunk_length_s=CHUNK_LENGTH_S,
            ignore_warning=True,
            generate_kwargs=generate_kwargs,
        )
    return parse_pipeline_output(result)


_LETTERS_RE = re.compile(r"[^a-z]+")


def _norm(text: str) -> str:
    """Lower-case letters only ("Evaluate," -> "evaluate", "Let's" -> "lets")."""
    return _LETTERS_RE.sub("", (text or "").lower())


def _is_match(token: str, word: str, fragment: str = "") -> bool:
    """Whether ``token`` is the corrected ``word``; the stutter's own fragment never is.

    Whisper usually writes the fragment as a token of its own ("th", "rememb"); being a long
    prefix of a short word it is similar enough to pass the ratio, so a token that is the
    fragment or a strict prefix of the word is skipped.
    """
    if not token:
        return False
    if token == word:
        return True
    if token == fragment or (len(token) < len(word) and word.startswith(token)):
        return False
    return difflib.SequenceMatcher(None, token, word).ratio() >= MATCH_SIMILARITY


def _expected_positions(text: str, stutters: list, tokens: list[str]) -> list[int]:
    """Transcript index where each stutter's fragment is expected, by aligning script and transcript words."""
    spans = [(m.start(), _norm(m.group(0))) for m in re.finditer(r"\S+", text)]
    ref = [word for _, word in spans]
    matcher = difflib.SequenceMatcher(None, ref, tokens, autojunk=False)
    anchors: list[tuple[int, int]] = []  # (script word index, transcript index)
    for block in matcher.get_matching_blocks():
        anchors.extend((block.a + k, block.b + k) for k in range(block.size))
    positions = []
    for stutter in stutters:
        index = sum(1 for start, _ in spans if start < stutter.char_start)
        before = [anchor for anchor in anchors if anchor[0] < index]
        if before:
            ref_index, hyp_index = before[-1]
            positions.append(hyp_index + (index - ref_index))
        else:
            positions.append(index)
    return positions


def _frame_levels(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
    """Smoothed per-frame level in dB: (levels, hop in samples, frame length in samples).

    Frames are ``ENVELOPE_FRAME_SECONDS`` long every ``ENVELOPE_HOP_SECONDS``; a 3-frame median
    removes single-frame clicks and dropouts.
    """
    data = np.asarray(audio, dtype=np.float64).reshape(-1)
    frame = max(1, int(ENVELOPE_FRAME_SECONDS * sr))
    hop = max(1, int(ENVELOPE_HOP_SECONDS * sr))
    if data.size < frame:
        return np.zeros(0), hop, frame
    sums = np.concatenate(([0.0], np.cumsum(np.square(data))))
    starts = np.arange(0, data.size - frame + 1, hop)
    levels = 10.0 * np.log10((sums[starts + frame] - sums[starts]) / frame + 1e-12)
    if levels.size >= 3:
        padded = np.pad(levels, 1, mode="edge")
        levels = np.median(np.stack((padded[:-2], padded[1:-1], padded[2:])), axis=0)
    return levels, hop, frame


@dataclass
class _Break:
    """A quiet run of frames inside the speech."""

    first: int  # frame index
    last: int  # frame index, inclusive
    depth: float  # dB between its floor and the lower of the loudest frames on either side

    @property
    def centre(self) -> int:
        return (self.first + self.last) // 2


def _quiet_threshold(levels: np.ndarray) -> float:
    return float(np.percentile(levels, SPEECH_PERCENTILE)) - QUIET_BELOW_SPEECH_DB


def _quiet_breaks(levels: np.ndarray, low: int, high: int, threshold: float, reach: int) -> list[_Break]:
    """Maximal runs of frames at or below ``threshold`` that overlap frames ``[low, high)``.

    A run touching either end of the take (leading or trailing silence) is not a break.
    """
    size = levels.size
    quiet = levels <= threshold
    breaks: list[_Break] = []
    i = min(max(0, low), size)
    while 0 < i < size and quiet[i] and quiet[i - 1]:
        i -= 1  # a run that starts before the region still counts
    while i < min(high, size):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j + 1 < size and quiet[j + 1]:
            j += 1
        if i > 0 and j < size - 1:
            floor = float(levels[i : j + 1].min())
            left = float(levels[max(0, i - reach) : i].max())
            right = float(levels[j + 1 : j + 1 + reach].max())
            breaks.append(_Break(first=i, last=j, depth=min(left, right) - floor))
        i = j + 1
    return breaks


def _tokens(transcript: Transcript) -> list[str]:
    tokens = [_norm(word.text) for word in transcript.words]
    if not transcript.words:
        tokens = [_norm(part) for part in transcript.text.split()]
    return [token for token in tokens if token]


def _is_fragment_token(token: str, fragment: str, word: str) -> bool:
    """Whether a transcript token is Whisper's rendering of the stutter fragment ("ev", "item" for "iden")."""
    if not token:
        return False
    if token == fragment or (len(token) < len(word) and word.startswith(token)):
        return True
    return difflib.SequenceMatcher(None, token, fragment).ratio() >= FRAGMENT_SIMILARITY


def _starts_with_word(tokens: list[str], word: str) -> bool:
    """Whether a clip's transcript opens with the corrected word itself, not a fragment or a tail of it."""
    if not tokens:
        return False
    token = tokens[0]
    if token == word:
        return True
    if len(token) > len(word) and token.endswith(word):
        return False  # the fragment glued on in front ("rereassess")
    if token.startswith(word) and token[len(word) :] in _INFLECTIONS:
        return True  # Whisper adds an ending to a clipped word ("distinguished" for "distinguish")
    # Same first letter and nearly the same length: "considr" yes; "dentify", "on" no.
    return (
        token[:1] == word[:1]
        and abs(len(token) - len(word)) <= 1
        and difflib.SequenceMatcher(None, token, word).ratio() >= MATCH_SIMILARITY
    )


def _acoustic_cut(
    audio: np.ndarray,
    sr: int,
    words: list[Word],
    tokens: list[str],
    found: int,
    fragment: str,
    target: str,
    previous_word: str,
    transcribe: Callable[[np.ndarray, int], Transcript],
    after: int,
) -> int | None:
    """Sample offset of the quiet break between a stutter's fragment and its corrected word.

    Candidates are the deepest quiet valleys near Whisper's estimate. One is accepted when the
    audio right after it transcribes as starting with the corrected word and the audio right
    before it does not end on the script word before the stutter (which would put the pause in
    front of the fragment). None when no candidate passes: the take has no clean break.

    Args:
        found: Index of the corrected word in ``words``/``tokens``.
        previous_word: Normalised script word before the fragment ("" at the start of a chunk).
        transcribe: Whisper on a short clip.
        after: The cut must come after this sample (the previous stutter's cut).
    """
    levels, hop, frame = _frame_levels(audio, sr)
    if levels.size < 3:
        return None
    word = words[found]
    span = max(0.0, word.end - word.start)
    if found > 0 and _is_fragment_token(tokens[found - 1], fragment, target):
        low_s = words[found - 1].start - REGION_PAD_SECONDS
        high_s = word.start + FRAGMENT_REGION_WORD_SHARE * span + REGION_PAD_SECONDS
    else:
        low_s = word.start - ABSORBED_LEAD_SECONDS
        high_s = word.start + ABSORBED_REGION_WORD_SHARE * span + REGION_PAD_SECONDS
    low = max(0, int(low_s * sr / hop))
    high = min(levels.size, int(math.ceil(high_s * sr / hop)))
    reach = max(1, int(VALLEY_REACH_SECONDS / ENVELOPE_HOP_SECONDS))
    candidates = [
        found_break
        for found_break in _quiet_breaks(levels, low, high, _quiet_threshold(levels), reach)
        if found_break.depth >= VALLEY_MIN_DEPTH_DB
    ]
    candidates.sort(key=lambda found_break: -found_break.depth)
    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    for found_break in candidates[:MAX_CUT_CANDIDATES]:
        cut = int(found_break.centre * hop + frame // 2)
        if cut <= after or cut >= data.size:
            continue
        if not _starts_with_word(_tokens(transcribe(data[cut : cut + int(VERIFY_AFTER_SECONDS * sr)], sr)), target):
            continue
        if previous_word:
            before = _comparable_words(transcribe(data[max(0, cut - int(VERIFY_BEFORE_SECONDS * sr)) : cut], sr).text)
            if before and before[-1] == previous_word:
                continue
        return cut
    return None


def _comparable_words(text: str) -> list[str]:
    """Words as the WER check compares them: digits spelled out ("50" -> "fifty"), hyphens split."""
    from ..utils.script_text import normalise_for_wer  # lazy: keeps this module's import light

    return normalise_for_wer(text)


def _previous_script_word(text: str, stutter, target: str) -> str:
    """The script word spoken before a stutter, skipping earlier links of a chain ("ev... ev... evaluate")."""
    words = _comparable_words((text or "")[: stutter.char_start])
    while words and len(words[-1]) < len(target) and target.startswith(_norm(words[-1])) and _norm(words[-1]):
        words.pop()
    return words[-1] if words else ""


def quiet_span(audio: np.ndarray, cut: int, sr: int) -> int:
    """Length in samples of the near-silent stretch around ``cut`` (0 when ``cut`` is not in one).

    Near-silent is ``QUIET_SPAN_BELOW_SPEECH_DB`` under the take's loud speech: stricter than a
    stutter break, so soft consonants beside the break are not counted as pause already there.
    """
    levels, hop, frame = _frame_levels(audio, sr)
    if levels.size == 0:
        return 0
    threshold = float(np.percentile(levels, SPEECH_PERCENTILE)) - QUIET_SPAN_BELOW_SPEECH_DB
    centre = min(levels.size - 1, max(0, (cut - frame // 2) // hop))
    if levels[centre] > threshold:
        return 0
    first = last = centre
    while first > 0 and levels[first - 1] <= threshold:
        first -= 1
    while last + 1 < levels.size and levels[last + 1] <= threshold:
        last += 1
    return (last - first) * hop + frame


def stutter_cut_points(
    transcript: Transcript,
    stutters: list,
    sr: int,
    *,
    text: str | None = None,
    audio: np.ndarray | None = None,
    transcribe: Callable[[np.ndarray, int], Transcript] | None = None,
) -> tuple[list[int], list[str]]:
    """Sample offsets where a pause goes before each stutter's corrected word.

    For each stutter in order, the corrected word is the next transcript word (after the previous
    match) that equals it or is at least ``MATCH_SIMILARITY`` similar, letters only. With ``text``
    (the chunk's script) the search starts where script/transcript alignment expects the stutter,
    so a stutter late in a long chunk is not matched against an earlier word. The fragment's own
    token (or any strict prefix of the word) is skipped, never matched. Nothing matching within
    ``MATCH_WINDOW`` tokens gives no cut.

    With ``audio`` and ``transcribe`` the cut goes into the quiet break the waveform shows between
    fragment and word (:func:`_acoustic_cut`); a take without one gets no cut and a warning. Without
    ``transcribe`` the cut is Whisper's word start (moved to the quietest nearby point when
    ``audio`` is given), and a token that glues fragment and word ("evevaluate") gives no cut.

    Args:
        transcript: Whisper output for the chunk.
        stutters: ``find_stutters(chunk text)``.
        sr: Sample rate of the chunk audio the offsets refer to.
        text: Optional chunk text for alignment.
        audio: Optional chunk audio.
        transcribe: Optional Whisper call on a short clip, ``(audio, sr) -> Transcript``.

    Returns:
        Tuple of (cut offsets in samples, ascending; one warning per stutter that got no cut).
    """
    cuts: list[int] = []
    warnings: list[str] = []
    words = transcript.words
    tokens = [_norm(word.text) for word in words]
    expected = _expected_positions(text, stutters, tokens) if text else [0] * len(stutters)
    acoustic = audio is not None and transcribe is not None
    position = 0
    for stutter, guess in zip(stutters, expected, strict=True):
        target = _norm(stutter.word)
        fragment = _norm(stutter.fragment)
        start = max(position, guess)
        found = next(
            (j for j in range(start, min(start + MATCH_WINDOW, len(tokens))) if _is_match(tokens[j], target, fragment)),
            None,
        )
        if found is None and start > position:
            # Alignment can overshoot (Whisper merged words); fall back to the plain forward search.
            found = next(
                (
                    j
                    for j in range(position, min(position + MATCH_WINDOW, len(tokens)))
                    if _is_match(tokens[j], target, fragment)
                ),
                None,
            )
        if found is None:
            warnings.append(f"Stutter '{stutter.fragment}... {stutter.word}': corrected word not found in transcript")
            continue
        position = found + 1
        token = tokens[found]
        if acoustic:
            cut = _acoustic_cut(
                audio,
                sr,
                words,
                tokens,
                found,
                fragment,
                target,
                _previous_script_word(text or "", stutter, target),
                transcribe,
                cuts[-1] if cuts else 0,
            )
            if cut is None:
                warnings.append(f"Stutter '{stutter.fragment}... {stutter.word}': {NO_BREAK_WARNING}")
            else:
                cuts.append(cut)
            continue
        if fragment and token.startswith(fragment) and len(token) > len(target):
            warnings.append(
                f"Stutter '{stutter.fragment}... {stutter.word}': transcript glued it into '{words[found].text}'"
            )
            continue
        cut = max(0, int((words[found].start - CUT_LEAD_SECONDS) * sr))
        if audio is not None:
            cut = refine_cut(audio, cut, sr)
        if cuts and cut <= cuts[-1]:
            warnings.append(f"Stutter '{stutter.fragment}... {stutter.word}': overlaps the previous pause")
            continue
        cuts.append(cut)
    return cuts, warnings


def refine_cut(audio: np.ndarray, cut: int, sr: int) -> int:
    """Move a cut to the quietest short frame just around it, so the pause never splits a phoneme."""
    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    if data.size == 0:
        return max(0, cut)
    frame = max(1, int(REFINE_FRAME_SECONDS * sr))
    low = max(0, cut - int(REFINE_BEFORE_SECONDS * sr))
    high = min(data.size, cut + int(REFINE_AFTER_SECONDS * sr))
    if high - low < frame:
        return int(min(max(0, cut), data.size))
    frames = [
        (offset + frame // 2, float(np.mean(np.square(data[offset : offset + frame], dtype=np.float64))))
        for offset in range(low, high - frame + 1, frame)
    ]
    quietest = min(energy for _, energy in frames)
    # Among the (near-)quietest frames, stay closest to Whisper's estimate: in a silent stretch any
    # frame works, and the estimate keeps the pause right before the corrected word.
    candidates = [centre for centre, energy in frames if energy <= quietest * 2 + 1e-9]
    best = min(candidates, key=lambda centre: abs(centre - cut))
    return int(min(max(0, best), data.size))
