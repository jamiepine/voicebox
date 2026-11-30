"""Tests for the acoustic stutter break search (``audiobook_qa.stutter_cut_points`` with ``transcribe``)
and the stitcher's pause top-up.

Synthetic "speech": every word is a tone of its own frequency, so a fake Whisper can transcribe
any clip by finding its loud stretches and naming each by frequency. The full-take transcript
handed to ``stutter_cut_points`` is built by hand, so its timing errors (late word starts, a
dropped fragment) can be chosen per test.

Usage:
    python -m pytest backend/tests/test_stutter_breaks.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.services import audiobook, audiobook_qa as qa
from backend.utils.script_text import find_stutters

SR = 16000
WORD_SECONDS = 0.3
FRAGMENT_SECONDS = 0.15
WORD_GAP_SECONDS = 0.08


class Speech:
    """Lays out words as tones; remembers each word's true span."""

    def __init__(self):
        self.freqs: dict[str, float] = {}
        self.pieces: list[np.ndarray] = []
        self.spans: list[tuple[str, float, float]] = []
        self.pos = 0

    def freq(self, word: str) -> float:
        if word not in self.freqs:
            self.freqs[word] = 300.0 + 40.0 * len(self.freqs)
        return self.freqs[word]

    def word(self, text: str, seconds: float = WORD_SECONDS, amplitude: float = 0.3) -> "Speech":
        n = int(seconds * SR)
        t = np.arange(n) / SR
        tone = (amplitude * np.sin(2 * np.pi * self.freq(text) * t)).astype(np.float32)
        ramp = min(n // 4, int(0.01 * SR))
        tone[:ramp] *= np.linspace(0, 1, ramp, dtype=np.float32)
        tone[-ramp:] *= np.linspace(1, 0, ramp, dtype=np.float32)
        self.pieces.append(tone)
        self.spans.append((text, self.pos / SR, (self.pos + n) / SR))
        self.pos += n
        return self

    def gap(self, seconds: float = WORD_GAP_SECONDS, level: float = 0.0) -> "Speech":
        n = int(seconds * SR)
        self.pieces.append(np.full(n, level, dtype=np.float32) * np.sign(np.sin(np.arange(n))).astype(np.float32))
        self.pos += n
        return self

    def say(self, *words: str) -> "Speech":
        for i, w in enumerate(words):
            if i:
                self.gap()
            self.word(w)
        return self

    @property
    def audio(self) -> np.ndarray:
        return np.concatenate(self.pieces)

    def transcript(self, *, drop: tuple[str, ...] = (), late: float = 0.0, absorb: str | None = None) -> qa.Transcript:
        """Whisper-like transcript: optional dropped tokens, word starts ``late`` seconds late, and
        ``absorb`` (a dropped fragment) folded into the next word's span."""
        words = []
        pending = None
        for text, start, end in self.spans:
            if text == absorb:
                pending = start
                continue
            if text in drop:
                continue
            begin = pending if pending is not None else start
            pending = None
            words.append(qa.Word(text=text, start=begin + late, end=end + late))
        return qa.Transcript(text=" ".join(w.text for w in words), words=words)

    def transcriber(self, calls: list | None = None, *, drop_shorter_than: float = 0.0):
        """Fake Whisper for clips: loud stretches named by their tone frequency.

        ``drop_shorter_than`` (seconds) drops short stretches, as Whisper drops a stutter fragment.
        """
        names = {f: w for w, f in self.freqs.items()}

        def transcribe(clip: np.ndarray, sr: int) -> qa.Transcript:
            if calls is not None:
                calls.append(clip.size)
            frame = int(0.01 * sr)
            n = clip.size // frame
            if n == 0:
                return qa.Transcript(text="", words=[])
            rms = np.sqrt(np.mean(clip[: n * frame].reshape(n, frame) ** 2, axis=1))
            active = rms > 0.02
            words, i = [], 0
            while i < n:
                if not active[i]:
                    i += 1
                    continue
                j = i
                while j < n and active[j]:
                    j += 1
                seg = clip[i * frame : j * frame]
                if j - i >= max(3, drop_shorter_than * 100):  # ignore slivers under 30 ms
                    peak = np.fft.rfftfreq(seg.size, 1 / sr)[int(np.argmax(np.abs(np.fft.rfft(seg))))]
                    nearest = min(names, key=lambda f: abs(f - peak))
                    words.append(qa.Word(text=names[nearest], start=i * frame / sr, end=j * frame / sr))
                i = j
            return qa.Transcript(text=" ".join(w.text for w in words), words=words)

        return transcribe


def _layout(break_seconds: float, *, break_level: float = 0.0) -> Speech:
    speech = Speech().say("we", "need", "to").gap().word("ev", FRAGMENT_SECONDS)
    speech.gap(break_seconds, level=break_level).say("evaluate", "it")
    return speech


TEXT = "we need to ev... evaluate it"


def _span(speech: Speech, word: str) -> tuple[float, float]:
    return next((s, e) for w, s, e in speech.spans if w == word)


class TestAcousticCut:
    def test_cut_lands_in_the_break_when_fragment_is_heard(self):
        speech = _layout(0.2)
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(late=0.12), find_stutters(TEXT), SR, text=TEXT, audio=speech.audio,
            transcribe=speech.transcriber(),
        )
        assert warnings == []
        frag_end, word_start = _span(speech, "ev")[1], _span(speech, "evaluate")[0]
        assert frag_end * SR < cuts[0] < word_start * SR

    def test_cut_lands_between_fragment_and_word_when_whisper_drops_the_fragment(self):
        # Whisper hears "we need to evaluate it": "evaluate" starts where the fragment does, and
        # the deepest quiet nearby is the gap before the fragment. The before-clip check rejects it.
        speech = Speech().say("we", "need", "to").gap(0.3).word("ev", FRAGMENT_SECONDS).gap(0.12)
        speech.say("evaluate", "it")
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(absorb="ev"), find_stutters(TEXT), SR, text=TEXT, audio=speech.audio,
            transcribe=speech.transcriber(),
        )
        assert warnings == []
        frag_end, word_start = _span(speech, "ev")[1], _span(speech, "evaluate")[0]
        assert frag_end * SR < cuts[0] < word_start * SR

    def test_no_break_gives_no_cut(self):
        speech = _layout(0.0)  # fragment runs straight into the word
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(absorb="ev"), find_stutters(TEXT), SR, text=TEXT, audio=speech.audio,
            transcribe=speech.transcriber(),
        )
        assert cuts == []
        assert len(warnings) == 1 and "no clean break" in warnings[0]

    def test_soft_dip_is_not_a_break(self):
        speech = _layout(0.15, break_level=0.05)  # only ~16 dB under the speech
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(absorb="ev"), find_stutters(TEXT), SR, text=TEXT, audio=speech.audio,
            transcribe=speech.transcriber(),
        )
        assert cuts == [] and "no clean break" in warnings[0]

    def test_glued_token_still_searched_acoustically(self):
        # Whisper glued fragment and word into one token; the waveform still has the break.
        speech = _layout(0.2)
        glued = speech.transcript(absorb="ev")
        glued.words = [qa.Word("evevaluate", w.start, w.end) if w.text == "evaluate" else w for w in glued.words]
        cuts, warnings = qa.stutter_cut_points(
            glued, find_stutters(TEXT), SR, text=TEXT, audio=speech.audio, transcribe=speech.transcriber()
        )
        assert warnings == []
        assert _span(speech, "ev")[1] * SR < cuts[0] < _span(speech, "evaluate")[0] * SR

    def test_two_stutters_in_order(self):
        text = "we ev... evaluate it and con... consider it"
        speech = Speech().say("we").gap().word("ev", FRAGMENT_SECONDS).gap(0.2).say("evaluate", "it", "and")
        speech.gap().word("con", FRAGMENT_SECONDS).gap(0.2).say("consider", "it")
        calls: list = []
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(late=0.05), find_stutters(text), SR, text=text, audio=speech.audio,
            transcribe=speech.transcriber(calls),
        )
        assert warnings == [] and len(cuts) == 2 and cuts[0] < cuts[1]
        assert _span(speech, "ev")[1] * SR < cuts[0] < _span(speech, "evaluate")[0] * SR
        assert _span(speech, "con")[1] * SR < cuts[1] < _span(speech, "consider")[0] * SR
        assert len(calls) <= 2 * 2 * qa.MAX_CUT_CANDIDATES

    def test_stutter_chain_cut_goes_before_the_word(self):
        # "ev... ev... evaluate": the word before the stutter is "to", not the chain's first "ev".
        text = "we need to ev... ev... evaluate it"
        speech = Speech().say("we", "need", "to").gap().word("ev", FRAGMENT_SECONDS).gap(0.2)
        speech.word("ev", FRAGMENT_SECONDS).gap(0.2).say("evaluate", "it")
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(), find_stutters(text), SR, text=text, audio=speech.audio,
            transcribe=speech.transcriber(),
        )
        second_ev_end = [e for w, _s, e in speech.spans if w == "ev"][1]
        assert warnings == []
        assert second_ev_end * SR < cuts[0] < _span(speech, "evaluate")[0] * SR

    @pytest.mark.parametrize("heard_as", ["fifty", "50"])
    def test_numeral_before_the_stutter_never_puts_the_pause_before_the_fragment(self, heard_as):
        # The script spells "fifty"; Whisper may write "50". With the fragment dropped from clips the
        # before-fragment break looks valid from the after side, so only the before check stops it.
        text = "we spent fifty re... reassessing it"
        speech = Speech().say("we", "spent", heard_as).gap(0.3).word("re", FRAGMENT_SECONDS).gap(0.12)
        speech.say("reassessing", "it")
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(absorb="re"), find_stutters(text), SR, text=text, audio=speech.audio,
            transcribe=speech.transcriber(drop_shorter_than=0.2),
        )
        fragment_start = _span(speech, "re")[0]
        assert all(cut > fragment_start * SR for cut in cuts)
        assert cuts or "no clean break" in warnings[0]

    def test_numeral_case_finds_the_break_when_the_fragment_is_heard(self):
        text = "we spent fifty re... reassessing it"
        speech = Speech().say("we", "spent", "50").gap(0.3).word("re", FRAGMENT_SECONDS).gap(0.12)
        speech.say("reassessing", "it")
        cuts, warnings = qa.stutter_cut_points(
            speech.transcript(absorb="re"), find_stutters(text), SR, text=text, audio=speech.audio,
            transcribe=speech.transcriber(),
        )
        assert warnings == []
        assert _span(speech, "re")[1] * SR < cuts[0] < _span(speech, "reassessing")[0] * SR

    def test_without_transcribe_keeps_whisper_timing(self):
        speech = _layout(0.2)
        transcript = speech.transcript()
        cuts, _ = qa.stutter_cut_points(transcript, find_stutters(TEXT), SR, text=TEXT)
        start = next(w.start for w in transcript.words if w.text == "evaluate")
        assert cuts == [int((start - qa.CUT_LEAD_SECONDS) * SR)]


class TestQuietSpan:
    def test_measures_the_break_around_the_cut(self):
        speech = _layout(0.25)
        frag_end, word_start = _span(speech, "ev")[1], _span(speech, "evaluate")[0]
        span = qa.quiet_span(speech.audio, int((frag_end + word_start) / 2 * SR), SR)
        assert 0.22 * SR <= span <= 0.3 * SR

    def test_zero_inside_speech(self):
        speech = _layout(0.25)
        start, end = _span(speech, "evaluate")
        assert qa.quiet_span(speech.audio, int((start + end) / 2 * SR), SR) == 0


class TestAssembleTopUp:
    def test_existing_break_is_topped_up_to_the_pause(self):
        sr = audiobook.SAMPLE_RATE
        tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
        gap = np.zeros(int(0.2 * sr), dtype=np.float32)
        clip = np.concatenate([tone, gap, tone])
        cut = sr + gap.size // 2
        out = audiobook._assemble([(clip, 0, [cut])], stutter_pause_ms=300)
        added = out.size - clip.size
        assert 0.08 * sr <= added <= 0.12 * sr  # ~300 ms total, not 500

    def test_long_break_gets_nothing_added(self):
        sr = audiobook.SAMPLE_RATE
        tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
        clip = np.concatenate([tone, np.zeros(int(0.6 * sr), dtype=np.float32), tone])
        out = audiobook._assemble([(clip, 0, [sr + int(0.3 * sr)])], stutter_pause_ms=300)
        assert out.size == clip.size


@pytest.mark.parametrize(
    ("tokens", "word", "expected"),
    [
        (["evaluate", "it"], "evaluate", True),
        (["considr"], "consider", True),
        (["ev", "evaluate"], "evaluate", False),
        (["rereassess"], "reassess", False),
        (["distinguished", "obligation"], "distinguish", True),
        (["reassessing"], "reassess", True),
        (["distinguishable"], "distinguish", False),
        (["rereassessed"], "reassess", False),
        (["dentify"], "identify", False),
        (["on", "consider"], "consider", False),
        ([], "x", False),
    ],
)
def test_starts_with_word(tokens, word, expected):
    assert qa._starts_with_word(tokens, word) is expected
