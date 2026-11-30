"""Tests for the audiobook script pipeline: .docx/zip reading, TTS sanitising and chunk planning."""

import io
import json
import math
import os
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from backend.utils import script_text
from backend.utils.script_text import (
    PlanOptions,
    SanitizedParagraph,
    SanitizeOptions,
    Sentence,
    docx_paragraphs,
    max_new_tokens_for_words,
    number_to_words,
    parse_clean_text,
    plan_chunks,
    read_script_zip,
    sanitize_paragraphs,
)

# Optional real-world script zip for the end-to-end sanitizer check; skipped when unset.
SAMPLE_ZIP = Path(os.environ.get("VOICEBOX_SAMPLE_SCRIPT_ZIP") or "__no_sample_script_zip__")
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
WPS_NS = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Override PartName="/{part}" '
    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    "</Types>"
)
WHITELIST_EXTRA = set(" .,;:!?'-\n")
MAX_CHARS = PlanOptions().max_chars


def make_docx(body_xml: str, *, part: str = "word/document.xml") -> bytes:
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}" xmlns:mc="{MC_NS}" xmlns:wps="{WPS_NS}">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", CONTENT_TYPES.format(part=part))
        docx.writestr(part, document)
    return buffer.getvalue()


def para_xml(text: str) -> str:
    return f'<w:p><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


def docx_with(*paragraphs: str) -> bytes:
    return make_docx("".join(para_xml(p) for p in paragraphs))


def make_zip(entries: dict[str, bytes | None]) -> bytes:
    """Build a zip in memory; a ``None`` value writes a directory entry."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            if data is None:
                archive.writestr(zipfile.ZipInfo(name), b"")
            else:
                archive.writestr(name, data)
    return buffer.getvalue()


def clean(text: str, **options) -> str:
    return sanitize_paragraphs([text], SanitizeOptions(**options)).clean_text


def sentence_texts(paragraph: SanitizedParagraph) -> list[tuple[str, bool]]:
    return [(s.text, s.is_heading) for s in paragraph.sentences]


def structure(paragraphs: list[SanitizedParagraph]) -> list[list[tuple[str, bool]]]:
    return [sentence_texts(p) for p in paragraphs]


def sentence_of(length: int) -> str:
    """A sentence of exactly ``length`` characters ending with a period."""
    body = ("Word " + "word " * (length // 5 + 2))[: length - 1]
    if body.endswith(" "):
        body = body[:-1] + "x"
    return body + "."


def body_paragraph(*sentences: str) -> SanitizedParagraph:
    return SanitizedParagraph(sentences=[Sentence(text=s, is_heading=False) for s in sentences])


def heading_paragraph(heading: str, *sentences: str) -> SanitizedParagraph:
    return SanitizedParagraph(
        sentences=[Sentence(text=heading, is_heading=True), *(Sentence(text=s, is_heading=False) for s in sentences)]
    )


STUTTERS = [
    ("ev-evaluate", "ev", "evaluate"),
    ("con-consider", "con", "consider"),
    ("Ima-Imagine", "Ima", "Imagine"),
    ("iden-identify", "iden", "identify"),
    ("rea-reassess", "rea", "reassess"),
    ("fore-forecast", "fore", "forecast"),
    ("Dif-Different", "Dif", "Different"),
    ("ad-adjust", "ad", "adjust"),
    ("re-require", "re", "require"),
    ("re-review", "re", "review"),
    ("re-reviewed", "re", "reviewed"),
    ("ex-examine", "ex", "examine"),
    ("ex-example", "ex", "example"),
    ("ex-explain", "ex", "explain"),
    ("de-determine", "de", "determine"),
    ("de-develop", "de", "develop"),
    ("sub-substitute", "sub", "substitute"),
    ("pro-processes", "pro", "processes"),
    ("cal-calculate", "cal", "calculate"),
    ("under-understand", "under", "understand"),
]


class TestStutters:
    @pytest.mark.parametrize(("token", "fragment", "word"), STUTTERS)
    def test_drop(self, token, fragment, word):
        assert clean(f"We need to {token} the result.") == f"We need to {word} the result."

    @pytest.mark.parametrize(("token", "fragment", "word"), STUTTERS)
    def test_comma(self, token, fragment, word):
        assert clean(f"We need to {token} the result.", stutter_style="comma") == f"We need to {fragment}, {word} the result."

    @pytest.mark.parametrize(("token", "fragment", "word"), STUTTERS)
    def test_ellipsis(self, token, fragment, word):
        result = clean(f"We need to {token} the result.", stutter_style="ellipsis")
        assert result == f"We need to {fragment}... {word} the result."

    @pytest.mark.parametrize(("token", "fragment", "word"), STUTTERS)
    def test_keep_leaves_hyphen_but_still_splits_compounds(self, token, fragment, word):
        result = clean(f"We need to {token} the cost-of-goods-sold figure.", stutter_style="keep")
        assert result == f"We need to {token} the cost of goods sold figure."

    def test_drop_restores_capital_at_sentence_start(self):
        assert clean("Ima-imagine a company.") == "Imagine a company."

    def test_ellipsis_stutter_does_not_split_the_sentence(self):
        result = sanitize_paragraphs(
            ["Opening Title.", "Ima-Imagine a growing company. It needs cash."],
            SanitizeOptions(stutter_style="ellipsis"),
        )
        assert [s.text for s in result.paragraphs[1].sentences] == ["Ima... Imagine a growing company.", "It needs cash."]

    def test_compound_before_stutter_does_not_hide_it(self):
        assert clean("Check the cost-con-consider step.") == "Check the cost consider step."

    def test_double_stutter(self):
        assert clean("Let us e-e-evaluate it.") == "Let us evaluate it."

    @pytest.mark.parametrize("style", ["drop", "comma", "ellipsis", "keep"])
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("A one-on-one meeting.", "A one on one meeting."),
            ("A no-nonsense approach.", "A no nonsense approach."),
            ("Run a T-test today.", "Run a T test today."),
            ("The S-shaped curve.", "The S shaped curve."),
        ],
    )
    def test_real_compounds_are_not_stutters(self, style, text, expected):
        assert clean(text, stutter_style=style) == expected

    def test_drop_keeps_lower_case_mid_sentence(self):
        assert clean("We Con-consider it.") == "We consider it."
        assert clean("S-so we start.") == "So we start."

    @pytest.mark.parametrize("style", ["drop", "comma", "ellipsis", "keep"])
    def test_heading_detection_ignores_stutter_style(self, style):
        result = sanitize_paragraphs(
            ["Opening Title.", "Ima-Imagine a company. It needs cash."], SanitizeOptions(stutter_style=style)
        )
        assert not any(s.is_heading for s in result.paragraphs[1].sentences)

    def test_repeated_word_stutters_are_left_alone(self):
        assert clean("Now, now, let's see. But, but why?") == "Now, now, let's see. But, but why?"

    def test_change_is_logged(self):
        result = sanitize_paragraphs(["Title here.", "We ev-evaluate it."])
        stutters = [c for c in result.changes if c.rule == "stutter"]
        assert [(c.before, c.after, c.paragraph) for c in stutters] == [("ev-evaluate", "evaluate", 1)]

    def test_unknown_style_rejected(self):
        with pytest.raises(ValueError, match="stutter_style"):
            SanitizeOptions(stutter_style="mumble")


class TestCompounds:
    @pytest.mark.parametrize(
        ("token", "expected"),
        [
            ("well-known", "well known"),
            ("re-evaluate", "re evaluate"),
            ("co-op", "co op"),
            ("E-commerce", "E commerce"),
            ("cumulative-average-time", "cumulative average time"),
            ("cost-of-goods-sold", "cost of goods sold"),
            ("Eighty-Two-Thousand-Five-Hundred-Dollar", "Eighty Two Thousand Five Hundred Dollar"),
            ("CMA-style", "CMA style"),
            ("per-unit", "per unit"),
            ("add-back", "add back"),
            ("re-read", "re read"),
            ("Medium- and Long-Term", "Medium and Long Term"),
        ],
    )
    def test_compound_hyphens_become_spaces(self, token, expected):
        assert clean(f"The {token} item.") == f"The {expected} item."


class TestNumbersAndSymbols:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("It costs $12.5 today.", "It costs twelve point five dollars today."),
            ("It costs $12.50 today.", "It costs twelve dollars and fifty cents today."),
            ("It costs $1 today.", "It costs one dollar today."),
            ("It costs $0.99 today.", "It costs ninety nine cents today."),
            ("A $2.5 million loan.", "A two point five million dollars loan."),
            ("A $5k budget.", "A five thousand dollars budget."),
            ("Margins fell 15% this year.", "Margins fell fifteen percent this year."),
            ("Rates rose 12.5%.", "Rates rose twelve point five percent."),
            ("We sold 1,250 units.", "We sold one thousand two hundred and fifty units."),
            ("We sold 1005 units.", "We sold one thousand and five units."),
            ("Revenue of 1,000,000 dollars.", "Revenue of one million dollars."),
            ("In 2024 sales grew.", "In twenty twenty four sales grew."),
            ("In 2005 sales grew.", "In two thousand five sales grew."),
            ("In 1999 sales grew.", "In nineteen ninety nine sales grew."),
            ("In the 1990s things changed.", "In the nineteen nineties things changed."),
            ("The 1st and 22nd items.", "The first and twenty second items."),
            ("The 3rd and 11th items.", "The third and eleventh items."),
            ("Pi is 3.14 roughly.", "Pi is three point one four roughly."),
            ("Pages 5-10 cover it.", "Pages five to ten cover it."),
            ("Pages 5\u201310 cover it.", "Pages five to ten cover it."),
            ("R&D spending.", "R and D spending."),
            ("Use 2 + 2 = 4 here.", "Use two plus two equals four here."),
            ("Choose and/or skip.", "Choose and or skip."),
            ("It costs $40/hour.", "It costs forty dollars per hour."),
            ("About 1/2 of it.", "About one half of it."),
            ("Meet at 3:30 today.", "Meet at three thirty today."),
            ("A 3:1 ratio.", "A three to one ratio."),
            ("A 1.5:1 ratio.", "A one point five to one ratio."),
            ("In 2023/24 we grew.", "In twenty twenty three to twenty twenty four we grew."),
            ("Compare Q1/Q2 results.", "Compare Q one or Q two results."),
            ("It costs $3 m.", "It costs three million dollars."),
            ("It costs $3 more.", "It costs three dollars more."),
            ("A temperature of -5 today.", "A temperature of minus five today."),
            ("Write to me @ home.", "Write to me at home."),
            ("Item #3 is next.", "Item number three is next."),
        ],
    )
    def test_expansion(self, text, expected):
        assert clean(text) == expected

    def test_disabled_keeps_digits_and_drops_symbols(self):
        result = sanitize_paragraphs(["We sold 1,250 units at 15%."], SanitizeOptions(expand_numbers=False))
        assert result.clean_text == "We sold 1,250 units at 15."
        assert result.removed_chars == {"%": 1}

    @pytest.mark.parametrize(
        ("number", "words"),
        [
            (0, "zero"),
            (7, "seven"),
            (-7, "minus seven"),
            (100, "one hundred"),
            (115, "one hundred and fifteen"),
            (1_000_000, "one million"),
            (
                999_999_999,
                "nine hundred and ninety nine million nine hundred and ninety nine thousand nine hundred and ninety nine",
            ),
        ],
    )
    def test_number_to_words(self, number, words):
        assert number_to_words(number) == words


class TestAbbreviations:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Costs, e.g. rent, rose.", "Costs, for example rent, rose."),
            ("Fixed, i.e. constant, costs.", "Fixed, that is constant, costs."),
            ("Ideal vs. practical.", "Ideal versus practical."),
            ("Rent, wages, etc.", "Rent, wages, et cetera."),
            ("Rent, wages, etc. All rose.", "Rent, wages, et cetera. All rose."),
            ("Dr. Smith met Mr. Jones.", "Doctor Smith met Mister Jones."),
        ],
    )
    def test_expansion(self, text, expected):
        assert clean(text) == expected

    def test_disabled_abbreviation_does_not_split_sentence(self):
        result = sanitize_paragraphs(["Talk to Dr. Smith today. Then leave."], SanitizeOptions(expand_abbreviations=False))
        assert [s.text for s in result.paragraphs[0].sentences] == ["Talk to Dr. Smith today.", "Then leave."]

    def test_dotted_acronym_does_not_split_sentence(self):
        result = sanitize_paragraphs(["The U.S. Army grew. It won."])
        assert [s.text for s in result.paragraphs[0].sentences] == ["The U.S. Army grew.", "It won."]

    @pytest.mark.parametrize(
        ("text", "sentences"),
        [
            ("I live on Main St. Then I left.", ["I live on Main Street.", "Then I left."]),
            ("Visit St. Louis today.", ["Visit Saint Louis today."]),
            ("Go to the U.K. Then go home.", ["Go to the U.K.", "Then go home."]),
        ],
    )
    def test_sentence_ending_abbreviation_splits(self, text, sentences):
        assert [s.text for s in sanitize_paragraphs([text]).paragraphs[0].sentences] == sentences


class TestMarkupQuotesDashes:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("**Bold** and _italic_ text.", "Bold and italic text."),
            ("Pause here [pause] then go.", "Pause here then go."),
            ("Costs {note} rise.", "Costs rise."),
            ("Fixed costs (like rent) stay flat.", "Fixed costs, like rent, stay flat."),
            ("Fixed costs stay flat (mostly).", "Fixed costs stay flat, mostly."),
            ("\u2022 First bullet point", "First bullet point."),
            ("- Dash bullet point", "Dash bullet point."),
            ("1. Numbered item here", "Numbered item here."),
            ("# Heading text", "Heading text."),
            ("<b>Tagged</b> text.", "Tagged text."),
            ("\u201cHello,\u201d she said.", "Hello, she said."),
            ("It\u2019s the students\u2019 choice.", "It's the students' choice."),
            ("He said 'maybe' twice.", "He said maybe twice."),
            ("Profit \u2014 not revenue \u2014 matters.", "Profit, not revenue, matters."),
            ("Profit -- not revenue.", "Profit, not revenue."),
            ("Profit - not revenue.", "Profit, not revenue."),
            ("Visit https://example.com/page for more.", "Visit for more."),
            ("Wait... what?!", "Wait... what?"),
            ("Really!!", "Really!"),
            ("Hello , world .", "Hello, world."),
            ("Cost : value ; next", "Cost: value; next."),
        ],
    )
    def test_cleanup(self, text, expected):
        assert clean(text) == expected

    def test_url_and_email_warning(self):
        result = sanitize_paragraphs(["See www.example.com or mail me@example.com today."])
        assert result.clean_text == "See or mail today."
        assert any("URL" in warning for warning in result.warnings)


class TestUnicodeAndWhitelist:
    def test_invisible_characters_removed_and_counted(self):
        result = sanitize_paragraphs(["\ufeffcost\u00adly sol\u200butions."])
        assert result.clean_text == "costly solutions."
        assert result.removed_chars == {"U+FEFF": 1, "U+00AD": 1, "U+200B": 1}

    def test_nfkc_and_whitespace(self):
        assert clean("\ufb01nance\u00a0and   costs\u2026") == "finance and costs..."

    def test_unpronounceable_symbols_removed(self):
        result = sanitize_paragraphs(["Revenue \u2192 profit \u2713 done."])
        assert result.clean_text == "Revenue profit done."
        assert result.removed_chars == {"\u2192": 1, "\u2713": 1}
        assert {c.rule for c in result.changes} >= {"whitelist"}

    def test_non_latin_letters_and_marks_kept(self):
        assert clean("R\u00e9sum\u00e9 na\u00efve caf\u00e9.") == "R\u00e9sum\u00e9 na\u00efve caf\u00e9."
        hindi = "\u092d\u093e\u0930\u0924 \u092e\u0947\u0902 \u0935\u0930\u094d\u0937\u093e\u0964"
        assert clean(hindi) == hindi[:-1] + "."

    def test_only_whitelisted_characters_remain(self):
        result = sanitize_paragraphs(["Mixed \u00a7 symbols | here ^ and ~ there * now \\ done \u20ac"])
        assert all(ch.isalnum() or ch in WHITELIST_EXTRA for ch in result.clean_text)


class TestHeadings:
    @pytest.mark.parametrize(
        ("paragraph", "heading"),
        [
            (
                "Learning Curves What You Will Learn. Before we begin calculating, I want to set the goals.",
                "Learning Curves What You Will Learn.",
            ),
            ("Why Experience Can Reduce Labor Time. Let's begin with the basics.", "Why Experience Can Reduce Labor Time."),
            (
                "CMA Practice One Average Hours at Four Units. Alright, let's test your understanding.",
                "CMA Practice One Average Hours at Four Units.",
            ),
            ("Which Budget Method Starts From Zero? Here's our second question.", "Which Budget Method Starts From Zero?"),
            (
                "A Five-Hundred-Thousand-Dollar Asset Need Leaves Three-Hundred-Thousand Dollars in E F N. "
                "Alright, let's work through it.",
                "A Five Hundred Thousand Dollar Asset Need Leaves Three Hundred Thousand Dollars in E F N.",
            ),
        ],
    )
    def test_fused_heading_split(self, paragraph, heading):
        result = sanitize_paragraphs(["Chapter Title.", paragraph])
        sentences = result.paragraphs[1].sentences
        assert (sentences[0].text, sentences[0].is_heading) == (heading, True)
        assert len(sentences) >= 2
        assert not any(s.is_heading for s in sentences[1:])

    @pytest.mark.parametrize(
        "paragraph",
        [
            "Now, here's something important. We will see why.",
            "Let's begin. The first step is easy.",
            "First, quotation pricing. It matters a lot.",
            "No. Absolutely not.",
            "So what's the change in E B I T? Let's see.",
            "How much does E B I T increase? Let's see.",
            "Project A.",
            "Product B wins on the single constraint.",
        ],
    )
    def test_not_a_heading(self, paragraph):
        result = sanitize_paragraphs(["Chapter Title.", paragraph])
        assert not any(s.is_heading for s in result.paragraphs[1].sentences)

    def test_chapter_first_sentence_is_title(self):
        result = sanitize_paragraphs(["Welcome, everyone! Today we start."])
        assert sentence_texts(result.paragraphs[0]) == [("Welcome, everyone!", True), ("Today we start.", False)]

    def test_detection_can_be_disabled(self):
        result = sanitize_paragraphs(
            ["Chapter Title.", "Learning Curves What You Will Learn. Before we begin."],
            SanitizeOptions(split_fused_headings=False),
        )
        assert not any(s.is_heading for p in result.paragraphs for s in p.sentences)
        assert len(result.paragraphs[1].sentences) == 2

    def test_heading_change_logged(self):
        result = sanitize_paragraphs(["Chapter Title.", "Why Experience Matters. Let's begin."])
        assert [c.before for c in result.changes if c.rule == "heading"] == ["Chapter Title.", "Why Experience Matters."]


class TestParagraphsAndCleanText:
    def test_paragraph_broken_mid_sentence_is_joined(self):
        result = sanitize_paragraphs(["Title.", "Welcome, everyone! Today,", "we're going to explore budgets."])
        assert result.clean_text == "Title.\n\nWelcome, everyone! Today, we're going to explore budgets."
        assert any(c.rule == "paragraph_join" for c in result.changes)

    def test_terminal_punctuation_added(self):
        result = sanitize_paragraphs(["Title.", "No punctuation here", "Ends with colon:", "Next one."])
        assert result.clean_text == "Title.\n\nNo punctuation here.\n\nEnds with colon.\n\nNext one."

    def test_empty_paragraphs_dropped(self):
        result = sanitize_paragraphs(["", "   ", "\u200b", "Text."])
        assert result.clean_text == "Text."
        assert len(result.paragraphs) == 1

    def test_clean_text_format(self):
        result = sanitize_paragraphs(["Title Here.", "One. Two.", "Three."])
        assert result.clean_text == "Title Here.\n\nOne. Two.\n\nThree."

    def test_lexicon_is_whole_word_and_case_sensitive(self):
        opts = SanitizeOptions(lexicon={"CMA": "C M A", "GAAP": "gap"})
        result = sanitize_paragraphs(["The CMA-style GAAP rules. CMAs and cma too."], opts)
        assert result.clean_text == "The C M A style gap rules. CMAs and cma too."
        assert [c.rule for c in result.changes[:2]] == ["lexicon", "lexicon"]

    def test_from_settings_ignores_unknown_and_none(self):
        opts = SanitizeOptions.from_settings({"stutter_style": "comma", "lexicon": {"A": "B"}, "batch_size": 2, "expand_numbers": None})
        assert (opts.stutter_style, opts.lexicon, opts.expand_numbers) == ("comma", {"A": "B"}, True)

    def test_changes_are_capped(self):
        paragraphs = [f"We ev-evaluate item {i}." for i in range(script_text.MAX_CHANGES + 50)]
        result = sanitize_paragraphs(paragraphs, SanitizeOptions(expand_numbers=False))
        assert len(result.changes) == script_text.MAX_CHANGES
        assert any("further changes" in warning for warning in result.warnings)

    def test_warnings_for_acronyms_and_letter_runs(self):
        result = sanitize_paragraphs(["Title.", "The CMA exam covers A B B budgets."])
        assert any("CMA" in w for w in result.warnings)
        assert any("A B B" in w for w in result.warnings)

    def test_parse_clean_text_round_trip(self):
        result = sanitize_paragraphs(
            [
                "Learning Curves in Budgeting.",
                "Welcome, everyone!",
                "Learning Curves What You Will Learn. Before we begin, we plan. Then we ev-evaluate.",
                "Project A.",
            ]
        )
        assert structure(parse_clean_text(result.clean_text)) == structure(result.paragraphs)

    def test_parse_clean_text_line_heading(self):
        paragraphs = parse_clean_text("Title.\r\n\r\nSection Two\nBody starts here. More body.\n\n\nLast one")
        assert structure(paragraphs) == [
            [("Title.", True)],
            [("Section Two.", True), ("Body starts here.", False), ("More body.", False)],
            [("Last one.", True)],
        ]

    def test_parse_clean_text_wrapped_line_is_not_heading(self):
        paragraphs = parse_clean_text("Title.\n\nThis line wraps\nonto the next line.")
        assert structure(paragraphs)[1] == [("This line wraps onto the next line.", False)]

    def test_parse_clean_text_without_heading_detection(self):
        paragraphs = parse_clean_text("Title.\n\nSection Two\nBody here.", detect_headings=False)
        assert not any(s.is_heading for p in paragraphs for s in p.sentences)
        assert structure(paragraphs)[1] == [("Section Two.", False), ("Body here.", False)]


class TestPlanner:
    def test_empty(self):
        assert plan_chunks([]) == []

    def test_no_chunk_exceeds_max_and_sentences_stay_whole(self):
        lengths = [40, 310, 120, 66, 200, 90, 180, 300, 75, 150, 260, 45, 230, 110, 95, 280, 60, 140]
        paragraphs = [body_paragraph(sentence_of(n)) for n in lengths]
        paragraphs[5] = heading_paragraph("A Mid Chapter Heading.", sentence_of(120), sentence_of(70))
        chunks = plan_chunks(paragraphs)
        assert all(chunk.chars <= MAX_CHARS for chunk in chunks)
        assert all(chunk.chars == len(chunk.text) for chunk in chunks)
        everything = " ".join(s.text for p in paragraphs for s in p.sentences)
        assert " ".join(chunk.text for chunk in chunks) == everything
        sentences = {s.text for p in paragraphs for s in p.sentences}
        for chunk in chunks:
            rebuilt = re.split(r"(?<=\.) ", chunk.text)
            assert all(part in sentences for part in rebuilt)

    def test_sections_are_balanced(self):
        chunks = plan_chunks([body_paragraph(sentence_of(99)) for _ in range(10)])
        assert len(chunks) == math.ceil((10 * 99 + 9) / PlanOptions().target_chars)
        assert all(250 <= chunk.chars <= 450 for chunk in chunks)

    def test_heading_starts_a_chunk_and_sections_never_share(self):
        paragraphs = [
            heading_paragraph("Section One Title.", sentence_of(80)),
            body_paragraph(sentence_of(60)),
            heading_paragraph("Section Two Title.", sentence_of(70)),
        ]
        chunks = plan_chunks(paragraphs)
        assert [chunk.kind for chunk in chunks] == ["heading", "heading"]
        assert chunks[0].text.startswith("Section One Title. ")
        assert chunks[1].text.startswith("Section Two Title. ")
        assert "Section Two" not in chunks[0].text
        assert [chunk.pause_after_ms for chunk in chunks] == [PlanOptions().heading_gap_ms, 0]

    def test_trailing_small_chunk_merged(self):
        chunks = plan_chunks([body_paragraph(sentence_of(380)), body_paragraph(sentence_of(380)), body_paragraph(sentence_of(100))])
        assert [chunk.chars for chunk in chunks] == [380, 481]

    def test_trailing_small_chunk_kept_when_merge_would_exceed_max(self):
        chunks = plan_chunks([body_paragraph(sentence_of(550)), body_paragraph(sentence_of(550)), body_paragraph(sentence_of(100))])
        assert [chunk.chars for chunk in chunks] == [550, 550, 100]

    def test_long_sentence_split_at_clause(self):
        sentence = ", ".join(f"clause {i} " + "x" * 40 for i in range(15)) + "."
        assert len(sentence) > MAX_CHARS
        chunks = plan_chunks([body_paragraph(sentence)])
        assert len(chunks) >= 2
        assert chunks[0].text.endswith(",")
        assert all(chunk.chars <= MAX_CHARS for chunk in chunks)
        assert " ".join(chunk.text for chunk in chunks) == sentence
        assert chunks[0].pause_after_ms == PlanOptions().sentence_gap_ms

    def test_long_sentence_without_punctuation_split_at_space(self):
        sentence = ("word " * 200).strip() + "."
        chunks = plan_chunks([body_paragraph(sentence)])
        assert all(chunk.chars <= MAX_CHARS for chunk in chunks)
        assert " ".join(chunk.text for chunk in chunks) == sentence

    def test_unbreakable_text_hard_cut(self):
        sentence = "x" * 1500 + "."
        chunks = plan_chunks([body_paragraph(sentence)])
        assert [chunk.chars for chunk in chunks] == [600, 600, 301]
        assert "".join(chunk.text for chunk in chunks) == sentence

    def test_pause_rules(self):
        opts = PlanOptions(target_chars=100, min_chars=10, max_chars=150)
        paragraphs = [
            body_paragraph(sentence_of(90), sentence_of(90)),
            body_paragraph(sentence_of(90)),
            heading_paragraph("Lonely Heading."),
            heading_paragraph("Next Heading.", sentence_of(90)),
        ]
        chunks = plan_chunks(paragraphs, opts)
        assert [(chunk.kind, chunk.pause_after_ms) for chunk in chunks] == [
            ("body", opts.sentence_gap_ms),
            ("body", opts.paragraph_gap_ms),
            ("body", opts.heading_gap_ms),
            ("heading", opts.heading_gap_ms),
            ("heading", 0),
        ]
        assert [chunk.boundary for chunk in chunks] == ["sentence", "paragraph", "heading", "heading", "end"]
        assert chunks[-1].text.startswith("Next Heading. Word")

    def test_v2_gap_defaults(self):
        opts = PlanOptions()
        assert (opts.sentence_gap_ms, opts.paragraph_gap_ms, opts.heading_gap_ms) == (550, 850, 1300)

    def test_boundary_gap_and_legacy_inference(self):
        gaps = {"sentence_gap_ms": 1, "paragraph_gap_ms": 2, "heading_gap_ms": 3}
        assert [script_text.boundary_gap_ms(b, **gaps) for b in ("sentence", "paragraph", "heading", "end", None)] == [
            1,
            2,
            3,
            0,
            1,
        ]
        infer = script_text.infer_boundary
        assert infer(is_last=True, next_kind=None, pause_after_ms=800) == "end"
        assert infer(is_last=False, next_kind="heading", pause_after_ms=250) == "heading"
        assert infer(is_last=False, next_kind="body", pause_after_ms=450) == "paragraph"
        assert infer(is_last=False, next_kind="body", pause_after_ms=250) == "sentence"

    def test_paragraph_gap(self):
        opts = PlanOptions(target_chars=100, min_chars=10, max_chars=150)
        chunks = plan_chunks([body_paragraph(sentence_of(90)), body_paragraph(sentence_of(90))], opts)
        assert [chunk.pause_after_ms for chunk in chunks] == [opts.paragraph_gap_ms, 0]

    def test_token_budget_and_duration(self):
        paragraphs = [body_paragraph(sentence_of(n)) for n in (50, 300, 420, 120, 590)]
        opts = PlanOptions()
        for chunk in plan_chunks(paragraphs, opts):
            expected = math.ceil(chunk.words / opts.words_per_second * 12 * 1.6) + 48
            assert chunk.max_new_tokens == max(96, min(4096, expected))
            assert chunk.est_seconds == round(chunk.words / opts.words_per_second, 2)
            assert chunk.words == len(chunk.text.split())

    def test_max_new_tokens_clamps(self):
        assert max_new_tokens_for_words(60) == 492
        assert max_new_tokens_for_words(0) == 96
        assert max_new_tokens_for_words(5000) == 4096

    def test_indices_are_sequential(self):
        chunks = plan_chunks([body_paragraph(sentence_of(200)) for _ in range(9)])
        assert [chunk.index for chunk in chunks] == list(range(len(chunks)))

    def test_plan_options_from_settings(self):
        opts = PlanOptions.from_settings({"target_chars": 300, "min_chars": None, "stutter_style": "drop"})
        assert (opts.target_chars, opts.min_chars) == (300, 150)


class TestDocxParagraphs:
    def test_runs_tabs_breaks_tables_and_revisions(self):
        body = (
            para_xml("Hello & welcome.")
            + "<w:p><w:r><w:t>Hel</w:t></w:r><w:r><w:t>lo world</w:t></w:r></w:p>"
            + "<w:p><w:r><w:t>A</w:t><w:tab/><w:t>B</w:t><w:br/><w:t>C</w:t></w:r></w:p>"
            + "<w:p><w:r><w:t>Kept</w:t></w:r><w:del><w:r><w:delText>Deleted</w:delText></w:r></w:del>"
            + "<w:r><w:instrText>PAGE</w:instrText></w:r></w:p>"
            + '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr><w:r><w:t>Indented</w:t></w:r></w:p>'
            + "<w:p></w:p><w:p><w:r><w:t>   </w:t></w:r></w:p>"
            + "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Cell text</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
            + "<w:p><w:r><w:t>Anchor</w:t></w:r><w:r><mc:AlternateContent><mc:Choice Requires=\"wps\">"
            + "<w:drawing><wps:txbx><w:txbxContent><w:p><w:r><w:t>Boxed</w:t></w:r></w:p></w:txbxContent>"
            + "</wps:txbx></w:drawing></mc:Choice><mc:Fallback><w:pict><w:txbxContent><w:p><w:r><w:t>Boxed</w:t>"
            + "</w:r></w:p></w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r></w:p>"
            + "<w:sectPr/>"
        )
        assert docx_paragraphs(make_docx(body)) == [
            "Hello & welcome.",
            "Hello world",
            "A B C",
            "Kept",
            "Indented",
            "Cell text",
            "Anchor",
            "Boxed",
        ]

    def test_main_part_found_through_content_types(self):
        assert docx_paragraphs(make_docx(para_xml("Moved."), part="word/document2.xml")) == ["Moved."]

    @pytest.mark.parametrize(
        "data",
        [b"not a zip at all", make_zip({"other.xml": b"<x/>"}), make_zip({"word/document.xml": b"<broken"})],
    )
    def test_invalid_docx(self, data):
        with pytest.raises(ValueError, match=r"docx|Word document|document XML"):
            docx_paragraphs(data)


class TestReadScriptZip:
    def sample_zip(self) -> bytes:
        return make_zip(
            {
                "revised/": None,
                "revised/Learning Curves Expand/": None,
                "revised/Learning Curves Expand/learning_curves_voiceover.docx": docx_with(
                    "Learning Curves in Budgeting.", "", "Welcome, everyone!"
                ),
                "revised/Chapter 10 Expand/ten.docx": docx_with("Ten."),
                "revised/Chapter 2/two.docx": docx_with("Two."),
                "revised/Chapter 2/~$two.docx": b"lock file garbage",
                "revised/Porter's Five Forces & Analysis Expand/Humanized Porter Voiceover.docx": docx_with("Porter."),
                "revised/Multi/b 10.docx": docx_with("Second part."),
                "revised/Multi/b 2.docx": docx_with("First part."),
                "revised/.DS_Store": b"junk",
                "revised/notes.txt": b"notes",
                "__MACOSX/revised/Chapter 2/._two.docx": b"resource fork",
            }
        )

    def test_grouping_titles_and_order(self):
        chapters, warnings = read_script_zip(self.sample_zip())
        assert [c.title for c in chapters] == [
            "Chapter 2",
            "Chapter 10",
            "Learning Curves",
            "Multi",
            "Porter's Five Forces & Analysis",
        ]
        learning = chapters[2]
        assert learning.key == learning.folder == "Learning Curves Expand"
        assert learning.docx_names == ["revised/Learning Curves Expand/learning_curves_voiceover.docx"]
        assert learning.paragraphs == ["Learning Curves in Budgeting.", "Welcome, everyone!"]
        assert learning.warnings == []
        assert chapters[0].paragraphs == ["Two."]
        assert len(warnings) == 1
        assert "notes.txt" in warnings[0]

    def test_multiple_docx_concatenated_in_natural_order(self):
        chapters, _ = read_script_zip(self.sample_zip())
        multi = chapters[3]
        assert multi.paragraphs == ["First part.", "Second part."]
        assert multi.docx_names == ["revised/Multi/b 2.docx", "revised/Multi/b 10.docx"]
        assert len(multi.warnings) == 1

    def test_path_bytes_and_file_object(self, tmp_path):
        data = self.sample_zip()
        path = tmp_path / "scripts.zip"
        path.write_bytes(data)
        expected = read_script_zip(data)
        assert read_script_zip(path) == expected
        assert read_script_zip(str(path)) == expected
        assert read_script_zip(io.BytesIO(data)) == expected

    def test_root_docx_is_its_own_chapter(self):
        chapters, _ = read_script_zip(
            make_zip({"Intro Expand.docx": docx_with("Intro."), "Chapter 1/a.docx": docx_with("One.")})
        )
        assert [(c.key, c.title, c.folder) for c in chapters] == [
            ("Chapter 1", "Chapter 1", "Chapter 1"),
            ("Intro Expand", "Intro", ""),
        ]

    def test_docx_inside_wrapper_is_a_root_chapter(self):
        chapters, _ = read_script_zip(
            make_zip({"revised/Intro.docx": docx_with("Intro."), "revised/Ch 1/a.docx": docx_with("One.")})
        )
        assert [(c.key, c.title, c.folder) for c in chapters] == [("Ch 1", "Ch 1", "Ch 1"), ("Intro", "Intro", "")]

    @pytest.mark.parametrize("names", [["Chapter 1.docx", "Chapter 1/a.docx"], ["Chapter 1/a.docx", "Chapter 1.docx"]])
    def test_root_docx_never_merges_with_same_named_folder(self, names):
        chapters, _ = read_script_zip(make_zip({name: docx_with(name) for name in names}))
        assert [(c.key, c.folder, c.docx_names) for c in chapters] == [
            ("Chapter 1", "Chapter 1", ["Chapter 1/a.docx"]),
            ("Chapter 1 (2)", "", ["Chapter 1.docx"]),
        ]

    def test_single_chapter_folder_is_not_stripped(self):
        chapters, _ = read_script_zip(make_zip({"Chapter A/x.docx": docx_with("Text.")}))
        assert [(c.key, c.title) for c in chapters] == [("Chapter A", "Chapter A")]

    def test_unsafe_and_broken_entries_are_skipped(self):
        chapters, warnings = read_script_zip(
            make_zip(
                {
                    "../evil/x.docx": docx_with("Evil."),
                    "book/Good/a.docx": docx_with("Good."),
                    "book/Bad/a.docx": b"not a docx",
                }
            )
        )
        assert [c.title for c in chapters] == ["Good"]
        assert any("unsafe" in w for w in warnings)
        assert any("book/Bad/a.docx" in w for w in warnings)

    @pytest.mark.parametrize(
        "data",
        [b"definitely not a zip", make_zip({"readme.txt": b"hi"}), make_zip({"a/x.docx": docx_with("")})],
    )
    def test_unusable_zip_raises(self, data):
        with pytest.raises(ValueError, match=r"zip|\.docx"):
            read_script_zip(data)

    def test_entry_cap(self):
        entries: dict[str, bytes | None] = {f"f{i}.txt": b"" for i in range(script_text.MAX_ZIP_ENTRIES + 1)}
        with pytest.raises(ValueError, match="entries"):
            read_script_zip(make_zip(entries))

    def test_size_caps(self, monkeypatch):
        data = make_zip({"Ch/a.docx": docx_with("Some text that is long enough." * 20)})
        monkeypatch.setattr(script_text, "MAX_DOCX_BYTES", 100)
        with pytest.raises(ValueError, match="limit per script"):
            read_script_zip(data)
        monkeypatch.setattr(script_text, "MAX_ZIP_UNCOMPRESSED_BYTES", 100)
        with pytest.raises(ValueError, match="expands"):
            read_script_zip(data)


class TestFindStutters:
    @pytest.mark.parametrize(
        "text",
        ["We must ev... evaluate it.", "We must ev, evaluate it.", "We must ev-evaluate it.", "We must ev...evaluate it."],
    )
    def test_every_rendered_style(self, text):
        [stutter] = script_text.find_stutters(text)
        assert (stutter.fragment, stutter.word) == ("ev", "evaluate")
        assert text[stutter.char_start :].startswith("ev")
        assert text[stutter.word_start :].startswith("evaluate")

    def test_case_insensitive_and_in_order(self):
        text = "Ima... Imagine this. Then con, consider that and e... e... evaluate."
        found = script_text.find_stutters(text)
        assert [(s.fragment, s.word) for s in found] == [("Ima", "Imagine"), ("con", "consider"), ("e", "evaluate")]
        assert [s.char_start for s in found] == sorted(s.char_start for s in found)

    def test_not_stutters(self):
        text = "No, not that. So, sometimes we re-read the co-op notes. Well, welcome to a T-test. Ev... ev."
        assert script_text.find_stutters(text) == []

    def test_sanitized_ellipsis_output_round_trips(self):
        result = sanitize_paragraphs(["Let's ev-evaluate and Ima-Imagine."], SanitizeOptions(stutter_style="ellipsis"))
        assert [(s.fragment, s.word) for s in script_text.find_stutters(result.clean_text)] == [
            ("ev", "evaluate"),
            ("Ima", "Imagine"),
        ]


class TestWordErrorRate:
    def test_digits_and_symbols_match_spelled_words(self):
        script = "We ev... evaluate two hundred and fifty six units at eighty percent. It costs forty dollars."
        whisper = "We evaluate 256 units at 80%. It costs $40."
        assert script_text.normalise_for_wer(script) == script_text.normalise_for_wer(whisper)
        assert script_text.word_error_rate(script, whisper) == 0.0

    def test_whisper_fragment_renderings_are_ignored(self):
        script = "Ima... Imagine the budget."
        assert script_text.word_error_rate(script, "IMA. Imagine the budget.") == 0.0
        assert script_text.word_error_rate(script, "Ima, imagine the budget!") == 0.0

    def test_counts_substitutions_insertions_deletions(self):
        script = "one two three four five six seven eight nine ten"
        assert script_text.word_error_rate(script, "one two three four five six seven eight nine ten") == 0.0
        assert script_text.word_error_rate(script, "one two tree four five six seven eight nine ten") == pytest.approx(0.1)
        assert script_text.word_error_rate(script, "one two three four five six seven eight nine") == pytest.approx(0.1)
        assert script_text.word_error_rate(script, "one two three four five six seven eight nine ten eleven") == (
            pytest.approx(0.1)
        )

    def test_empty_reference(self):
        assert script_text.word_error_rate("", "") == 0.0
        assert script_text.word_error_rate("...", "hello") == 1.0

    def test_case_and_punctuation_ignored(self):
        assert script_text.normalise_for_wer("Here's the TRAP: don't fall in!") == [
            "here's",
            "the",
            "trap",
            "don't",
            "fall",
            "in",
        ]


class TestPlanTemperatures:
    NEUTRAL = "This sentence describes the plan in plain words without any special features at all."

    def test_neutral_chunks_get_base(self):
        choices = script_text.plan_temperatures([self.NEUTRAL] * 3)
        assert [c.value for c in choices] == [0.9, 0.9, 0.9]
        assert [c.note for c in choices] == ["neutral"] * 3

    def test_feature_weights(self):
        features = dict(script_text._chunk_features("Why? Really? Truly? Wow!", "body"))
        assert features["questions"] == pytest.approx(script_text.TEMP_QUESTION_CAP)
        assert features["exclamations"] == pytest.approx(script_text.TEMP_EXCLAMATION_STEP)
        cues = dict(script_text._chunk_features("Imagine this. Remember that. Notice it. Here's why. Let's go.", "body"))
        assert cues["emphatic"] == pytest.approx(script_text.TEMP_CUE_CAP)
        assert dict(script_text._chunk_features(self.NEUTRAL, "heading")) == {
            "section opener": script_text.TEMP_HEADING_BONUS
        }
        calc = dict(script_text._chunk_features("Two hundred and fifty six dollars times three percent.", "body"))
        assert calc["calc-heavy"] == script_text.TEMP_NUMBER_DENSITY_STEPS[0][1]
        enumeration = dict(script_text._chunk_features("First, plan. Second, act. Finally, review it all.", "body"))
        assert enumeration["enumeration"] == script_text.TEMP_ENUMERATION_DELTA

    def test_number_density_levels(self):
        def delta(numbers: int, words: int) -> float:
            text = " ".join(["one"] * numbers + ["word"] * (words - numbers))
            return sum(d for _, d in script_text._chunk_features(text, "body"))

        (high, d_high), (mid, d_mid), (low, d_low) = script_text.TEMP_NUMBER_DENSITY_STEPS
        assert delta(0, 100) == 0
        assert delta(int(low * 100), 100) == d_low
        assert delta(int(mid * 100), 100) == d_mid
        assert delta(int(high * 100), 100) == d_high

    def test_lone_prose_number_words_do_not_count(self):
        prose = "The one that works is the one we keep. Half the team agreed, and one more time we tried it."
        assert script_text._numeric_token_count(script_text._TEMP_WORD_RE.findall(prose)) == 0
        calc = "Four units multiplied by sixty four gives two hundred and fifty six hours."
        # "Four" (lone, unambiguous) + "sixty four" + "two hundred" + "fifty six"
        assert script_text._numeric_token_count(script_text._TEMP_WORD_RE.findall(calc)) == 7

    def test_smoothing_with_neighbours(self):
        lively = "Why? Why not?"  # questions +0.07
        choices = script_text.plan_temperatures([self.NEUTRAL, lively, self.NEUTRAL])
        # own 0.07 -> middle 0.6*0.07 = 0.042; neighbours 0.2*0.07 = 0.014.
        assert [c.value for c in choices] == [0.91, 0.94, 0.91]
        assert choices[1].note == "questions +0.07"
        assert choices[0].note.startswith("neutral, neighbours +0.014")

    def test_edges_count_missing_neighbour_as_self(self):
        choices = script_text.plan_temperatures(["Why? Why not?"])
        assert choices[0].value == 0.97

    def test_clamp_and_expressiveness(self):
        calc = "Two hundred and fifty six dollars times three percent."
        texts = [calc, calc, calc]
        opts = script_text.TemperatureOptions(expressiveness=2.0, t_min=0.85)
        assert [c.value for c in script_text.plan_temperatures(texts, None, opts)] == [0.85] * 3
        flat = script_text.TemperatureOptions(expressiveness=0.0)
        mixed = ["Why? Why not!", calc, self.NEUTRAL, "Imagine this!"]
        assert [c.value for c in script_text.plan_temperatures(mixed, None, flat)] == [0.9] * 4
        high = script_text.TemperatureOptions(base=1.2, t_max=1.05)
        assert script_text.plan_temperatures([self.NEUTRAL], None, high)[0].value == 1.05

    def test_options_from_settings(self):
        opts = script_text.TemperatureOptions.from_settings(
            {"temperature_base": 0.8, "expressiveness": 1.5, "temperature_min": 0.6, "temperature_max": None, "x": 1}
        )
        assert (opts.base, opts.expressiveness, opts.t_min, opts.t_max) == (0.8, 1.5, 0.6, 1.05)

    def test_kinds_must_match(self):
        with pytest.raises(ValueError):
            script_text.plan_temperatures(["a", "b"], ["body"])


class TestCli:
    def test_writes_clean_text_and_plans(self, tmp_path):
        zip_path = tmp_path / "scripts.zip"
        zip_path.write_bytes(
            make_zip(
                {
                    "course/Learning Curves Expand/a.docx": docx_with(
                        "Learning Curves in Budgeting.",
                        "Welcome, everyone!",
                        "Learning Curves What You Will Learn. Before we begin, let's ev-evaluate.",
                    ),
                    "course/Other Topic/b.docx": docx_with("Other Topic.", "Body text here."),
                }
            )
        )
        out = tmp_path / "out"
        assert script_text.main([str(zip_path), "--out", str(out), "--lexicon", "CMA=C M A"]) == 0
        text = (out / "01-learning-curves.txt").read_text(encoding="utf-8")
        assert "let's evaluate." in text
        plan = json.loads((out / "01-learning-curves.json").read_text(encoding="utf-8"))
        assert plan["chunk_plan"][0]["kind"] == "heading"
        assert plan["chunk_plan"][-1]["boundary"] == "end"
        assert all(0.72 <= chunk["temperature"] <= 1.05 and chunk["temperature_note"] for chunk in plan["chunk_plan"])
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert [c["title"] for c in summary["chapters"]] == ["Learning Curves", "Other Topic"]

    def test_bad_zip_returns_error(self, tmp_path):
        bad = tmp_path / "bad.zip"
        bad.write_bytes(b"nope")
        assert script_text.main([str(bad)]) == 1


@pytest.mark.skipif(not SAMPLE_ZIP.exists(), reason="set VOICEBOX_SAMPLE_SCRIPT_ZIP to a script zip to run")
def test_sample_script_zip():
    chapters, _ = read_script_zip(SAMPLE_ZIP)
    assert len(chapters) == 12
    assert not any(c.title.endswith("Expand") for c in chapters)
    opts = PlanOptions()
    for chapter in chapters:
        result = sanitize_paragraphs(chapter.paragraphs, SanitizeOptions(stutter_style="drop"))
        assert not re.search(r"[A-Za-z]-[A-Za-z]", result.clean_text), chapter.title
        assert all(ch.isalnum() or ch in WHITELIST_EXTRA for ch in result.clean_text), chapter.title
        assert sum(1 for p in result.paragraphs for s in p.sentences if s.is_heading) >= 10
        assert structure(parse_clean_text(result.clean_text)) == structure(result.paragraphs)
        chunks = plan_chunks(result.paragraphs, opts)
        assert chunks
        assert all(chunk.chars <= opts.max_chars for chunk in chunks), chapter.title
        assert chunks[0].kind == "heading"
        assert chunks[-1].pause_after_ms == 0
