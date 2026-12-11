"""Tests for ``to_speakable``: markdown in, speakable plain text out.

Agents send markdown through the speak surfaces; engines would otherwise read
the markup aloud. The rules are documented in ``backend/utils/speakable.py``.
"""

import pytest

from backend.utils.speakable import to_speakable


@pytest.mark.parametrize(
    "text",
    [
        "Hello there.",
        "It's a nice day, isn't it?",
        "2*3 is six and 2 * 3 is also six.",
        "Rename my_var_name to snake_case_value.",
        "A lone * asterisk and a lone _ underscore.",
        "Price: $5 (or 5 euros) - roughly.",
        "x <y and z> w, also a < b > c.",
        "C:\\Users\\jamie and a backslash \\ alone.",
        "#hashtag is not a heading.",
        "AT&T and R&D stay as they are.",
        "Line one.\nLine two.\n\nNew paragraph.",
        "email me at jamie@example.com",
        "Ellipsis at the end…",
        "日本語のテキストです。",
    ],
)
def test_plain_text_passes_through_unchanged(text):
    assert to_speakable(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  leading and trailing  ", "leading and trailing"),
        ("too    many\tspaces", "too many spaces"),
        ("crlf\r\nline", "crlf\nline"),
        ("a\n\n\n\nb", "a\n\nb"),
        ("   indented line", "indented line"),
    ],
)
def test_whitespace_normalisation(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("This is **bold**.", "This is bold."),
        ("This is __bold__.", "This is bold."),
        ("This is *italic*.", "This is italic."),
        ("This is _italic_.", "This is italic."),
        ("This is ***both***.", "This is both."),
        ("This is ___both___.", "This is both."),
        ("This is ~~gone~~ here.", "This is gone here."),
        ("**Bold with *nested* italic**", "Bold with nested italic"),
        ("(**parenthesised**)", "(parenthesised)"),
        ("**two words** and *three more words*", "two words and three more words"),
        ("snake_case and *emphasis*", "snake_case and emphasis"),
        ("2*3*4 stays", "2*3*4 stays"),
        ("** not bold **", "** not bold **"),
    ],
)
def test_emphasis(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Run `npm install` now.", "Run npm install now."),
        ("Use ``a ` b`` here.", "Use a ` b here."),
        ("Keep `**kwargs` and `my_var`.", "Keep **kwargs and my_var."),
        ("Path `https://example.com/x` stays literal.", "Path https://example.com/x stays literal."),
    ],
)
def test_inline_code_keeps_text(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("See [the docs](https://example.com/docs).", "See the docs."),
        ('See [the docs](https://example.com "Title").', "See the docs."),
        ("See [the docs][1].\n\n[1]: https://example.com/docs", "See the docs."),
        ("![A cat](cat.png) sat.", "A cat sat."),
        ("Logo: ![](logo.png) done.", "Logo: done."),
        ("[![badge](b.svg)](https://ci.example.com)", "badge"),
        ("Visit https://www.example.com/path?q=1 today.", "Visit example.com today."),
        ("Visit https://example.com.", "Visit example.com."),
        ("(see https://docs.example.org/a/b)", "(see docs.example.org)"),
        ("Go to <https://example.com/x>.", "Go to example.com."),
        ("Port https://localhost:17493/docs", "Port localhost"),
    ],
)
def test_links_images_and_urls(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# Title", "Title."),
        ("## Title ##", "Title."),
        ("### Already punctuated?", "Already punctuated?"),
        ("#### Steps:", "Steps:"),
        ("# **Bold** heading", "Bold heading."),
        ("Title\n=====\nBody", "Title.\nBody"),
        ("Title\n-----\nBody", "Title.\nBody"),
        ("#", ""),
    ],
)
def test_headings(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("- one\n- two\n- three", "one.\ntwo.\nthree."),
        ("* one\n+ two", "one.\ntwo."),
        ("1. first\n2) second", "first.\nsecond."),
        ("- done!\n- really?", "done!\nreally?"),
        ("- [ ] todo\n- [x] done", "todo.\ndone."),
        ("  - nested item", "nested item."),
        ("- **bold** item", "bold item."),
        ("Intro:\n\n- a\n- b\n\nOutro.", "Intro:\n\na.\nb.\n\nOutro."),
    ],
)
def test_lists(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("> quoted", "quoted."),
        ("> line one\n> line two", "line one\nline two."),
        ("> > nested", "nested."),
        ("> - item", "item."),
        ("> ends.", "ends."),
    ],
)
def test_blockquotes(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Before.\n\n```python\nprint('hi')\n```\n\nAfter.", "Before.\n\nAfter."),
        ("Before.\n~~~\ncode\n~~~\nAfter.", "Before.\n\nAfter."),
        ("````\n```\nnested\n```\n````\nAfter.", "After."),
        ("Before.\n```\nunterminated code", "Before."),
        ("```\nonly code\n```", ""),
    ],
)
def test_fenced_code_blocks_are_dropped(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "| Name | Age |\n| --- | :-: |\n| Ann | 30 |\n| Bob | 41 |",
            "Name, Age.\nAnn, 30.\nBob, 41.",
        ),
        ("Name | Age\n---|---\nAnn | 30", "Name, Age.\nAnn, 30."),
        ("| **Key** | `val` |\n|---|---|\n| a | |", "Key, val.\na."),
        ("cats | dogs is a band name", "cats | dogs is a band name"),
    ],
)
def test_tables(text, expected):
    assert to_speakable(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<b>Bold</b> and <em>em</em>.", "Bold and em."),
        ("Line<br>break<br/>end", "Line break end"),
        ('<span class="x">styled</span>', "styled"),
        ("Hidden <!-- comment --> text", "Hidden text"),
        ("Before\n<!--\nhidden text\n-->\nAfter", "Before\n\nAfter"),
        ("Keep <!-- start\nhidden\nend --> this", "Keep this"),
        ("Unclosed <!-- comment\nhidden", "Unclosed"),
        ("Use `<!--` to start a comment.\nThen continue.", "Use <!-- to start a comment.\nThen continue."),
        ("Write \\<!-- literally.\nThen continue.", "Write <!-- literally.\nThen continue."),
        ("<!-- note `-->` Done.\nContinue.", "` Done.\nContinue."),
        ("Keep <!-- a\n`-->` b --> this", "Keep ` b --> this"),
        ("A <!-- x --> `<!--` B", "A <!-- B"),
        ("A <!-- x\ny --> mid <!-- z\nw --> end", "A mid end"),
        ("Fish &amp; chips &lt;3", "Fish & chips <3"),
        ("Before\n\n---\n\nAfter", "Before\n\nAfter"),
        ("Before\n***\nAfter", "Before\n\nAfter"),
        ("Literal \\*stars\\* and \\# hash", "Literal *stars* and # hash"),
    ],
)
def test_html_rules_and_escapes(text, expected):
    assert to_speakable(text) == expected


def test_realistic_agent_message():
    text = (
        "## Build finished\n\n"
        "I fixed **3 failing tests** in `backend/tests`. Details:\n\n"
        "- Updated [the config](https://github.com/org/repo/blob/main/x.yml)\n"
        "- Removed the _flaky_ retry\n\n"
        "```diff\n- old\n+ new\n```\n\n"
        "> Note: CI is green.\n\n"
        "See https://github.com/org/repo/pull/12 for more."
    )
    assert to_speakable(text) == (
        "Build finished.\n\n"
        "I fixed 3 failing tests in backend/tests. Details:\n\n"
        "Updated the config.\n"
        "Removed the flaky retry.\n\n"
        "Note: CI is green.\n\n"
        "See github.com for more."
    )


def test_is_deterministic_and_idempotent_on_its_output():
    text = "# Hi\n\n- **a**\n- b\n\n| x | y |\n|---|---|\n| 1 | 2 |"
    once = to_speakable(text)
    assert once == to_speakable(text)
    assert to_speakable(once) == once


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("`\x000\x00`", "0"),
        ("\x000\x00 plain", "0 plain"),
        ("`a` \x001\x00 `b`", "a 1 b"),
        ("x\x00y", "xy"),
    ],
)
def test_nul_characters_cannot_forge_placeholders(text, expected):
    assert to_speakable(text) == expected
