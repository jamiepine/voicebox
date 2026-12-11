"""Turn agent-written markdown into plain text a TTS engine can read aloud.

Agents routinely send ``**bold**``, headings, links, code fences and bullet
lists through the speak surfaces (POST /speak, the MCP ``voicebox_speak``
tool and the OpenAI-compatible POST /v1/audio/speech). Engines read the
markup literally, so those entry points pass their text through
:func:`to_speakable` first. POST /generate from the UI is left alone: people
typing into the editor get exactly what they typed.

The conversion is deterministic, dependency-free and deliberately
conservative: anything that is not unambiguous markdown passes through, so
plain prose is unchanged apart from whitespace normalisation.

Blocks (line based):

* Fenced code blocks (```` ``` ```` or ``~~~``, closed or running to the end
  of the text) are dropped. Indented code blocks are not recognised, so
  indented prose is kept.
* ATX headings (``# Title``) and setext headings (a line underlined with
  ``===`` or ``---``) lose their markers and end as a sentence.
* Thematic breaks (``---``, ``***``, ``___`` on their own line) are dropped.
* List items (``-``, ``*``, ``+``, ``1.``, ``1)``, plus task boxes ``[ ]`` /
  ``[x]``) lose their markers; each item ends as a sentence.
* Blockquote markers (``>``) are removed; the last line of a quote ends as a
  sentence.
* Tables are recognised only by their header separator row
  (``| --- | :-: |``): the separator is dropped and every other row becomes
  one sentence of its cells joined with commas. Pipes elsewhere are kept.
* Link reference definitions (``[id]: https://...``) are dropped.

"Ends as a sentence" means a period is appended unless the line already ends
in terminal punctuation (``. ! ? : ;`` or an ellipsis, optionally followed by
a closing quote or bracket).

Inline:

* Images ``![alt](src)`` become their alt text, or vanish when alt is empty.
* Links ``[text](url)`` and ``[text][id]`` become their text.
* Bare and autolinked URLs (``https://www.example.com/a?b``,
  ``<https://...>``) are spoken as their host without a leading ``www.``
  (``example.com``).
* Inline code loses its backticks; the code text is kept verbatim.
* Emphasis markers ``*``, ``**``, ``***``, ``_``, ``__``, ``___`` and ``~~``
  are removed only when they wrap text: the opener must not follow a word
  character and must precede a non-space; the closer mirrors that. So
  ``2*3``, ``snake_case``, ``a * b`` and a lone ``*`` are left alone.
* Backslash escapes of markdown punctuation (``\\*``, ``\\_``, ``\\#`` ...)
  become the literal character.
* HTML comments (including ones spanning lines) and tags from a fixed list
  of common element names are removed, ``<br>`` becomes a space, and
  ``x <y and z>`` survives.
  ``&amp; &lt; &gt; &quot; &#39; &nbsp;`` are decoded.

Whitespace: NUL characters are dropped, CRLF and CR become LF, runs of
spaces and tabs collapse to one space, lines are trimmed, runs of blank lines
collapse to a single blank line and the result is trimmed.
"""

from __future__ import annotations

import re

__all__ = ["to_speakable"]

_TERMINAL = ".!?:;\u2026\u3002\uff01\uff1f"
_CLOSERS = "\"')]}\u201d\u2019\u00bb"

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_ATX_RE = re.compile(r"^ {0,3}#{1,6}(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_SETEXT_RE = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
_THEMATIC_RE = re.compile(r"^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_LIST_RE = re.compile(r"^[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+(?:\[[ xX]\][ \t]+)?(.*)$")
_QUOTE_RE = re.compile(r"^ {0,3}>[ \t]?")
_REF_DEF_RE = re.compile(r"^ {0,3}\[[^\]]+\]:[ \t]*\S+.*$")
_TABLE_SEP_RE = re.compile(r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)+\|?[ \t]*$")

_CODE_SPAN_RE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|~<>])")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)\s]*(?:[ \t]+\"[^\"]*\")?\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)\s]*(?:[ \t]+\"[^\"]*\")?\)")
_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_AUTOLINK_RE = re.compile(r"<((?:https?|ftp)://[^>\s]+)>", re.IGNORECASE)
_URL_RE = re.compile(r"\b(?:https?|ftp)://([^\s/?#<>()\[\]]+)[^\s<>]*", re.IGNORECASE)
_URL_TRAILING = ".,;:!?\"')]}"
_HTML_TAGS = (
    "a|abbr|audio|b|big|blockquote|body|br|caption|center|cite|code|col|colgroup|dd|del|details|"
    "div|dl|dt|em|figcaption|figure|font|footer|h[1-6]|head|header|hr|html|i|img|ins|kbd|li|mark|"
    "nav|ol|p|picture|pre|q|s|samp|section|small|source|span|strike|strong|sub|summary|sup|table|"
    "tbody|td|tfoot|th|thead|tr|tt|u|ul|var|video|wbr"
)
_HTML_TAG_RE = re.compile(rf"</?(?:{_HTML_TAGS})(?:\s[^<>]*)?/?>", re.IGNORECASE)
_HTML_BREAK_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&nbsp;": " "}
_ENTITY_RE = re.compile("|".join(re.escape(e) for e in _ENTITIES))

_BEFORE = r"(?<![\w*~])"
_AFTER = r"(?![\w*~])"
_EMPHASIS_RES = [
    re.compile(_BEFORE + r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*" + _AFTER),
    re.compile(_BEFORE + r"___(?=\S)(.+?)(?<=\S)___" + _AFTER),
    re.compile(_BEFORE + r"\*\*(?=\S)(.+?)(?<=\S)\*\*" + _AFTER),
    re.compile(_BEFORE + r"__(?=\S)(.+?)(?<=\S)__" + _AFTER),
    re.compile(_BEFORE + r"~~(?=\S)(.+?)(?<=\S)~~" + _AFTER),
    re.compile(_BEFORE + r"\*(?=[^\s*])(.+?)(?<=[^\s*])\*" + _AFTER),
    re.compile(_BEFORE + r"_(?=[^\s_])(.+?)(?<=[^\s_])_" + _AFTER),
]

_PLACEHOLDER_RE = re.compile("\x00(\\d+)\x00")


def _sentence(line: str) -> str:
    """End ``line`` as a sentence unless it already carries terminal punctuation."""
    line = line.rstrip()
    if not line or line.rstrip(_CLOSERS)[-1:] in _TERMINAL:
        return line
    return line + "."


def _host(url: str) -> tuple[str, str]:
    """Return ``(host, trailing punctuation)`` for a URL: the spoken form."""
    stripped = url.rstrip(_URL_TRAILING)
    trailing = url[len(stripped) :]
    match = _URL_RE.match(stripped)
    host = match.group(1).rsplit("@", 1)[-1].split(":", 1)[0] if match else stripped
    if host.lower().startswith("www."):
        host = host[4:]
    return host.rstrip("."), trailing


def _inline(text: str) -> str:
    protected: list[str] = []

    def protect(value: str) -> str:
        protected.append(value)
        return f"\x00{len(protected) - 1}\x00"

    def bare_url(match: re.Match) -> str:
        host, trailing = _host(match.group(0))
        return protect(host) + trailing

    text = _strip_comments(text)[0]
    text = _CODE_SPAN_RE.sub(lambda m: protect(m.group(2).strip() or m.group(2)), text)
    text = _ESCAPE_RE.sub(lambda m: protect(m.group(1)), text)
    text = _AUTOLINK_RE.sub(lambda m: protect(_host(m.group(1))[0]), text)
    text = _IMAGE_RE.sub(lambda m: m.group(1), text)
    text = _LINK_RE.sub(lambda m: m.group(1), text)
    text = _REF_LINK_RE.sub(lambda m: m.group(1), text)
    text = _URL_RE.sub(bare_url, text)
    text = _HTML_BREAK_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub("", text)

    changed = True
    while changed:
        changed = False
        for pattern in _EMPHASIS_RES:
            text, count = pattern.subn(r"\1", text)
            changed = changed or bool(count)

    text = _ENTITY_RE.sub(lambda m: _ENTITIES[m.group(0)], text)
    # A protected value can only embed placeholders minted before it, so one
    # in-order pass expands every value and a single substitution restores
    # the text. NULs are stripped from the input, so callers cannot forge one.
    resolved: list[str] = []

    def restore(match: re.Match) -> str:
        index = int(match.group(1))
        return resolved[index] if index < len(resolved) else ""

    for value in protected:
        resolved.append(_PLACEHOLDER_RE.sub(restore, value))
    return _PLACEHOLDER_RE.sub(restore, text)


def _is_table_row(line: str) -> bool:
    return "|" in line and line.strip() != "|"


def _table_row(line: str) -> str:
    cells = line.strip()
    if cells.startswith("|"):
        cells = cells[1:]
    if cells.endswith("|") and not cells.endswith("\\|"):
        cells = cells[:-1]
    parts = [_inline(c.strip()) for c in re.split(r"(?<!\\)\|", cells)]
    return _sentence(", ".join(p for p in parts if p))


def _closing_fence(marker: str) -> re.Pattern:
    return re.compile(rf"^ {{0,3}}{re.escape(marker[0])}{{{len(marker)},}}[ \t]*$")


def _strip_comments(line: str) -> tuple[str, bool]:
    """Remove HTML comments from ``line``, scanning left to right.

    Inline code and backslash escapes are literal, so a ``<!--`` inside them
    opens nothing; inside a comment, backticks are ordinary characters.
    Returns the text with closed comments removed and cut at an unclosed
    opener, plus whether a comment is left open at the end of the line.
    """
    out: list[str] = []
    i, n = 0, len(line)
    while i < n:
        if line[i] == "\\" and i + 1 < n:
            out.append(line[i : i + 2])
            i += 2
        elif line[i] == "`":
            span = _CODE_SPAN_RE.match(line, i)
            run = span.group(0) if span else re.match(r"`+", line[i:]).group(0)
            out.append(run)
            i += len(run)
        elif line.startswith("<!--", i):
            close = line.find("-->", i + 4)
            if close == -1:
                return "".join(out), True
            i = close + 3
        else:
            out.append(line[i])
            i += 1
    return "".join(out), False


def _blocks(lines: list[str]) -> list[str]:
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]

        fence = _FENCE_RE.match(line)
        if fence:
            closing = _closing_fence(fence.group(1))
            i += 1
            while i < n and not closing.match(lines[i]):
                i += 1
            i += 1
            out.append("")
            continue

        visible, comment_open = _strip_comments(line)
        if comment_open:
            while comment_open:
                i += 1
                while i < n and "-->" not in lines[i]:
                    i += 1
                if i >= n:
                    break
                rest, comment_open = _strip_comments(lines[i][lines[i].index("-->") + 3 :])
                visible = f"{visible} {rest}"
            out.append(_inline(visible))
            i += 1
            continue

        if _is_table_row(line) and i + 1 < n and "|" in lines[i + 1] and _TABLE_SEP_RE.match(lines[i + 1]):
            out.append(_table_row(line))
            i += 2
            while i < n and lines[i].strip() and _is_table_row(lines[i]):
                if not _TABLE_SEP_RE.match(lines[i]):
                    out.append(_table_row(lines[i]))
                i += 1
            continue

        if _QUOTE_RE.match(line):
            quoted: list[str] = []
            while i < n and _QUOTE_RE.match(lines[i]):
                inner = lines[i]
                while _QUOTE_RE.match(inner):
                    inner = _QUOTE_RE.sub("", inner, count=1)
                quoted.append(inner)
                i += 1
            converted = _blocks(quoted)
            for j in range(len(converted) - 1, -1, -1):
                if converted[j].strip():
                    converted[j] = _sentence(converted[j])
                    break
            out.extend(converted)
            continue

        atx = _ATX_RE.match(line)
        if atx:
            out.append(_sentence(_inline(atx.group(1) or "")))
            i += 1
            continue

        if _SETEXT_RE.match(line) and i > 0 and lines[i - 1].strip() and out and out[-1].strip():
            out[-1] = _sentence(out[-1])
            i += 1
            continue

        if _THEMATIC_RE.match(line) or _REF_DEF_RE.match(line):
            out.append("")
            i += 1
            continue

        item = _LIST_RE.match(line)
        if item:
            out.append(_sentence(_inline(item.group(1))))
            i += 1
            continue

        out.append(_inline(line))
        i += 1
    return out


def to_speakable(text: str) -> str:
    """Convert markdown in ``text`` to plain speakable text (rules in the module docstring)."""
    lines = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    result: list[str] = []
    for line in _blocks(lines):
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if line or (result and result[-1]):
            result.append(line)
    return "\n".join(result).strip()
