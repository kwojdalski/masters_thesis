"""Guard against hardcoded chapter/section/algorithm/appendix references drifting.

Quarto's crossref system (`@sec-...`, `@tbl-...`, `@fig-...`, `@alg-...`)
already validates itself at build time: an unresolved label renders as a
literal `?@sec-foo` rather than silently pointing at the wrong thing. That
guarantee only covers references written in crossref syntax.

A hardcoded reference -- the literal words "Section 5.1" or "Algorithm 0"
typed into a sentence -- is invisible to that mechanism. It looks identical
to ordinary prose, so nothing in the toolchain notices when a later edit
changes the heading structure underneath it and the sentence starts pointing
at the wrong content. Two confirmed instances reached the document this way:
six "Section 5.1"/"Section 5.2" references drifted two sections early when
05-00-implementation.qmd grew two `##` sections ahead of 05-01, and six
"Algorithm 0" references survived a format-unification commit that removed
the (already inconsistent) hardcoded HTML label they were copied from.

This module builds the document's true chapter/section numbering and
algorithm count by walking the same include order Quarto renders, then checks
every hardcoded reference against it. It cannot verify that a reference which
resolves to an *existing* number also points at the *right* content -- that
still needs a human or `thesis-crossref-auditor` -- but it turns "the number
doesn't exist at all" and "a new hardcoded reference was added instead of a
crossref" into a build-time failure instead of a silent drift.

"Chapter N" references (Roman numerals) were originally hardcoded prose --
`\\thesection` bakes the literal word "CHAPTER" into the chapter number, and
Quarto's crossref system independently, unconditionally prepends its own
"Section" prefix to a plain `@sec-...` reference, so a naive conversion
collided and rendered "see Section CHAPTER I for background". That is fixed:
`crossref: chapters: true` in masters-thesis.qmd's front matter, combined
with `pracamgrwne.cls` stripping "CHAPTER" out of `\\thesection` and
reinjecting it only in `\\titleformat` and the TOC's `\\numberline` (gated by
`\\ifpmwne@inbody`, which flips false at `\\appendix`), lets Quarto resolve
`@sec-ch-...` labels through its native chapter-prefix path instead. All
prose "Chapter N" references are now `@sec-ch-...` crossrefs. The check
below still walks any *remaining* literal "Chapter N" text and treats it as
a violation -- not because it can't be converted, but as a backstop against
someone typing a hardcoded chapter number again instead of using the
crossref, the same regression class the Section/Algorithm/Appendix checks
already guard.

`find_orphaned_equations` answers a related but different question: which
`{#eq-...}`-labelled equations are never cited via `@eq-...` anywhere. This is
deliberately NOT wired into `find_violations`/the CI gate, and it is not a
"the number is wrong" bug the way the checks above are. Most equations in a
thesis are displayed once, exactly where they are defined and discussed, and
have no reason for anything elsewhere to point back to them -- an uncited
equation is normal, not broken. What the list is actually useful for is the
same thing `thesis-condenser` sessions already used it for by hand: a
zero-citation equation is a candidate for "does this need its own display
treatment, or is it restating something already shown" (this is exactly how
`eq-tw-mean`/`eq-tw-var` and `eq-microprice-ch2` were identified and cut --
see docs/masters_thesis/length_reduction_plan.md items 8-9). Treat the output
as an editorial list, not a pass/fail signal.
"""

from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

_SRC = Path(__file__).resolve().parent
_MASTERS = _SRC / "masters-thesis.qmd"

_INCLUDE_RE = re.compile(r"\{\{<\s*include\s+\./(\S+?\.qmd)\s*>\}\}")
_FENCE_RE = re.compile(r"```([^\n]*)\n(.*?)```", re.S)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
# `[ \t]*`, not `\s*`: the latter crosses newlines and would eat the blank
# lines in front of a comment, shifting every later reported line (#1801).
_LATEX_COMMENT_LINE_RE = re.compile(r"(?m)^[ \t]*%.*$")
_FENCE_OPTION_LINE_RE = re.compile(r"(?m)^#\|.*$")
# Cell options whose value Quarto prints into the document as a caption.
_CAPTION_OPTION_RE = re.compile(r"#\|\s*(?:tbl|fig)-(?:cap|subcap)\s*:")
_STRING_BODY_RE = re.compile(r"[a-zA-Z]*(\"\"\"|\'\'\'|\"|\')(.*)\1", re.S)

# Body chapters render as Arabic numbers in prose ("Section 5.2") even though
# the chapter heading itself displays as a Roman numeral ("CHAPTER V.") -- the
# two numbering schemes are independent, so this module only needs the plain
# chapter ordinal.
# Levels 1-4 are numbered: masters-thesis.qmd renders fourth-level headings
# (e.g. 4.5.1.1) with numbers, so they must be in the map too (#1563).
# Group 3 is the attribute block's contents ("#sec-foo .unnumbered"), kept
# so unnumbered headings can be skipped and stay out of the stored title.
_HEADING_RE = re.compile(r"(?m)^(#{1,4})\s+(.+?)\s*(?:\{([^{}]*)\})?\s*$")


def _is_unnumbered(match: re.Match[str]) -> bool:
    """True if a `_HEADING_RE` match carries `.unnumbered` or `-` in its attributes.

    Quarto leaves such headings unnumbered and does not advance the section
    counters for them, so counting them would shift every later number (#1564).
    """
    attrs = (match.group(3) or "").split()
    return ".unnumbered" in attrs or "-" in attrs


_APPENDIX_MARKER = "99-appendix.qmd"
_BODY_END_MARKERS = {
    "98-bibliography.qmd",
    "99-glossary.qmd",
    "99-appendix.qmd",
    "99-audit-log.qmd",
}


def _python_rendered_text(body: str) -> str:
    """Blank a Python cell except the text it prints into the document.

    Caption options (`#| tbl-cap:`, `#| fig-cap:`) and string literals --
    `table_note(note=...)`, `fig_cap=`, `missing_data_notice(...)` messages --
    reach the PDF verbatim, so a hardcoded "Section N.M" there drifts exactly
    like one in prose (#1802). Code and comments are still dropped. Every
    character keeps its line, so reported line numbers stay aligned.

    Parameters
    ----------
    body : str
        Source of the cell, without its fence lines.

    Returns
    -------
    str
        ``body`` with every character outside caption options and string
        contents replaced by a space (newlines kept).
    """
    lines = body.splitlines(keepends=True)
    out = [[ch if ch == "\n" else " " for ch in line] for line in lines]

    def keep(row: int, col: int, text: str) -> None:
        for ch in text:
            if ch != "\n":
                out[row][col] = ch
                col += 1
            else:
                row, col = row + 1, 0

    for row, line in enumerate(lines):
        if _CAPTION_OPTION_RE.match(line):
            keep(row, 0, line.rstrip("\n"))
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(body).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        # Unparseable cell: fall back to dropping it, as before.
        tokens = []
    for tok in tokens:
        (row, col), text = tok.start, tok.string
        if tok.type == tokenize.STRING:
            inner = _STRING_BODY_RE.fullmatch(text)
            if inner is None:
                continue
            # Skip the prefix and opening quotes, so adjacent literals that
            # continue one sentence read as contiguous prose.
            opening = text[: inner.start(2)]
            keep(row - 1, col + len(opening), inner.group(2))
        elif tok.type == getattr(tokenize, "FSTRING_MIDDLE", None):
            keep(row - 1, col, text)
    return "".join("".join(chars) for chars in out)


def _strip_fence(match: re.Match[str], keep_python_text: bool = False) -> str:
    """Drop code cells; keep pseudocode, raw LaTeX and Python-printed text scannable.

    The algorithm captions and \\REQUIRE lines that actually carry hardcoded
    "Algorithm N" references live inside ```pseudocode fences, so those fences
    cannot be discarded as code the way ```{python}/```{=latex} cells are --
    doing so would blind this checker to the exact bug class it exists to
    catch (confirmed by testing against the known pre-fix "Algorithm 0" state,
    which produced zero violations until this exception was added).
    """
    info, body = match.group(1).strip(), match.group(2)
    if info.startswith("pseudocode"):
        # The leading newline stands in for the dropped opening-fence line,
        # so reported line numbers stay aligned with the file (#1358).
        # The pseudocode body is the only LaTeX source left after fences are
        # stripped, so it is the only place a `%` line is a real comment.
        body = _LATEX_COMMENT_LINE_RE.sub("", body)
        return "\n" + _FENCE_OPTION_LINE_RE.sub("", body)
    if keep_python_text and info.startswith("{python"):
        return "\n" + _python_rendered_text(body)
    if keep_python_text and info.startswith("{=latex"):
        # Pandoc passes raw LaTeX through to the PDF, so any prose in it (a
        # hand-set table note, a raw caption) is printed text (#1908). The
        # counters still blank it, as before.
        return "\n" + _LATEX_COMMENT_LINE_RE.sub("", body)
    return "\n" * match.group(0).count("\n")


def _strip_non_prose(text: str, keep_python_text: bool = False) -> str:
    """Remove non-pseudocode fenced blocks and comments so they cannot match as prose.

    ``keep_python_text`` keeps the captions and string literals of {python}
    cells (see `_python_rendered_text`) and the non-comment lines of
    {=latex} raw blocks. Only the reference scan wants them:
    the heading, algorithm and appendix counters must not count a
    ``"\\begin{algorithm}"`` or ``"# Heading"`` that sits in a string (#1570).
    """
    text = _FENCE_RE.sub(lambda m: _strip_fence(m, keep_python_text), text)
    # A Markdown prose line starting with `%` is not a comment: Pandoc escapes
    # and prints it (hard-wrapped "50\n% of the time"), so it must be scanned.
    text = _HTML_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return text


_DIV_OPEN_RE = re.compile(r"^[ \t]*:{3,}[ \t]*(\{[^}]*\}|[^\s:][^\n]*?)[ \t]*:*[ \t]*$")
_DIV_CLOSE_RE = re.compile(r"^[ \t]*:{3,}[ \t]*$")
_FORMAT_ATTR_RE = re.compile(r"\b(when|unless)-format\s*=\s*[\"']?([\w-]+)")
_PDF_FORMATS = {"pdf", "latex"}


def _div_excludes_pdf(attrs: str) -> bool:
    """True if a fenced div's attributes keep its content out of the PDF.

    Parameters
    ----------
    attrs : str
        Text after the opening colons, e.g. ``{.content-visible when-format="html"}``.

    Returns
    -------
    bool
        Whether Quarto drops the div from PDF output.
    """
    if ".content-visible" in attrs:
        visible = True
    elif ".content-hidden" in attrs:
        visible = False
    else:
        return False
    match = _FORMAT_ATTR_RE.search(attrs)
    if match is None:
        # No format condition: the visibility applies to every format.
        return not visible
    applies_to_pdf = (match.group(2) in _PDF_FORMATS) == (match.group(1) == "when")
    return visible != applies_to_pdf


def _strip_pdf_excluded_divs(text: str) -> str:
    """Blank fenced divs that Quarto leaves out of the PDF, keeping newlines.

    The counters must follow the PDF's numbering, and a heading inside a
    ``.content-visible when-format="html"`` div does not advance it there
    (#1909). Divs nest, so a closing ``:::`` closes the innermost open div.
    Call this on text whose code fences are already stripped, so that a
    ``:::`` inside a code cell cannot open or close a div.

    Parameters
    ----------
    text : str
        Source text with code fences and comments already blanked.

    Returns
    -------
    str
        ``text`` with every line of a PDF-excluded div (fences included)
        replaced by an empty line.
    """
    excluded_stack: list[bool] = []
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        newline = "\n" if line.endswith("\n") else ""
        if _DIV_CLOSE_RE.match(line):
            excluded = excluded_stack.pop() if excluded_stack else False
        elif (opening := _DIV_OPEN_RE.match(line)) is not None:
            parent = bool(excluded_stack) and excluded_stack[-1]
            excluded = parent or _div_excludes_pdf(opening.group(1))
            excluded_stack.append(excluded)
        else:
            excluded = bool(excluded_stack) and excluded_stack[-1]
        out.append(newline if excluded else line)
    return "".join(out)


def _include_order() -> list[str]:
    text = _MASTERS.read_text()
    return _INCLUDE_RE.findall(text)


@dataclass
class HeadingMap:
    """Section number (up to four levels) -> (file, heading text) for the body."""

    sections: dict[tuple[int, ...], tuple[str, str]] = field(default_factory=dict)
    max_chapter: int = 0

    def exists(self, numbers: tuple[int, ...]) -> bool:
        return numbers in self.sections


def build_heading_map() -> HeadingMap:
    hmap = HeadingMap()
    chapter = section = subsection = subsubsection = 0
    for fname in _include_order():
        if fname in _BODY_END_MARKERS:
            break
        raw = (_SRC / fname).read_text()
        prose = _strip_pdf_excluded_divs(_strip_non_prose(raw))
        for match in _HEADING_RE.finditer(prose):
            if _is_unnumbered(match):
                continue
            level = len(match.group(1))
            title = match.group(2).strip()
            if level == 1:
                chapter += 1
                section = subsection = subsubsection = 0
                hmap.sections[(chapter,)] = (fname, title)
            elif level == 2:
                section += 1
                subsection = subsubsection = 0
                hmap.sections[(chapter, section)] = (fname, title)
            elif level == 3:
                subsection += 1
                subsubsection = 0
                hmap.sections[(chapter, section, subsection)] = (fname, title)
            elif level == 4:
                subsubsection += 1
                hmap.sections[(chapter, section, subsection, subsubsection)] = (
                    fname,
                    title,
                )
    hmap.max_chapter = chapter
    return hmap


def build_appendix_map() -> set[tuple[str | int, ...]]:
    """Return every numbered appendix heading as ``(letter, n, ...)``.

    After ``\\appendix`` the chapter counter prints as a letter, so the
    appendix's ``#`` headings are A, B, ... and its ``##`` headings A.1, A.2,
    and so on. `build_heading_map` stops at the body-end marker, so without
    this map "Appendix A.7" and "Section B.2" could not be validated (#1910).

    Returns
    -------
    set of tuple
        One key per numbered heading of levels 1-4, e.g. ``("A",)`` or
        ``("B", 2, 1)``. Empty if the appendix file does not exist.
    """
    path = _SRC / _APPENDIX_MARKER
    if not path.exists():
        return set()
    prose = _strip_pdf_excluded_divs(_strip_non_prose(path.read_text()))
    keys: set[tuple[str | int, ...]] = set()
    counters: list[int] = []
    for match in _HEADING_RE.finditer(prose):
        if _is_unnumbered(match):
            continue
        level = len(match.group(1))
        counters = counters[:level] + [0] * (level - len(counters))
        counters[level - 1] += 1
        keys.add((chr(ord("A") + counters[0] - 1), *counters[1:]))
    return keys


def count_algorithms() -> int:
    """Count `\\begin{algorithm}` floats across the document in render order.

    The pseudocode extension numbers algorithms as a single flat LaTeX float
    counter (like `table`/`figure`), not scoped per chapter, so a document-wide
    count in include order is the ground truth -- confirmed against the
    rendered PDF, which shows Algorithm 1-4 with no `\\setcounter{algorithm}`
    anywhere in the sources.

    Only rendered algorithms count: the text is stripped like every other
    counter here, so `\\begin{algorithm}` inside an HTML comment or a
    non-pseudocode code cell does not raise the accepted bound (#1570).
    """
    count = 0
    for fname in _include_order():
        raw = (_SRC / fname).read_text()
        count += _strip_non_prose(raw).count(r"\begin{algorithm}")
    return count


def count_appendix_letters() -> int:
    """Count numbered `# ` headings in 99-appendix.qmd (each becomes A, B, C, ...)."""
    raw = (_SRC / _APPENDIX_MARKER).read_text()
    prose = _strip_pdf_excluded_divs(_strip_non_prose(raw))
    return sum(
        1
        for match in _HEADING_RE.finditer(prose)
        if len(match.group(1)) == 1 and not _is_unnumbered(match)
    )


# Separator between targets of a plural reference ("Sections 6.2 to 6.4",
# "Algorithms 7 and 8", "Appendices Q, R and S"). Every listed target is
# checked; for a range only the endpoints can be, which is enough to catch a
# reference whose bound no longer exists (#1561).
_LIST_SEP = (
    r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|to|through)\s+|\s*(?:--|\u2013|-)\s*)"
)
# Take every dotted component, so "Section 1.1.1.7" is validated as a whole
# rather than as its existing prefix "1.1.1" (#1563). A bare "Section 9" is a
# chapter-level reference and is checked against the chapter entries (#1803).
# A letter-prefixed number ("Section B.2") is an appendix subsection; it
# needs at least one dotted part so that a bare capital is not taken as one
# (#1910).
_SECTION_NUM = r"(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)\b"
# Keywords match in any case ("see section 4.3", "listed in appendix B"),
# since mid-sentence references drift just like capitalized ones (#1803). The
# appendix letter and Roman numerals stay case-sensitive so that ordinary
# words ("appendix a", "chapter in") do not match.
# "subsection 1.9" has no word boundary before "section", so the optional
# "sub" prefix must be part of the keyword for it to be checked (#1907).
_SECTION_REF_RE = re.compile(
    rf"\b(?i:(?:sub)*sections?)\s+({_SECTION_NUM}(?:{_LIST_SEP}{_SECTION_NUM})*)"
)
_ALGORITHM_REF_RE = re.compile(
    r"\b(?i:algorithms?)\s+(\d+\b(?:" + _LIST_SEP + r"\d+\b)*)"
)
_APPENDIX_REF_RE = re.compile(
    r"\b(?i:appendi(?:x|ces))\s+([A-Z](?:\.\d+)*\b(?:"
    + _LIST_SEP
    + r"[A-Z](?:\.\d+)*\b)*)"
)
_SECTION_TARGET_RE = re.compile(_SECTION_NUM)
_ALGORITHM_TARGET_RE = re.compile(r"\d+")
_APPENDIX_TARGET_RE = re.compile(r"\b[A-Z](?:\.\d+)*\b")
# Chapters display as Roman numerals, but a chapter number typed in Arabic
# digits ("the Chapter 2 convention") is the same hardcoded literal (#1562).
_CHAPTER_NUM = r"(?:[IVXLCDM]+|\d+)\b"
_CHAPTER_REF_RE = re.compile(
    rf"\b(?i:chapters?)\s+({_CHAPTER_NUM})(?:\s+and\s+({_CHAPTER_NUM}))?"
)

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _roman_to_int(s: str) -> int:
    total = 0
    prev = 0
    for ch in reversed(s.upper()):
        value = _ROMAN_VALUES.get(ch)
        if value is None:
            return -1  # not a valid Roman numeral at all
        total += value if value >= prev else -value
        prev = max(prev, value)
    return total


_ROMAN_NUMERALS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
    (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]  # fmt: skip


def _int_to_roman(n: int) -> str:
    out = []
    for value, symbol in _ROMAN_NUMERALS:
        count, n = divmod(n, value)
        out.append(symbol * count)
    return "".join(out)


_EQ_LABEL_DEF_RE = re.compile(r"\{#(eq-[a-zA-Z0-9_-]+)\}")
_EQ_LABEL_REF_RE = re.compile(r"@(eq-[a-zA-Z0-9_-]+)")


def find_orphaned_equations() -> list[Violation]:
    """Every `{#eq-...}` label must be cited at least once via `@eq-...`.

    A hardcoded "Equation N"/"Eq. N" reference does not count as a citation:
    if one exists, the equation is still not protected by the crossref
    mechanism, and #776/#777 are the reason hardcoded numeric references are
    treated as their own violation elsewhere in this module, not as coverage.
    """
    defined: dict[str, tuple[str, int]] = {}
    referenced: set[str] = set()

    for fname in _include_order():
        raw = (_SRC / fname).read_text()
        prose = _strip_non_prose(raw)
        for lineno, line in enumerate(prose.splitlines(), start=1):
            for m in _EQ_LABEL_DEF_RE.finditer(line):
                defined.setdefault(m.group(1), (fname, lineno))
            for m in _EQ_LABEL_REF_RE.finditer(line):
                referenced.add(m.group(1))

    violations = []
    for label, (fname, lineno) in sorted(defined.items(), key=lambda kv: kv[1]):
        if label not in referenced:
            violations.append(
                Violation(
                    fname,
                    lineno,
                    "orphaned-equation",
                    label,
                    "labelled but never cited with @"
                    + label
                    + " anywhere -- either reference it in prose or drop the label",
                )
            )
    return violations


@dataclass
class Violation:
    file: str
    line: int
    kind: str
    text: str
    reason: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: [{self.kind}] {self.text!r} -- {self.reason}"


def _appendix_key(target: str) -> tuple[str | int, ...]:
    """Split an appendix target such as ``"A.7"`` into ``("A", 7)``."""
    letter, *rest = target.split(".")
    return (letter, *(int(part) for part in rest))


def _line_of(text: str, pos: int) -> int:
    """1-based line number of character offset ``pos`` in ``text``."""
    return text.count("\n", 0, pos) + 1


def find_violations() -> list[Violation]:
    hmap = build_heading_map()
    n_algorithms = count_algorithms()
    n_appendix_letters = count_appendix_letters()
    appendix_map = build_appendix_map()
    violations: list[Violation] = []

    for fname in _include_order():
        path = _SRC / fname
        raw = path.read_text()
        prose = _strip_non_prose(raw, keep_python_text=True)
        file_violations: list[Violation] = []
        # Scan the whole file rather than each physical line: the prose is
        # hard-wrapped and Pandoc renders a single newline as a space, so a
        # keyword at the end of one line and its number on the next is a
        # normal reference in the PDF (#1569). The reported line is the
        # keyword's.
        for m in _SECTION_REF_RE.finditer(prose):
            for target in _SECTION_TARGET_RE.findall(m.group(1)):
                if target[0].isalpha():
                    if _appendix_key(target) in appendix_map:
                        continue
                    file_violations.append(
                        Violation(
                            fname,
                            _line_of(prose, m.start()),
                            "hardcoded-appendix",
                            m.group(0),
                            f"no appendix heading numbered {target} exists -- "
                            "prefer @sec-... so this is validated at build time",
                        )
                    )
                    continue
                nums = tuple(int(part) for part in target.split("."))
                if hmap.exists(nums):
                    continue
                file_violations.append(
                    Violation(
                        fname,
                        _line_of(prose, m.start()),
                        "hardcoded-section",
                        m.group(0),
                        f"no heading numbered {'.'.join(map(str, nums))} exists in the "
                        "document's rendered structure -- prefer @sec-... so this is "
                        "validated at build time instead of drifting silently",
                    )
                )
        for m in _ALGORITHM_REF_RE.finditer(prose):
            for target in _ALGORITHM_TARGET_RE.findall(m.group(1)):
                if 1 <= int(target) <= n_algorithms:
                    continue
                file_violations.append(
                    Violation(
                        fname,
                        _line_of(prose, m.start()),
                        "hardcoded-algorithm",
                        m.group(0),
                        f"only {n_algorithms} algorithm(s) exist in the document "
                        f"(numbered 1..{n_algorithms}) -- prefer @alg-... instead of a "
                        "literal number",
                    )
                )
        for m in _APPENDIX_REF_RE.finditer(prose):
            for target in _APPENDIX_TARGET_RE.findall(m.group(1)):
                if "." in target:
                    if _appendix_key(target) in appendix_map:
                        continue
                    file_violations.append(
                        Violation(
                            fname,
                            _line_of(prose, m.start()),
                            "hardcoded-appendix",
                            m.group(0),
                            f"no appendix heading numbered {target} exists -- "
                            "prefer @sec-... so this is validated at build time",
                        )
                    )
                    continue
                if 1 <= ord(target) - ord("A") + 1 <= n_appendix_letters:
                    continue
                file_violations.append(
                    Violation(
                        fname,
                        _line_of(prose, m.start()),
                        "hardcoded-appendix",
                        m.group(0),
                        f"only {n_appendix_letters} appendix section(s) exist "
                        f"(A..{chr(ord('A') + n_appendix_letters - 1)})",
                    )
                )
        # Every literal chapter number is a violation, in range or not:
        # the check is a backstop against typing one instead of an
        # @sec-ch-... crossref, which a range test cannot catch (#1357).
        for m in _CHAPTER_REF_RE.finditer(prose):
            for numeral in (g for g in m.groups() if g is not None):
                n = int(numeral) if numeral.isdigit() else _roman_to_int(numeral)
                status = (
                    "exists today but will drift"
                    if 1 <= n <= hmap.max_chapter
                    else f"does not exist (only I..{_int_to_roman(hmap.max_chapter)})"
                )
                file_violations.append(
                    Violation(
                        fname,
                        _line_of(prose, m.start()),
                        "hardcoded-chapter",
                        numeral,
                        f"literal chapter number ({status}) -- use an "
                        "@sec-ch-... crossref instead",
                    )
                )
        violations.extend(sorted(file_violations, key=lambda v: v.line))
    return violations


def main() -> int:
    violations = find_violations()
    if not violations:
        print("crossref_hardcoding: no violations found.")
    else:
        print(f"crossref_hardcoding: {len(violations)} violation(s) found:\n")
        for v in violations:
            print(f"  {v}")

    orphans = find_orphaned_equations()
    print(
        f"\ncrossref_hardcoding: {len(orphans)} equation(s) defined but never cited "
        "(report only, not a failure -- see module docstring):\n"
    )
    for v in orphans:
        print(f"  {v}")

    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
