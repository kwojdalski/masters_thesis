"""Guards against hardcoded chapter/section/algorithm/appendix references drifting.

Quarto's crossref system already validates `@sec-...`/`@alg-...` references at
build time (an unresolved label renders as a literal `?@sec-foo`). It has no
way to check a hardcoded reference -- the literal words "Section 5.1" or
"Algorithm 0" typed into a sentence -- because that is indistinguishable from
ordinary prose to every tool in the pipeline. Two confirmed instances reached
the document exactly this way: six "Section 5.1"/"Section 5.2" references
drifted two sections early when a chapter opener grew extra `##` sections
ahead of them, and six "Algorithm 0" references survived a format-unification
commit that removed the (already inconsistent) label they were copied from.

`crossref_hardcoding` builds the document's true numbering by walking the same
include order Quarto renders and checks every hardcoded reference against it.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"
sys.path.insert(0, str(_SRC))

from crossref_hardcoding import find_violations  # noqa: E402


def test_no_hardcoded_crossref_drift() -> None:
    """Every hardcoded Section/Algorithm/Appendix reference must resolve.

    This cannot catch a reference that resolves to an existing number but
    points at the wrong content (that needs the thesis-crossref-auditor agent
    or a human read) -- only a reference to a number that does not exist at
    all. That is still strictly more than nothing caught before: both
    confirmed real-world instances of this bug class (#776, #777) resolved to
    no existing number and would have failed this check immediately.
    """
    violations = find_violations()
    assert violations == [], "\n" + "\n".join(str(v) for v in violations)


def test_in_range_literal_chapter_is_flagged(tmp_path: Path, monkeypatch) -> None:
    """#1357: only out-of-range numerals were reported."""
    import crossref_hardcoding

    (tmp_path / "masters-thesis.qmd").write_text(
        "{{< include ./01.qmd >}}\n{{< include ./02.qmd >}}\n"
    )
    (tmp_path / "01.qmd").write_text("# One {#sec-ch-one}\n\nText.\n")
    (tmp_path / "02.qmd").write_text("# Two {#sec-ch-two}\n\nSee Chapter I.\n")
    monkeypatch.setattr(crossref_hardcoding, "_SRC", tmp_path)
    monkeypatch.setattr(
        crossref_hardcoding, "_MASTERS", tmp_path / "masters-thesis.qmd"
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    kinds = [v.kind for v in crossref_hardcoding.find_violations()]
    assert kinds == ["hardcoded-chapter"]


def test_pseudocode_fences_keep_line_numbers_aligned() -> None:
    """#1358: each pseudocode fence shifted later line numbers up by one."""
    from crossref_hardcoding import _strip_non_prose

    text = "a\n```pseudocode\n\\begin{algorithm}\n```\nb\n```{python}\nx\n```\nc\n"
    stripped = _strip_non_prose(text).splitlines()
    assert stripped.index("c") == text.splitlines().index("c")


def _scratch_document(tmp_path: Path, monkeypatch, files: dict[str, str]) -> None:
    """Point the module at a scratch include tree made of ``files`` (in order)."""
    import crossref_hardcoding

    includes = "".join(f"{{{{< include ./{name} >}}}}\n" for name in files)
    (tmp_path / "masters-thesis.qmd").write_text(includes)
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(crossref_hardcoding, "_SRC", tmp_path)
    monkeypatch.setattr(
        crossref_hardcoding, "_MASTERS", tmp_path / "masters-thesis.qmd"
    )


def test_reference_wrapped_across_lines_is_checked(tmp_path: Path, monkeypatch) -> None:
    """#1569: a keyword and its number on different source lines were skipped."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n## A\n\nSee Section\n9.8 and Algorithm\n7, "
            "Appendix\nQ and Chapter\nIV.\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 4)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 13)

    found = [(v.kind, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [
        ("hardcoded-section", 5),
        ("hardcoded-algorithm", 6),
        ("hardcoded-appendix", 7),
        ("hardcoded-chapter", 8),
    ]


def test_plural_references_check_every_target(tmp_path: Path, monkeypatch) -> None:
    """#1561: "Sections"/"Algorithms"/"Appendices" were never checked."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n## A\n\n## B\n\n"
            "See Sections 1.1 and 1.2.\n"
            "See Sections 9.9 and 9.8.\n"
            "See Sections 1.1 to 7.4.\n"
            "Algorithms 1 and 8; Appendices A and R.\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 1)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 1)

    found = [(v.kind, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [
        ("hardcoded-section", 8),
        ("hardcoded-section", 8),
        ("hardcoded-section", 9),
        ("hardcoded-algorithm", 10),
        ("hardcoded-appendix", 10),
    ]


def test_arabic_chapter_number_is_flagged(tmp_path: Path, monkeypatch) -> None:
    """#1562: "Chapter 2" (Arabic digits) was never matched."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\nText.\n",
            "02.qmd": "# Two\n\nThe Chapter 2 convention; see Chapter 9.\n",
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    found = crossref_hardcoding.find_violations()
    assert [(v.kind, v.text) for v in found] == [
        ("hardcoded-chapter", "2"),
        ("hardcoded-chapter", "9"),
    ]
    assert "exists today" in found[0].reason
    assert "does not exist" in found[1].reason


def test_fourth_level_section_reference_is_validated(
    tmp_path: Path, monkeypatch
) -> None:
    """#1563: "Section 1.1.1.7" was validated as its existing prefix 1.1.1."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n## A\n\n### A1\n\n#### A1a\n\n"
            "See Section 1.1.1.1.\nSee Section 1.1.1.7.\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    assert crossref_hardcoding.build_heading_map().exists((1, 1, 1, 1))
    found = [(v.kind, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [("hardcoded-section", 10)]


def test_unnumbered_headings_are_not_counted(tmp_path: Path, monkeypatch) -> None:
    """#1564: `{.unnumbered}` headings took a section number / appendix letter."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One {#sec-ch-one}\n\n## Overview {.unnumbered}\n\n"
            "## Real section {#sec-real}\n\n### Aside {-}\n\n"
            "See Section 1.1, Section 1.2 and Appendix B.\n",
            "99-appendix.qmd": "# Notes {.unnumbered}\n\n# Real appendix\n",
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)

    hmap = crossref_hardcoding.build_heading_map()
    assert hmap.sections[(1, 1)] == ("01.qmd", "Real section")
    assert not hmap.exists((1, 2)) and not hmap.exists((1, 1, 1))
    assert crossref_hardcoding.count_appendix_letters() == 1
    found = [(v.kind, v.text) for v in crossref_hardcoding.find_violations()]
    assert found == [
        ("hardcoded-section", "Section 1.2"),
        ("hardcoded-appendix", "Appendix B"),
    ]


def test_algorithm_count_ignores_comments_and_code_cells(
    tmp_path: Path, monkeypatch
) -> None:
    """#1570: commented-out and code-cell `\\begin{algorithm}` text was counted."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n```pseudocode\n\\begin{algorithm}\n```\n\n"
            "<!-- \\begin{algorithm} -->\n\n"
            '```{python}\nx = r"\\begin{algorithm}"\n```\n\n'
            "As shown in Algorithm 3, ...\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    assert crossref_hardcoding.count_algorithms() == 1
    kinds = [v.kind for v in crossref_hardcoding.find_violations()]
    assert kinds == ["hardcoded-algorithm"]


def test_percent_leading_prose_line_is_scanned(tmp_path: Path, monkeypatch) -> None:
    """#1801: prose lines starting with `%` were dropped and shifted line numbers."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\nThe policy is long 50\n% of the time (Section 9.9).\n"
            "\n\n\n% a note\nText.\n\nSee Section 9.8 here.\n"
            "```pseudocode\n% See Section 9.7\n\\begin{algorithm}\n```\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    found = [(v.text, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [("Section 9.9", 4), ("Section 9.8", 11)]


def test_python_cell_printed_text_is_scanned(tmp_path: Path, monkeypatch) -> None:
    """#1802: captions and string literals of {python} cells were never checked."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n```{python}\n"
            '#| label: tbl-x\n#| tbl-cap: "Cost sensitivity is in Section 9.9."\n'
            "# A comment naming Section 9.7 is not printed.\n"
            'table_note(source="x", note="sensitivity is in Section "\n'
            '           "9.8 and " f"{n} rows")\n'
            "x = Section_9_6 = 1\n"
            "```\n\nText.\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    found = [
        (v.text.split()[-1], v.line) for v in crossref_hardcoding.find_violations()
    ]
    assert found == [("9.9", 5), ("9.8", 7)]


def test_lowercase_and_chapter_level_references_are_checked(
    tmp_path: Path, monkeypatch
) -> None:
    """#1803: lowercase keywords and a bare "Section 9" were never matched."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\nText.\n",
            "02.qmd": "# Two\n\n"
            "as shown in section 9.9 and appendix Q; see chapter 9.\n"
            "The results are in Section 2 and Sections 8 and 9.\n"
            "An appendix a chapter in algorithm design; section 1 holds.\n",
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 1)

    found = [(v.kind, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [
        ("hardcoded-section", 3),
        ("hardcoded-appendix", 3),
        ("hardcoded-chapter", 3),
        ("hardcoded-section", 4),
        ("hardcoded-section", 4),
    ]


def test_subsection_references_are_checked(tmp_path: Path, monkeypatch) -> None:
    """#1907: "subsection 1.9" never matched, so a missing number passed."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n## A\n\n### A1\n\n"
            "See subsection 1.1.1 and Subsection 1.1.7.\n"
            "Also subsections 9.9 and 1.1.\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    found = [(v.kind, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [("hardcoded-section", 7), ("hardcoded-section", 8)]


def test_raw_latex_block_text_is_scanned(tmp_path: Path, monkeypatch) -> None:
    """#1908: text in ```{=latex} blocks reaches the PDF but was never checked."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n## A\n\n```{=latex}\n"
            "% See Section 9.7 in a comment.\n"
            "\\begin{center}see Section 9.9 for details\\end{center}\n"
            "\\begin{center}see Section 1.1\\end{center}\n"
            "```\n\nText.\n"
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)
    monkeypatch.setattr(crossref_hardcoding, "count_appendix_letters", lambda: 0)

    found = [(v.text, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [("Section 9.9", 7)]


def test_headings_in_pdf_excluded_divs_are_not_counted(
    tmp_path: Path, monkeypatch
) -> None:
    """#1909: headings in HTML-only divs shifted later PDF section numbers."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# Intro\n\n## Only section\n\n"
            '::: {.content-visible when-format="html"}\n'
            "## Web-only extra section\n\n::: {.table-note}\nNote.\n:::\n\n"
            "## Still web-only\n:::\n\n"
            '::: {.content-hidden when-format="pdf"}\n## Hidden in PDF\n:::\n\n'
            '::: {.content-visible when-format="pdf"}\n## PDF section\n:::\n\n'
            "## Second section\n\nSee Section 1.3 and Section 1.4.\n",
            "99-appendix.qmd": "# Real appendix\n\n"
            '::: {.content-visible unless-format="pdf"}\n# Web appendix\n:::\n',
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)

    hmap = crossref_hardcoding.build_heading_map()
    assert {k: v[1] for k, v in hmap.sections.items()} == {
        (1,): "Intro",
        (1, 1): "Only section",
        (1, 2): "PDF section",
        (1, 3): "Second section",
    }
    assert crossref_hardcoding.count_appendix_letters() == 1
    found = [v.text for v in crossref_hardcoding.find_violations()]
    assert found == ["Section 1.4"]


def test_appendix_subsection_references_are_validated(
    tmp_path: Path, monkeypatch
) -> None:
    """#1910: "Appendix A.7" was checked by its letter, "Section B.2" never."""
    import crossref_hardcoding

    _scratch_document(
        tmp_path,
        monkeypatch,
        {
            "01.qmd": "# One\n\n## A\n\n"
            "Details are in Appendix A.7 and in Section A.3, also Section B.2.\n"
            "Appendix A.1, Section A.1 and Appendix A are fine; see Appendix C.\n",
            "99-appendix.qmd": "# Appendix A title\n\n## First appendix section\n",
        },
    )
    monkeypatch.setattr(crossref_hardcoding, "count_algorithms", lambda: 0)

    assert crossref_hardcoding.build_appendix_map() == {("A",), ("A", 1)}
    found = [(v.kind, v.line) for v in crossref_hardcoding.find_violations()]
    assert found == [("hardcoded-appendix", 5)] * 3 + [("hardcoded-appendix", 6)]
