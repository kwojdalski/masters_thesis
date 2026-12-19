"""Regression tests for scripts/report_unused_bibliography.py."""

from __future__ import annotations

from pathlib import Path

from scripts import report_unused_bibliography as rub


def test_hyphenated_citation_key_counts_as_used(tmp_path: Path, monkeypatch):
    """Issue #1578: @Novy-Marx2013 was read as @Novy and reported unused."""
    src = tmp_path / "src"
    src.mkdir()
    masters = src / "masters-thesis.qmd"
    masters.write_text("{{< include ./ch.qmd >}}\n")
    (src / "ch.qmd").write_text(
        "Profitability predicts returns [@Novy-Marx2013; @Fama1970].\n"
        "Markets are efficient @Fama1970.\n"
    )
    bib = tmp_path / "library.bib"
    bib.write_text(
        "@article{Novy-Marx2013,\n  title={x}\n}\n"
        "@article{Fama1970,\n  title={y}\n}\n"
        "@article{Unused2000,\n  title={z}\n}\n"
    )
    monkeypatch.setattr(rub, "_SRC", src)
    monkeypatch.setattr(rub, "_MASTERS", masters)
    monkeypatch.setattr(rub, "_BIB", bib)
    assert rub.find_unused() == ["Unused2000"]
    assert rub._CITE_RE.findall("see @Fama1970.") == ["Fama1970"]
