"""Regression tests for the LaTeX value macro generator."""

from __future__ import annotations

from scripts import generate_thesis_value_macros as macros


def test_latex_sci_renders_zero() -> None:
    """X19: log10(0) raised, so weight_decay: 0 aborted the macro file."""
    assert macros._latex_sci(0.0) == "0"


def test_latex_sci_still_renders_nonzero() -> None:
    assert macros._latex_sci(2e-06) == r"2 \times 10^{-6}"
