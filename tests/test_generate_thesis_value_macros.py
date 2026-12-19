"""Regression tests for the LaTeX value macro generator."""

from __future__ import annotations

from scripts import generate_thesis_value_macros as macros


def test_latex_sci_renders_zero() -> None:
    """X19: log10(0) raised, so weight_decay: 0 aborted the macro file."""
    assert macros._latex_sci(0.0) == "0"


def test_latex_sci_still_renders_nonzero() -> None:
    assert macros._latex_sci(2e-06) == r"2 \times 10^{-6}"


def test_multi_seed_snapshot_quotes_the_seed_mean(monkeypatch) -> None:
    """#1754: the macros quoted the reference seed, Table 4 the seed mean."""
    snapshot = {
        "total_return": 3.05,
        "__seed_distribution__": {
            "n_seeds": 3,
            "summary": {"total_return": {"n": 3, "mean": 1.0833, "std": 1.73}},
        },
    }
    monkeypatch.setattr(macros, "load_scenario_metrics", lambda _name: snapshot)

    lines, _missing = macros.build_definitions()

    assert r"\newcommand{\valTdThreeReturn}{108.3\%}" in lines


def test_single_run_snapshot_quotes_its_own_value(monkeypatch) -> None:
    monkeypatch.setattr(
        macros, "load_scenario_metrics", lambda _name: {"total_return": 3.05}
    )

    lines, _missing = macros.build_definitions()

    assert r"\newcommand{\valTdThreeReturn}{305.0\%}" in lines


def test_subset_seed_mean_is_reported_missing(monkeypatch) -> None:
    """#1877: a mean over 2 of 3 seeds was quoted as the sweep mean."""
    snapshot = {
        "total_return": 3.05,
        "__seed_distribution__": {
            "n_seeds": 3,
            "summary": {"total_return": {"n": 2, "mean": 1.5, "std": 0.71}},
        },
    }
    monkeypatch.setattr(macros, "load_scenario_metrics", lambda _name: snapshot)

    lines, missing = macros.build_definitions()

    assert not any(r"\valTdThreeReturn}" in line for line in lines)
    assert any(entry.endswith(":total_return") for entry in missing)
