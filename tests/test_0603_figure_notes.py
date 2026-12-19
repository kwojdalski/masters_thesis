"""Chapter 6.3 figure notes must follow their figures (#1806)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "thesis" / "qmd" / "src"
_FRAMES = ("equity", "rewards", "actions")


def _run_note_cells(monkeypatch, plot_data: dict) -> list[str]:
    """Exec every unlabelled ``table_note`` cell of 06-03 against ``plot_data``."""
    monkeypatch.syspath_prepend(str(_SRC))
    import thesis_tables

    shown: list[str] = []
    monkeypatch.setattr(
        thesis_tables, "display", lambda *objs: shown.extend(str(o.data) for o in objs)
    )
    src = (_SRC / "06-03-performance-evaluation.qmd").read_text()
    cells = [
        body
        for body in re.findall(r"```\{python\}\n(.*?)```", src, re.S)
        if "table_note(" in body and "#| label:" not in body
    ]
    assert len(cells) == len(_FRAMES)
    for body in cells:
        namespace = {"_plot_data": plot_data, "_prov_note": lambda: ""}
        exec(body, namespace)  # noqa: S102 -- runs the committed qmd cell
    return shown


@pytest.mark.parametrize("present", [(), _FRAMES, ("rewards",)])
def test_notes_only_for_rendered_figures(monkeypatch, present) -> None:
    plot_data = {frame: object() for frame in present}
    plot_data["allocation_ma_window"] = 100
    shown = _run_note_cells(monkeypatch, plot_data)

    assert sum("**Source:**" in s for s in shown) == len(present)
    assert any("TWAP and VWAP are omitted" in s for s in shown) == ("equity" in present)
