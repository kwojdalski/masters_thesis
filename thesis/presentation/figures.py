"""Presentation views of the committed thesis results; no metric recomputation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from plotnine import (
    aes,
    coord_flip,
    element_blank,
    element_line,
    element_text,
    geom_col,
    geom_hline,
    geom_line,
    geom_point,
    geom_segment,
    geom_text,
    ggplot,
    labs,
    scale_color_identity,
    scale_fill_identity,
    scale_x_continuous,
    scale_y_continuous,
    theme,
    theme_minimal,
)

RESULTS = Path(__file__).resolve().parents[1] / "qmd" / "results"
H1 = "pooled_td3_hft_lob_state_space_pooled_streaming_selected_dsr"
BURGUNDY = "#AA273D"


def read_result(relative_path: str):
    """Require a committed snapshot rather than silently using a live run."""
    return json.loads((RESULTS / relative_path).read_text())


def load_h1() -> dict[str, dict]:
    reports = {}
    for algorithm in ("TD3", "DDPG", "PPO", "Random"):
        name = H1.replace("pooled_td3_", f"pooled_{algorithm.lower()}_")
        report = read_result(f"{name}/latest_finished/evaluation_report.json")
        if report["__source_split__"] != "test":
            raise ValueError(f"{algorithm} is not a test-split report")
        reports[algorithm] = report
    # A visually plausible chart must not silently mix evaluation windows.
    windows = [
        {symbol: result["n_steps"] for symbol, result in r["__per_symbol__"].items()}
        for r in reports.values()
    ]
    if any(window != windows[0] for window in windows[1:]):
        raise ValueError("The H1 algorithms have different test windows")
    return reports


def load_equity() -> tuple[pd.DataFrame, dict]:
    """The committed equity paths behind the thesis H1 algorithm-comparison figure."""
    base = RESULTS / H1 / "evaluation_plots_comparison" / "test"
    metas = sorted(base.glob("*_plot_meta.json"))
    if len(metas) != 1:
        raise ValueError(
            f"Expected one comparison export in {base}, found {len(metas)}"
        )
    meta = json.loads(metas[0].read_text())
    stamp = metas[0].name.removesuffix("_plot_meta.json")
    return pd.read_parquet(base / f"{stamp}_equity_data.parquet"), meta


def _label_positions(values: list[float], span: float) -> list[float]:
    """Nudge end-of-line labels apart so near-identical finishes stay readable."""
    gap = span * 0.055
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for rank, index in enumerate(order):
        if rank and placed[index] - placed[order[rank - 1]] < gap:
            placed[index] = placed[order[rank - 1]] + gap
    return placed


def equity_chart(
    frame: pd.DataFrame,
    runs: dict[str, str],
    *,
    initial: float,
    axis_x: str,
    axis_y: str,
):
    """Equity paths with the series named at the line end rather than in a legend."""
    data = frame[frame["Run"].isin(runs)].copy()
    data["colour"] = data["Run"].map(runs)
    data["events"] = data["Steps"] / 1e6

    finals = data.sort_values("Steps").groupby("Run", sort=False).last().reset_index()
    finals = finals.set_index("Run").loc[list(runs)].reset_index()
    top = float(data["Portfolio_Value"].max())
    finals["y"] = _label_positions(
        list(finals["Portfolio_Value"]), top - float(data["Portfolio_Value"].min())
    )
    finals["printed"] = [
        f"{run}  {value / initial - 1:+.0%}"
        for run, value in zip(finals["Run"], finals["Portfolio_Value"], strict=True)
    ]
    end = float(data["events"].max())

    return (
        ggplot(data, aes("events", "Portfolio_Value", color="colour", group="Run"))
        + geom_line(size=0.9)
        + geom_hline(yintercept=initial, linetype="dashed", color="#686868", size=0.5)
        + geom_text(
            aes("events", "y", label="printed", color="colour"),
            data=finals,
            ha="left",
            nudge_x=end * 0.02,
            size=13,
            fontweight="bold",
        )
        + scale_color_identity()
        + scale_x_continuous(limits=(0, end * 1.34), expand=(0, 0))
        + scale_y_continuous(
            labels=lambda values: [f"{v / 1000:,.0f}k" for v in values]
        )
        + labs(x=axis_x, y=axis_y)
        + theme_minimal(base_size=15, base_family="DejaVu Sans")
        + theme(
            panel_grid_minor=element_blank(),
            panel_grid_major=element_line(color="#ECE8E8", size=0.4),
            axis_text=element_text(size=12, color="#686868"),
            axis_title_x=element_text(size=12, color="#686868", margin={"t": 10}),
            axis_title_y=element_text(size=12, color="#686868", margin={"r": 10}),
            plot_margin=0.02,
        )
    )


def gap_chart(
    labels: list[str],
    low: list[float],
    high: list[float],
    multiples: list[float],
    *,
    low_colour: str,
    high_colour: str,
    axis: str,
    limit: float,
    breaks: list[float],
):
    """Two measured rates per row, joined by the gap between them.

    Comparing rates avoids the net-equity framing: neither endpoint depends on
    compounding a position that the fixed action path never actually held.
    """
    data = pd.DataFrame(
        {"label": labels, "low": low, "high": high, "multiple": multiples}
    )
    data["label"] = pd.Categorical(data["label"], categories=labels[::-1], ordered=True)
    data["printed"] = [f"{value:.0f}× wider" for value in multiples]
    return (
        ggplot(data)
        + geom_segment(
            aes(x="low", xend="high", y="label", yend="label"),
            color="#D8D2D3",
            size=2.4,
        )
        + geom_point(aes("low", "label"), color=low_colour, size=3.4)
        + geom_point(aes("high", "label"), color=high_colour, size=5.2)
        + geom_text(
            aes("high", "label", label="printed"),
            ha="left",
            nudge_x=limit * 0.028,
            size=13,
            color="#686868",
        )
        + scale_x_continuous(limits=(0, limit), breaks=breaks, expand=(0, 0))
        + labs(x=axis, y=None)
        + theme_minimal(base_size=15, base_family="DejaVu Sans")
        + theme(
            axis_title_y=element_blank(),
            panel_grid_major_y=element_blank(),
            panel_grid_minor=element_blank(),
            panel_grid_major_x=element_line(color="#ECE8E8", size=0.4),
            axis_text_y=element_text(size=16, color="#242424", weight="bold"),
            axis_text_x=element_text(size=12, color="#686868"),
            axis_title_x=element_text(size=12, color="#686868", margin={"t": 12}),
            plot_margin=0.025,
        )
    )


def bar_chart(
    labels: list[str],
    values: list[float],
    *,
    colours: list[str],
    axis: str,
    limit: float,
    breaks: list[float],
    digits: int,
    suffix: str = "",
):
    """A directly labelled chart with a visible unit-one reference line."""
    data = pd.DataFrame({"label": labels, "value": values, "colour": colours})
    data["label"] = pd.Categorical(data["label"], categories=labels[::-1], ordered=True)
    data["printed"] = [f"{value:.{digits}f}{suffix}" for value in values]
    return (
        ggplot(data, aes("label", "value", fill="colour"))
        + geom_col(width=0.53)
        + geom_hline(yintercept=1, linetype="dashed", color="#686868", size=0.6)
        + geom_text(
            aes(label="printed"),
            ha="left",
            nudge_y=limit * 0.025,
            size=15,
            color="#242424",
        )
        + scale_fill_identity()
        + scale_y_continuous(limits=(0, limit), breaks=breaks, expand=(0, 0))
        + coord_flip()
        + labs(x=None, y=axis)
        + theme_minimal(base_size=15, base_family="DejaVu Sans")
        + theme(
            axis_title_y=element_blank(),
            panel_grid_major_y=element_blank(),
            panel_grid_minor=element_blank(),
            panel_grid_major_x=element_line(color="#ECE8E8", size=0.4),
            axis_text_y=element_text(size=16, color="#242424", weight="bold"),
            axis_text_x=element_text(size=12, color="#686868"),
            axis_title_x=element_text(size=12, color="#686868", margin={"t": 12}),
            plot_margin=0.025,
        )
    )
