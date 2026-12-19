"""save_plot honors width/height for plotnine compositions (#1725)."""

from __future__ import annotations

import pandas as pd
from PIL import Image
from plotnine import aes, geom_line, ggplot

from trading_rl.evaluation.thesis_theme import save_plot, thesis_theme


def test_composition_saved_at_requested_size(tmp_path) -> None:
    df = pd.DataFrame({"x": range(5), "y": range(5)})
    p = ggplot(df, aes("x", "y")) + geom_line() + thesis_theme()
    dpi = 20
    for name, plot in (("beside", p | p), ("stack", (p | p) / p)):
        path = tmp_path / f"{name}.png"
        save_plot(plot, path, width=20, height=12, dpi=dpi)
        with Image.open(path) as im:
            assert im.size == (20 * dpi, 12 * dpi), name
