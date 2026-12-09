"""draw_mlp must draw each layer's neurons in its own column (#1156)."""

import importlib.util
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "thesis"
    / "figures"
    / "td3_architecture_diagram.py"
)


def test_equal_width_layers_get_their_own_column():
    spec = importlib.util.spec_from_file_location("td3_architecture_diagram", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fig, ax = plt.subplots()
    try:
        module.draw_mlp(ax, 0.0, 0.0, 1.0, 1.0, [3, 4, 3], "actor")
        columns = Counter(
            round(p.center[0], 6) for p in ax.patches if isinstance(p, Circle)
        )
    finally:
        plt.close(fig)
    assert sorted(columns.values()) == [3, 3, 4]
