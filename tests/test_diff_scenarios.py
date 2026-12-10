import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import diff_scenarios


def test_difference_in_observation_yaml_is_reported(tmp_path: Path) -> None:
    """H3 arms differ only in observation.yaml (#1175)."""
    dirs = []
    for name, cols in (("a", ["x"]), ("b", ["x", "y"])):
        d = tmp_path / name
        d.mkdir()
        (d / "train.yaml").write_text("seed: 1\n")
        (d / "observation.yaml").write_text(f"env:\n  feature_columns: {cols}\n")
        dirs.append(d)

    a, b = (diff_scenarios.load_scenario(d, None) for d in dirs)

    assert a["train.seed"] == b["train.seed"]
    assert a["observation.env.feature_columns"] != b["observation.env.feature_columns"]
    assert diff_scenarios.load_scenario(dirs[0], "train.yaml") == {"seed": 1}
