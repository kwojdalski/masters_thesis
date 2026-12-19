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


def test_file_missing_from_every_scenario_is_an_error(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A mistyped --file must not report the scenarios as identical (#1710)."""
    import pytest

    dirs = []
    for name, fee in (("a", 0.0001), ("b", 0)):
        d = tmp_path / name
        d.mkdir()
        (d / "train.yaml").write_text(f"env:\n  trading_fees: {fee}\n")
        dirs.append(str(d))

    monkeypatch.setattr(sys, "argv", ["diff", "--file", "train", *dirs])
    with pytest.raises(SystemExit) as exc:
        diff_scenarios.main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "not found in any scenario" in out
    assert "identical" not in out


def test_floats_differing_after_six_digits_are_reported(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """`:g` formatting made 33333.333333333336 and 33333.3 look equal (#1791)."""
    dirs = []
    for name, scale, fee in (("a", "33333.333333333336", "0"), ("b", "33333.3", "0.0")):
        d = tmp_path / name
        d.mkdir()
        (d / "train.yaml").write_text(f"env:\n  reward_scale: {scale}\n  fee: {fee}\n")
        dirs.append(str(d))

    monkeypatch.setattr(sys, "argv", ["diff", *dirs])
    diff_scenarios.main()

    out = capsys.readouterr().out
    assert "All configs are identical" not in out
    assert "train.env.reward_scale" in out
    assert "33333.333333333336" in out
    # An int 0 and a float 0.0 are the same setting.
    assert "train.env.fee" not in out


def test_omitted_key_differs_from_explicit_null(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """An omitted key takes the default, an explicit null overrides it (#1975)."""
    dirs = []
    for name, body in (
        ("a", "env:\n  fee: 0\n"),
        ("b", "env:\n  fee: 0\n  obs_clip: null\n"),
    ):
        d = tmp_path / name
        d.mkdir()
        (d / "train.yaml").write_text(body)
        dirs.append(str(d))

    monkeypatch.setattr(sys, "argv", ["diff", *dirs])
    diff_scenarios.main()

    out = capsys.readouterr().out
    assert "All configs are identical" not in out
    assert "train.env.obs_clip" in out
    assert "(unset)" in out
    assert "null" in out


def test_flattened_keys_keep_dotted_keys_and_empty_mappings(tmp_path: Path) -> None:
    """Literal "a.b" and nested a: {b: ...} are two settings (#2084)."""
    flat = diff_scenarios._flatten({"a.b": 1, "a": {"b": 2}, "c": {}})
    assert flat == {"'a.b'": 1, "a.b": 2, "c": {}}

    # A file that sets nothing adds no key (#2145).
    (tmp_path / "evaluate.yaml").write_text("# nothing\n")
    assert diff_scenarios.load_scenario(tmp_path, None) == {}


def test_boolean_differs_from_the_same_looking_string(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """true and "true" render alike but are different settings (#2144)."""
    for name, value in (("a", "true"), ("b", "'true'")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "train.yaml").write_text(f"flag: {value}\n")
    dirs = [str(tmp_path / n) for n in "ab"]
    monkeypatch.setattr(sys, "argv", ["diff", *dirs])
    diff_scenarios.main()
    out = capsys.readouterr().out
    assert "train.flag" in out
    assert "'true'" in out


def test_scenario_name_wins_over_a_directory_in_cwd(
    tmp_path: Path, monkeypatch
) -> None:
    """A same-named directory in cwd shadowed the scenario (#2085)."""
    import pytest

    scenario = tmp_path / "src/configs/scenarios/g/s"
    local = tmp_path / "g/s"
    for d in (scenario, local):
        d.mkdir(parents=True)
        (d / "train.yaml").write_text("seed: 1\n")
    (tmp_path / "empty").mkdir()
    monkeypatch.chdir(tmp_path)

    assert diff_scenarios._resolve("g/s").resolve() == scenario.resolve()
    assert diff_scenarios._resolve("./g/s").resolve() == local.resolve()
    with pytest.raises(SystemExit, match="not found"):
        diff_scenarios._resolve("empty")


def test_labels_tell_same_named_scenarios_apart() -> None:
    """Equal folder names in two families gave equal headers (#2184)."""
    dirs = [Path("x/btc/td3"), Path("x/pooled/td3")]
    assert diff_scenarios._labels(dirs) == ["btc/td3", "pooled/td3"]
    assert diff_scenarios._labels([Path("x/a"), Path("y/b")]) == ["a", "b"]
