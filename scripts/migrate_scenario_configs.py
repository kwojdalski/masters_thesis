"""One-shot migration: split monolithic scenario YAMLs into component files.

For each scenario YAML that is NOT already inside a properly structured directory,
this script creates a directory with the same base name and writes:
  observation.yaml    — data.feature_config + env.feature_columns + env.mode
  train.yaml          — everything else, including benchmarks and
                        statistical_testing: training's own evaluation reads
                        them, and the train command never loads evaluate.yaml

For already-split directories (have train.yaml but no observation.yaml), it just
extracts train.yaml's feature keys into observation.yaml; evaluate.yaml keeps
any feature key that differs from (or is absent in) train.yaml as an override.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "src/configs/scenarios"
FEATURE_KEYS_DATA = {"feature_config", "feature_groups"}
FEATURE_KEYS_ENV = {"feature_columns", "mode"}


def _extract(d: dict, keys: set[str]) -> dict:
    return {k: v for k, v in d.items() if k in keys}


def _remove(d: dict, keys: set[str]) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def build_observation_yaml(config: dict) -> dict:
    out: dict = {}
    data_features = _extract(config.get("data", {}), FEATURE_KEYS_DATA)
    if data_features:
        out["data"] = data_features
    env_features = _extract(config.get("env", {}), FEATURE_KEYS_ENV)
    if env_features:
        out["env"] = env_features
    return out


def strip_observation_from(config: dict) -> dict:
    out = dict(config)
    if "data" in out:
        out["data"] = _remove(out["data"], FEATURE_KEYS_DATA)
        if not out["data"]:
            del out["data"]
    if "env" in out:
        out["env"] = _remove(out["env"], FEATURE_KEYS_ENV)
        if not out["env"]:
            del out["env"]
    return out


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace only once fully written, so a failure keeps the previous file.
    staged = path.with_name(path.name + ".tmp")
    with open(staged, "w") as f:
        yaml.dump(
            data, f, default_flow_style=False, allow_unicode=True, sort_keys=False
        )
    staged.replace(path)
    print(f"  wrote {path}")


def migrate_flat_yaml(yaml_path: Path) -> None:
    """Convert a monolithic scenario YAML into a component directory."""
    with open(yaml_path) as f:
        config = yaml.safe_load(f) or {}

    scenario_dir = yaml_path.parent / yaml_path.stem
    if scenario_dir.exists():
        print(f"  SKIP (directory already exists): {scenario_dir}")
        return

    scenario_dir.mkdir()

    # benchmarks/statistical_testing stay in train.yaml: training's final and
    # periodic evaluation reads them, and from_scenario("train") never merges
    # evaluate.yaml, so moving them silently reset them to defaults (#1712).
    # evaluate.yaml layers on train.yaml, so no copy is needed there.
    try:
        features = build_observation_yaml(config)
        if features:
            write_yaml(scenario_dir / "observation.yaml", features)
        write_yaml(scenario_dir / "train.yaml", strip_observation_from(config))
    except BaseException:
        # A leftover directory would make every rerun skip this scenario.
        shutil.rmtree(scenario_dir)
        raise

    yaml_path.unlink()
    print(f"  removed {yaml_path}")


def migrate_split_dir(scenario_dir: Path) -> None:
    """For a directory that has train.yaml but no observation.yaml, extract features."""
    train_path = scenario_dir / "train.yaml"
    evaluate_path = scenario_dir / "evaluate.yaml"
    observation_path = scenario_dir / "observation.yaml"

    if observation_path.exists():
        print(f"  SKIP (observation.yaml already exists): {scenario_dir}")
        return

    with open(train_path) as f:
        train_config = yaml.safe_load(f) or {}
    eval_config: dict = {}
    if evaluate_path.exists():
        with open(evaluate_path) as f:
            eval_config = yaml.safe_load(f) or {}

    # observation.yaml is loaded for every command, train included, so only
    # train.yaml's feature keys may go there. An evaluate.yaml feature key that
    # train.yaml lacks or sets differently stays in evaluate.yaml as an
    # override (#1711); one equal to train.yaml's is redundant and dropped.
    features = build_observation_yaml(train_config)
    kept_in_eval: dict = {}
    for section, values in build_observation_yaml(eval_config).items():
        for key, value in values.items():
            train_section = features.get(section, {})
            if key not in train_section or train_section[key] != value:
                kept_in_eval.setdefault(section, {})[key] = value

    # evaluate.yaml goes first and train.yaml last: until train.yaml is replaced
    # a rerun can still rebuild every file from it.
    if evaluate_path.exists():
        stripped_eval = strip_observation_from(eval_config)
        for section, values in kept_in_eval.items():
            stripped_eval.setdefault(section, {}).update(values)
        write_yaml(evaluate_path, stripped_eval)

    try:
        if features:
            write_yaml(observation_path, features)
        write_yaml(train_path, strip_observation_from(train_config))
    except BaseException:
        # observation.yaml marks a finished migration, so a rerun would skip it.
        observation_path.unlink(missing_ok=True)
        raise


def main() -> None:
    if not SCENARIOS_DIR.is_dir():
        sys.exit(f"error: scenarios directory not found: {SCENARIOS_DIR}")
    print(f"Migrating scenarios in {SCENARIOS_DIR}\n")

    for path in sorted(SCENARIOS_DIR.rglob("*.yaml")):
        # Skip the top-level default.yaml (kept as legacy fallback)
        rel = path.relative_to(SCENARIOS_DIR)

        # Anything inside a scenario directory is a component or a supporting file
        if any(
            (SCENARIOS_DIR / parent / "train.yaml").exists() for parent in rel.parents
        ):
            continue

        # Flat scenario YAML (e.g. aapl/td3_hft_lob.yaml)
        if path.is_file() and path.stem not in (
            "train",
            "evaluate",
            "observation",
            "feature_selection",
            "default",
        ):
            print(f"Migrating flat: {rel}")
            migrate_flat_yaml(path)
            continue

    # Handle already-split directories (train.yaml + evaluate.yaml, no observation.yaml)
    for d in sorted(SCENARIOS_DIR.rglob("*")):
        if not d.is_dir():
            continue
        if (d / "train.yaml").exists() and not (d / "observation.yaml").exists():
            rel = d.relative_to(SCENARIOS_DIR)
            print(f"Extracting features from existing split: {rel}")
            migrate_split_dir(d)

    print("\nDone.")


if __name__ == "__main__":
    main()
