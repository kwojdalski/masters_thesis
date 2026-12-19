"""Feature group resolution for composable feature selection.

Provides FeatureGroupResolver, which loads named feature groups from a
YAML configuration and resolves them into flat lists of FeatureConfig
instances. Supports group references, exclusions, and mix-and-match
composition.
"""

from __future__ import annotations

import difflib
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import yaml

from logger import get_logger
from trading_rl.features.base import NORMALIZATION_DEFAULT_KEYS, FeatureConfig

logger = get_logger(__name__)


class FeatureGroupResolver:
    """Resolve named feature groups into flat lists of FeatureConfig instances.

    Feature groups are defined in a YAML file (e.g., feature_groups.yaml)
    with the structure::

        groups:
          imbalance:
            description: "Order book imbalance signals"
            features:
              - name: "hft_book_pressure_l0"
                feature_type: "book_pressure"
                normalize: true
                domain: "hft"
                params: {level: 0}
              ...

    Usage::

        resolver = FeatureGroupResolver.from_yaml(
            "src/configs/feature_sets/feature_groups.yaml"
        )
        configs = resolver.resolve(["imbalance", "fair_value"])
        pipeline = FeaturePipeline(configs)
    """

    def __init__(self, groups: dict[str, dict[str, Any]]) -> None:
        """Initialize with a mapping of group names to group definitions.

        Args:
            groups: Mapping of group name to group definition dict.
                Each dict must contain a "features" key with a list of
                feature config dicts.
        """
        self._groups = groups
        self._validate_groups()

    def _validate_groups(self) -> None:
        """Validate group structure on init."""
        for group_name, group_def in self._groups.items():
            if "features" not in group_def:
                raise ValueError(
                    f"Group '{group_name}' must contain a 'features' key. "
                    f"Found keys: {list(group_def.keys())}"
                )
            features = group_def["features"]
            if not isinstance(features, list):
                raise ValueError(
                    f"Group '{group_name}' features must be a list, "
                    f"got {type(features).__name__}"
                )
            for i, feat in enumerate(features):
                if "name" not in feat:
                    raise ValueError(
                        f"Group '{group_name}' feature at index {i} "
                        f"must contain a 'name' key."
                    )
                if "feature_type" not in feat:
                    raise ValueError(
                        f"Group '{group_name}' feature '{feat.get('name', i)}' "
                        f"must contain a 'feature_type' key."
                    )

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> FeatureGroupResolver:
        """Load feature groups from a YAML configuration file.

        Args:
            yaml_path: Path to the YAML file containing group definitions.

        Returns:
            FeatureGroupResolver instance.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
            ValueError: If the YAML file has no 'groups' key.
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Feature groups file not found: {yaml_path}")

        with yaml_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not data or "groups" not in data:
            raise ValueError(
                f"Feature groups file must contain a top-level 'groups' key. "
                f"Found keys: {list(data.keys()) if data else 'none'}"
            )

        logger.info(
            "Loaded {} feature groups from {}",
            len(data["groups"]),
            yaml_path,
        )
        # Top-level normalisation settings are defaults for every feature entry.
        defaults = {key: data[key] for key in NORMALIZATION_DEFAULT_KEYS if key in data}
        groups = data["groups"]
        for group in groups.values():
            # Groups without a 'features' key are left alone so _validate_groups
            # reports them instead of silently loading an empty group (#1291).
            if isinstance(group, dict) and "features" in group:
                group["features"] = [{**defaults, **feat} for feat in group["features"]]
        return cls(groups=groups)

    def list_groups(self) -> list[str]:
        """Return the names of all available feature groups."""
        return list(self._groups.keys())

    def get_group_description(self, group_name: str) -> str:
        """Return the description of a feature group.

        Args:
            group_name: Name of the group.

        Returns:
            Group description string.

        Raises:
            KeyError: If the group does not exist.
        """
        if group_name not in self._groups:
            raise KeyError(
                f"Unknown feature group '{group_name}'. "
                f"Available groups: {self.list_groups()}"
            )
        return self._groups[group_name].get("description", "")

    def get_group_features(self, group_name: str) -> list[FeatureConfig]:
        """Return FeatureConfig instances for a single group.

        Args:
            group_name: Name of the group.

        Returns:
            List of FeatureConfig instances for the group.

        Raises:
            KeyError: If the group does not exist.
        """
        if group_name not in self._groups:
            raise KeyError(
                f"Unknown feature group '{group_name}'. "
                f"Available groups: {self.list_groups()}"
            )
        feature_dicts = self._groups[group_name]["features"]
        return [self._dict_to_feature_config(fd) for fd in feature_dicts]

    def resolve(
        self,
        group_names: list[str],
        exclude: list[str] | None = None,
    ) -> list[FeatureConfig]:
        """Resolve a list of group names into a flat list of FeatureConfig instances.

        Args:
            group_names: List of group names to include.
            exclude: Optional list of feature output names to exclude.
                These are matched against the output_name (e.g.,
                "feature_hft_book_pressure_l2").

        Returns:
            Deduplicated list of FeatureConfig instances, preserving
            insertion order.

        Raises:
            KeyError: If any group name is not found.
            ValueError: If two groups define different features under the same
                output name.
        """
        exclude_set = set(exclude) if exclude else set()
        # Output name -> (group that first defined it, its config).
        seen: dict[str, tuple[str, FeatureConfig]] = {}
        configs: list[FeatureConfig] = []

        for group_name in group_names:
            group_configs = self.get_group_features(group_name)
            for cfg in group_configs:
                output_name = cfg.get_output_name()
                if output_name in seen:
                    first_group, first_cfg = seen[output_name]
                    # Merging is only safe for identical definitions; otherwise
                    # one would be dropped silently, depending on group order,
                    # which the flat pipeline rejects (#1768).
                    # ``name`` only seeds the output name, which already matches.
                    if replace(cfg, name=first_cfg.name, output_name=None) != replace(
                        first_cfg, output_name=None
                    ):
                        raise ValueError(
                            f"Feature groups '{first_group}' and '{group_name}' "
                            f"define different features with the output name "
                            f"'{output_name}': {first_cfg} vs {cfg}"
                        )
                    logger.debug(
                        "Skipping duplicate feature '{}' (already added from another group)",
                        output_name,
                    )
                    continue
                if output_name in exclude_set:
                    logger.debug("Skipping excluded feature '{}'", output_name)
                    continue
                seen[output_name] = (group_name, cfg)
                configs.append(cfg)

        logger.info(
            "Resolved {} groups into {} features (excluded {})",
            len(group_names),
            len(configs),
            len(exclude_set),
        )
        return configs

    @staticmethod
    def _dict_to_feature_config(d: dict[str, Any]) -> FeatureConfig:
        """Convert a feature config dict to a FeatureConfig instance.

        Handles type coercion for params and defaults for optional fields.

        Raises:
            ValueError: If the dict holds a key that is not a FeatureConfig
                field, as the flat feature_config loader does (#1609).
        """
        # A misspelled key (normalisation_method) would otherwise be dropped and
        # the field would silently keep its default.
        known = {f.name for f in fields(FeatureConfig)}
        unknown = sorted(set(d) - known)
        if unknown:
            hints = []
            for key in unknown:
                close = difflib.get_close_matches(key, known, n=1)
                hints.append(
                    f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key)
                )
            raise ValueError(
                f"Feature '{d.get('name')}' has unknown key(s): {', '.join(hints)}"
            )
        return FeatureConfig(
            name=d["name"],
            feature_type=d["feature_type"],
            # A copy, so editing a resolved feature leaves the definition alone.
            params=deepcopy(d.get("params")),
            normalize=d.get("normalize", True),
            normalization_method=d.get("normalization_method", "running"),
            rolling_window=d.get("rolling_window", 1000),
            reset_on_session_break=d.get("reset_on_session_break", True),
            session_break_threshold_hours=d.get("session_break_threshold_hours", 1.0),
            use_time_weights=d.get("use_time_weights", False),
            normalization_epsilon=d.get("normalization_epsilon", 1e-4),
            normalization_min_periods=d.get("normalization_min_periods", 10),
            legacy_time_weights=d.get("legacy_time_weights", False),
            output_name=d.get("output_name"),
            domain=d.get("domain", "shared"),
        )

    def __repr__(self) -> str:
        group_names = self.list_groups()
        total_features = sum(len(self._groups[g]["features"]) for g in group_names)
        return (
            f"FeatureGroupResolver(groups={len(group_names)}, "
            f"total_features={total_features})"
        )
