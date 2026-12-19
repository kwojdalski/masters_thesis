from __future__ import annotations

from pathlib import Path

from trading_rl.config import ExperimentConfig
from trading_rl.config_guardrails_checks import Severity, check_config_guardrails

_ORACLE_PARAM = (
    "data.allow_oracle_features / data.feature_groups / "
    "data.feature_config / env.feature_columns"
)


def _oracle_feature_config(path: Path) -> Path:
    path.write_text(
        """
features:
  - name: future_close_vel
    feature_type: mid_price_future_velocity
    params:
      bid_price_col: bid_px_00
      ask_price_col: ask_px_00
    normalize: false
    domain: hft
""".lstrip()
    )
    return path


def test_oracle_feature_config_requires_explicit_opt_in(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.data.feature_config = str(_oracle_feature_config(tmp_path / "oracle.yaml"))

    findings = check_config_guardrails(config)

    oracle_findings = [
        finding for finding in findings if finding.parameter == _ORACLE_PARAM
    ]
    assert len(oracle_findings) == 1
    assert oracle_findings[0].severity == Severity.FATAL
    assert "future_close_vel" in oracle_findings[0].message


def test_oracle_feature_column_requires_explicit_opt_in() -> None:
    config = ExperimentConfig()
    config.env.feature_columns = ["feature_future_close_vel"]

    findings = check_config_guardrails(config)

    assert any(
        finding.severity == Severity.FATAL and finding.parameter == _ORACLE_PARAM
        for finding in findings
    )


def test_oracle_feature_guard_allows_declared_sanity_check(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.data.feature_config = str(_oracle_feature_config(tmp_path / "oracle.yaml"))
    config.env.feature_columns = ["feature_future_close_vel"]
    config.data.allow_oracle_features = True

    findings = check_config_guardrails(config)

    assert not any(finding.parameter == _ORACLE_PARAM for finding in findings)


def _oracle_feature_groups(path: Path) -> Path:
    path.write_text(
        """
groups:
  oracle:
    description: future-price sanity check
    features:
      - name: future_close_vel
        feature_type: mid_price_future_velocity
        params:
          bid_price_col: bid_px_00
          ask_price_col: ask_px_00
        normalize: false
        domain: hft
""".lstrip()
    )
    return path


def test_oracle_feature_in_feature_groups_requires_opt_in(tmp_path: Path) -> None:
    # feature_groups takes precedence over feature_config in the pipeline (#1542).
    config = ExperimentConfig()
    config.data.feature_groups = str(_oracle_feature_groups(tmp_path / "groups.yaml"))
    config.env.feature_columns = None

    findings = check_config_guardrails(config)

    assert any(
        f.severity == Severity.FATAL and f.parameter == _ORACLE_PARAM for f in findings
    )


def test_feature_config_shadowed_by_feature_groups_is_ignored(tmp_path: Path) -> None:
    clean_groups = tmp_path / "clean.yaml"
    clean_groups.write_text(
        """
groups:
  basic:
    description: plain returns
    features:
      - name: log_return
        feature_type: log_return
""".lstrip()
    )
    config = ExperimentConfig()
    config.data.feature_groups = str(clean_groups)
    config.data.feature_config = str(_oracle_feature_config(tmp_path / "oracle.yaml"))
    config.env.feature_columns = None

    findings = check_config_guardrails(config)

    assert not any(f.parameter == _ORACLE_PARAM for f in findings)


def test_repo_relative_feature_config_found_from_other_cwd(
    tmp_path: Path, monkeypatch
) -> None:
    # Shipped scenarios use repo-root-relative paths; the guardrail CLI can
    # run from any cwd, so the oracle check must not depend on it (#1897).
    monkeypatch.chdir(tmp_path)
    config = ExperimentConfig()
    config.data.feature_config = (
        "src/configs/feature_sets/hft_lob_future_log_return.yaml"
    )
    config.env.feature_columns = None

    findings = check_config_guardrails(config)

    assert any(
        f.severity == Severity.FATAL and f.parameter == _ORACLE_PARAM for f in findings
    )


def test_missing_feature_config_warns_instead_of_passing(tmp_path: Path) -> None:
    config = ExperimentConfig()
    config.data.feature_config = str(tmp_path / "does_not_exist.yaml")
    config.env.feature_columns = None

    findings = check_config_guardrails(config)

    missing = [
        f
        for f in findings
        if f.parameter == "data.feature_groups / data.feature_config"
    ]
    assert len(missing) == 1
    assert missing[0].severity == Severity.WARN


def test_oracle_in_feature_set_but_not_observed_passes(tmp_path: Path) -> None:
    # env.feature_columns restricts the observation, so an oracle output the
    # pipeline builds but the agent never sees is not a leak (#1901).
    config = ExperimentConfig()
    config.data.feature_config = str(_oracle_feature_config(tmp_path / "oracle.yaml"))
    config.env.feature_columns = ["feature_log_return"]

    findings = check_config_guardrails(config)

    assert not any(f.parameter == _ORACLE_PARAM for f in findings)


def test_custom_named_oracle_in_feature_columns_is_flagged(tmp_path: Path) -> None:
    path = tmp_path / "oracle.yaml"
    path.write_text(
        """
features:
  - name: peek
    output_name: feature_peek
    feature_type: mid_price_future_velocity
""".lstrip()
    )
    config = ExperimentConfig()
    config.data.feature_config = str(path)
    config.env.feature_columns = ["feature_peek", "feature_log_return"]

    findings = check_config_guardrails(config)

    oracle = [f for f in findings if f.parameter == _ORACLE_PARAM]
    assert len(oracle) == 1
    assert "feature_peek" in oracle[0].message
