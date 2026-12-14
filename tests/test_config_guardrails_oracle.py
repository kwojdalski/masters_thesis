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
