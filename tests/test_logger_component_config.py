"""Regression tests for create_component_logger_config (#1444)."""

from __future__ import annotations

import pytest

from logger.config import COMPONENT_CONFIGS, create_component_logger_config


def test_override_does_not_leak_into_later_calls(tmp_path):
    before = COMPONENT_CONFIGS["simulation"].level
    create_component_logger_config(
        "simulation",
        override_config={"level": "DEBUG", "log_dir": str(tmp_path / "x")},
    )
    assert COMPONENT_CONFIGS["simulation"].level == before
    assert COMPONENT_CONFIGS["simulation"].log_dir != str(tmp_path / "x")
    later = create_component_logger_config(
        "simulation", override_config={"log_dir": str(tmp_path / "y")}
    )
    assert later["level"] == before


def test_override_is_validated(tmp_path):
    with pytest.raises(ValueError):
        create_component_logger_config(
            "simulation", override_config={"level": "bogus", "log_dir": str(tmp_path)}
        )
