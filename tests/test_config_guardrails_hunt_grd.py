"""Regression tests for the guardrail-hunt findings of 2026-12-14 (#1538-#1548)."""

from __future__ import annotations

from trading_rl.config import ExperimentConfig
from trading_rl.config_guardrails_checks import (
    _check_frames_per_batch_vs_train_size,
)

# ---------------------------------------------------------------------------
# #1538 - frames_per_batch vs the real episode length
# ---------------------------------------------------------------------------


def test_frames_per_batch_check_subtracts_warmup_rows_in_memory() -> None:
    config = ExperimentConfig()
    config.data.memmap_dir = None
    config.data.train_size = 450
    config.data.warmup_rows = 300
    config.training.frames_per_batch = 200

    finding = _check_frames_per_batch_vs_train_size(config)

    assert finding is not None
    assert "150" in finding.message


def test_frames_per_batch_check_silent_when_episode_covers_batch() -> None:
    config = ExperimentConfig()
    config.data.memmap_dir = None
    config.data.train_size = 1_000
    config.data.warmup_rows = 300
    config.training.frames_per_batch = 700

    assert _check_frames_per_batch_vs_train_size(config) is None


def test_frames_per_batch_check_uses_streaming_episode_length() -> None:
    config = ExperimentConfig()
    config.data.memmap_dir = "memmap-dir-placeholder"
    config.data.train_size = 1_000_000
    config.env.streaming_episode_length = 500
    config.training.frames_per_batch = 1_000

    finding = _check_frames_per_batch_vs_train_size(config)

    assert finding is not None
    assert "streaming_episode_length" in finding.parameter
