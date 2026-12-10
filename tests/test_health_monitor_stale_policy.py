"""Regression test for the exact-float-equality stale-policy bug (issue #460)."""

from __future__ import annotations

import numpy as np

from trading_rl.trainers.health_monitor import TrainingHealthMonitor


class TestStalePolicyToleranceRatio:
    def test_near_constant_continuous_action_reports_near_zero_ratio(self):
        # A policy collapsed to ~0.5 exposure, jittering by 1e-7 between
        # steps: real movement, but well below any meaningful exposure
        # change. Bit-exact `!= 0` would report ratio ~1.0 here and mask
        # the collapse; a tolerance-based comparison must report ~0.0.
        rng = np.random.default_rng(0)
        actions = (0.5 + rng.uniform(-1e-7, 1e-7, size=50)).tolist()

        monitor = TrainingHealthMonitor(
            stale_policy_min_ratio=0.1, stale_policy_window=1
        )
        monitor.record_episode(actions)

        assert monitor._change_ratios[-1] < 0.1

    def test_genuine_alternating_action_reports_high_ratio(self):
        actions = [0.0, 1.0] * 25

        monitor = TrainingHealthMonitor(
            stale_policy_min_ratio=0.1, stale_policy_window=1
        )
        monitor.record_episode(actions)

        assert monitor._change_ratios[-1] > 0.9


class TestStalePolicyToleranceUsesActionBound:
    """#1249: the change tolerance must not scale with the episode's own range."""

    def test_pinned_policy_with_jitter_fires(self):
        rng = np.random.default_rng(0)
        monitor = TrainingHealthMonitor(
            stale_policy_min_ratio=0.05, stale_policy_window=3
        )
        for _ in range(3):
            monitor.record_episode((0.5 + 1e-5 * rng.standard_normal(1000)).tolist())

        assert max(monitor._change_ratios) < 0.05
        assert monitor.check() is not None

    def test_tolerance_scales_with_action_bound(self):
        actions = [0.0, 0.5] * 25
        monitor = TrainingHealthMonitor(
            stale_policy_min_ratio=0.1, stale_policy_window=1
        )
        monitor.record_episode(actions, action_bound=1.0)
        assert monitor._change_ratios[-1] > 0.9
        monitor.record_episode(actions, action_bound=100.0)
        assert monitor._change_ratios[-1] == 0.0
