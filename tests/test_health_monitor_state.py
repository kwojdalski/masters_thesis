"""Health-monitor windows survive a checkpoint round trip (#1396)."""

from __future__ import annotations

from trading_rl.trainers.health_monitor import TrainingHealthMonitor


def _monitor() -> TrainingHealthMonitor:
    return TrainingHealthMonitor(saturation_max_rate=0.01, saturation_window=2)


def test_resumed_monitor_fires_at_the_same_episode() -> None:
    uninterrupted = _monitor()
    uninterrupted.record_episode([0.0, 0.0], pct_extreme=0.0576)

    resumed = _monitor()
    resumed.load_state_dict(uninterrupted.state_dict())

    for monitor in (uninterrupted, resumed):
        monitor.record_episode([1.0, 1.0], pct_extreme=0.5288)
    assert uninterrupted.check() is not None
    assert resumed.check() is not None
    assert resumed.state_dict() == uninterrupted.state_dict()


def test_load_state_dict_truncates_to_the_current_window() -> None:
    monitor = TrainingHealthMonitor(saturation_max_rate=0.01, saturation_window=1)
    monitor.load_state_dict({"saturation_rates": [0.1, 0.2, 0.3]})
    assert monitor.state_dict()["saturation_rates"] == [0.3]
