"""Regression test: RollingWindowScaler.transform must clip +-inf like its
sibling scalers (RunningMeanStd, TimeWeightedRunningMeanStd) do (issue #475)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_rl.features.base import RollingWindowScaler


class TestRollingWindowScalerInfHandling:
    def test_inf_input_value_does_not_leak_into_output(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, np.inf, 5.0, 6.0])
        scaler = RollingWindowScaler(window=3, min_periods=1).fit(s)

        result = scaler.transform(s)

        assert np.all(np.isfinite(result.values))

    def test_neg_inf_input_value_does_not_leak_into_output(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, -np.inf, 5.0, 6.0])
        scaler = RollingWindowScaler(window=3, min_periods=1).fit(s)

        result = scaler.transform(s)

        assert np.all(np.isfinite(result.values))

    def test_finite_input_is_unaffected(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 3.5, 5.0, 6.0])
        scaler = RollingWindowScaler(window=3, min_periods=1).fit(s)

        result = scaler.transform(s)

        assert np.all(np.isfinite(result.values))
        # values past the warmup window should be genuinely nonzero, not
        # incidentally clipped by the inf-guard
        assert not np.any(result.values[2:] == 0.0)


def test_constant_window_after_activity_is_flat() -> None:
    """Issue #1833: pandas' online rolling variance leaves ~1e-10 residue on a
    window of exact zeros once large values have left it; the next move must
    still read as warm-up (0), not be divided by sqrt(epsilon)."""
    window = 100
    rng = np.random.default_rng(0)
    noisy = rng.normal(0.0, 300.0, 3000)
    tail = np.r_[np.zeros(window + 5), 50.0]
    scaler = RollingWindowScaler(window=window, min_periods=10, epsilon=1e-4).fit(
        noisy
    )

    after_activity = scaler.transform(np.r_[noisy, tail])
    no_activity = scaler.transform(tail)

    assert after_activity[-1] == 0.0
    assert no_activity[-1] == 0.0
