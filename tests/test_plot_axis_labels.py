"""Axis labelling of the thesis evaluation figures (reviewer issue #879)."""

import pandas as pd

from trading_rl.evaluation.plots import plot_actions, plot_rewards


def _frame(col: str, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"Steps": range(len(values)), col: values, "Run": "TD3"})


def test_reward_axis_states_reward_type_and_unit():
    p = plot_rewards(
        _frame("Cumulative_Reward", [0.0, 0.1, 0.2]), reward_type="differential_sharpe"
    )
    assert "unitless" in p.labels.y


def test_allocation_axis_spans_both_action_bounds():
    actions = _frame("Actions", [0.2, 0.4, 0.3])
    ma = _frame("MA", [0.2, 0.3, 0.3])
    p = plot_actions(actions, df_ma=ma, is_portfolio=True)
    scales = [s for s in p.scales if "y" in s.aesthetics]
    assert scales, "allocation plot must fix its y scale"
    assert tuple(scales[0].limits) == (-1, 1)
    assert list(scales[0].breaks) == [-1, -0.5, 0, 0.5, 1]


def test_allocation_plot_data_carries_the_drawn_moving_average():
    # Only the MA line is drawn, so the exported fig.data must hold it (#1930).
    actions = pd.DataFrame(
        {
            "Steps": [0, 2, 0, 2],
            "Actions": [1.0, -1.0, 0.5, 0.5],
            "Run": pd.Categorical(["TD3", "TD3", "Random", "Random"]),
        }
    )
    ma = pd.DataFrame(
        {
            "Steps": [0, 2, 0, 2],
            "MA": [1.0, 0.0, 0.5, 0.25],
            "Run": pd.Categorical(["TD3", "TD3", "Random", "Random"]),
        }
    )
    p = plot_actions(actions, df_ma=ma, is_portfolio=True)
    assert p.data["MA"].tolist() == [1.0, 0.0, 0.5, 0.25]
    assert p.data["Actions"].tolist() == [1.0, -1.0, 0.5, 0.5]
    p.draw()
