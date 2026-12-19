import pytest

from trading_rl.config import ExperimentConfig


@pytest.mark.parametrize(
    "training_config,expected_path",
    [
        ({"ppo_epochs": 1}, "training.ppo_epochs"),
        ({"eval_steps": 4}, "training.eval_steps"),
    ],
)
def test_removed_flat_training_keys_are_rejected(
    training_config: dict[str, int], expected_path: str
) -> None:
    with pytest.raises(ValueError, match=expected_path.replace(".", r"\.")):
        ExperimentConfig.from_dict({"training": training_config})


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("env", "execution_price", "bidask"),
        ("explainability", "methods", ["permutation_test"]),
        ("statistical_testing", "tests", ["permutation"]),
        ("evaluation", "eval_plots", ["equity"]),
    ],
)
def test_unknown_enum_values_are_rejected_at_load(section, key, value) -> None:
    """Issues #1325, #1326."""
    with pytest.raises(ValueError, match=key):
        ExperimentConfig.from_dict({section: {key: value}})


def test_temp_eval_splits_typo_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"temp_eval\.splits"):
        ExperimentConfig.from_dict(
            {"training": {"temp_eval": {"splits": ["train", "validation"]}}}
        )


def test_merged_explainability_method_is_rejected() -> None:
    """Issue #1729: merged is a plot label, not a computable method."""
    with pytest.raises(ValueError, match=r"explainability\.methods"):
        ExperimentConfig.from_dict({"explainability": {"methods": ["merged"]}})


def test_explainability_methods_accept_both_real_methods() -> None:
    config = ExperimentConfig.from_dict(
        {"explainability": {"methods": ["permutation", "integrated_gradients"]}}
    )
    assert [str(m) for m in config.explainability.methods] == [
        "permutation",
        "integrated_gradients",
    ]


def test_legacy_environment_section_is_rejected() -> None:
    """Issue #1327."""
    with pytest.raises(ValueError, match="renamed to 'env:'"):
        ExperimentConfig.from_dict({"environment": {"trading_fees": 0.001}})


def test_dense_min_evals_below_window_is_rejected() -> None:
    """Issue #1328: dense_min_evals <= window had no effect."""
    with pytest.raises(ValueError, match="dense_min_evals"):
        ExperimentConfig.from_dict(
            {
                "training": {
                    "temp_eval": {
                        "dense_enabled": True,
                        "dense_min_evals": 2,
                        "dense_window": 3,
                    }
                }
            }
        )
