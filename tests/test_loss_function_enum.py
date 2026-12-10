import pytest


def test_huber_loss_function_is_rejected_at_config_time() -> None:
    from trading_rl.constants import LossFunction

    with pytest.raises(ValueError):
        LossFunction("huber")
