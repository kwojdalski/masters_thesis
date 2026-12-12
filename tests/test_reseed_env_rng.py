"""_reseed_env_rng must replace the generator the streaming env actually owns."""

from __future__ import annotations

import numpy as np

from trading_rl.pipeline.checkpoint import _reseed_env_rng


class _Inner:
    def __init__(self) -> None:
        self._symbol_rng = np.random.default_rng(0)
        self._symbol_queue = ["a"]


class _Wrapper:
    """Forwards unknown attributes to the wrapped env, like TorchRL wrappers."""

    def __init__(self, env: object) -> None:
        self._env = env

    def __getattr__(self, name: str):
        return getattr(self.__dict__["_env"], name)


def test_reseed_replaces_inner_generator_through_forwarding_wrappers() -> None:
    inner = _Inner()
    old = inner._symbol_rng
    assert _reseed_env_rng(_Wrapper(_Wrapper(inner)), 123)
    assert inner._symbol_rng is not old
    assert inner._symbol_rng.integers(1 << 30) == np.random.default_rng(123).integers(
        1 << 30
    )
    assert inner._symbol_queue == []
