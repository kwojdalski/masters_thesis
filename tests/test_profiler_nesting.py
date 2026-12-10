from trading_rl.profiler import PipelineProfiler


def test_nested_stages_not_double_counted(monkeypatch) -> None:
    t = iter([0.0, 0.0, 1.0, 3.0, 4.0])
    monkeypatch.setattr("trading_rl.profiler.time.monotonic", lambda: next(t))
    p = PipelineProfiler(level=1)
    p._wall_start = 0.0
    with p.stage("outer"):
        with p.stage("inner"):
            pass
    assert p._records["outer.inner"].total_s == 2.0
    assert p._records["outer"].total_s == 4.0
    assert p.top_level_seconds() == 4.0
