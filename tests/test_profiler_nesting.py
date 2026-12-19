from trading_rl.profiler import PipelineProfiler


def test_nested_stages_not_double_counted(monkeypatch) -> None:
    t = iter([0.0, 0.0, 1.0, 3.0, 4.0])
    monkeypatch.setattr("trading_rl.profiler.time.monotonic", lambda: next(t))
    p = PipelineProfiler(level=1)
    p._wall_start = 0.0
    with p.stage("outer"):
        with p.stage("inner"):
            pass
    assert p._records["outer", "inner"].total_s == 2.0
    assert p._records["outer",].total_s == 4.0
    assert p.top_level_seconds() == 4.0


def test_timing_table_keeps_numbers_at_80_columns(monkeypatch) -> None:
    """#1573: long stage names must not truncate the numeric cells."""
    import io

    from rich.console import Console

    t = iter([0.0, 0.0, 0.0, 1.234, 1.5, 1.626])
    monkeypatch.setattr("trading_rl.profiler.time.monotonic", lambda: next(t))
    p = PipelineProfiler(level=2)
    p._wall_start = 0.0
    with p.stage("eval_all_splits"):
        with p.stage("eval_rollout_train.agent_rollout_with_a_long_name"):
            pass
    buf = io.StringIO()
    p.print_table(Console(file=buf, width=80, force_terminal=False))
    out = buf.getvalue()
    assert "…" not in out
    assert "1.23" in out
    assert "75.9%" in out


def test_dotted_stage_name_is_not_merged_with_a_nested_stage(monkeypatch) -> None:
    """#2166: top-level ``a.b`` and ``b`` under ``a`` shared one record."""
    t = iter([0.0, 0.0, 1.0, 3.0, 4.0, 4.0, 9.0])
    monkeypatch.setattr("trading_rl.profiler.time.monotonic", lambda: next(t))
    p = PipelineProfiler()
    with p.stage("a"):
        with p.stage("b"):
            pass
    with p.stage("a.b"):
        pass
    assert p.top_level_seconds() == 9.0


def test_concurrent_stages_are_not_nested() -> None:
    """#2099: a stage in another thread became a child of the open one."""
    import threading

    p = PipelineProfiler()

    def _other() -> None:
        with p.stage("other"):
            pass

    with p.stage("main"):
        thread = threading.Thread(target=_other)
        thread.start()
        thread.join()
    assert set(p._records) == {("main",), ("other",)}
