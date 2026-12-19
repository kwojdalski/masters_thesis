"""Debug decorators for function call tracing.

Provides decorators for tracing function execution during debugging.
"""

import functools
import inspect
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from loguru import logger

from logger.core import is_level_enabled

# Thread-local storage for call depth tracking
_call_depth = threading.local()


def _get_call_depth() -> int:
    if not hasattr(_call_depth, "depth"):
        _call_depth.depth = 0
    return _call_depth.depth


def _set_call_depth(depth: int) -> None:
    _call_depth.depth = depth


def _is_debug() -> bool:
    return is_level_enabled("DEBUG") or os.getenv("LOG_LEVEL", "").upper() == "DEBUG"


def trace_calls(show_return: bool = False) -> Callable:
    """Decorator to trace function calls when LOG_LEVEL=DEBUG.

    Logs function entry with arguments, execution time, and optionally return values.
    Uses indentation to show call hierarchy.

    Args:
        show_return: If True, log return values (default: False)

    Usage:
        @trace_calls()
        def my_function(arg1, arg2):
            ...

        @trace_calls(show_return=True)
        def my_function_with_return(arg1):
            return result

    Example output (DEBUG mode):
        → [TRACE] run_single_experiment(custom_config=ExperimentConfig(...))
          ↳ [TRACE] setup_mlflow_experiment(config=..., experiment_name='test')
          ← [TRACE] setup_mlflow_experiment returned 'experiment_123' (0.023s)
          ↳ [TRACE] prepare_data(data_path='data.parquet', ...)
          ← [TRACE] prepare_data returned DataFrame(500 rows) (0.145s)
        ← [TRACE] run_single_experiment completed (45.2s)
    """

    def decorator(func: Callable) -> Callable:
        @contextmanager
        def traced(args: tuple, kwargs: dict[str, Any], nest: bool) -> Iterator[list]:
            """Log entry and outcome; the caller appends its result to the list."""
            depth = _get_call_depth()
            indent = "  " * depth
            arrow_in = "→" if depth == 0 else "↳"
            arrow_out = "←"

            func_name = func.__name__
            module_name = func.__module__.split(".")[-1]

            try:
                # Values caught by *args have no name of their own.
                names = [
                    p.name
                    for p in inspect.signature(func).parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                ]
            except (TypeError, ValueError):  # no signature, e.g. some builtins
                names = []
            args_repr = [
                f"{names[i]}={_format_arg_value(arg)}"
                if i < len(names)
                else _format_arg_value(arg)
                for i, arg in enumerate(args)
            ]

            for key, value in kwargs.items():
                args_repr.append(f"{key}={_format_arg_value(value)}")

            args_str = ", ".join(args_repr)

            logger.debug(
                "{}{} [TRACE] {}.{}({})",
                indent,
                arrow_in,
                module_name,
                func_name,
                args_str,
            )

            if nest:
                _set_call_depth(depth + 1)
            start_time = time.time()
            try:
                result: list[Any] = []
                yield result
                execution_time = time.time() - start_time

                if show_return:
                    logger.debug(
                        "{}{} [TRACE] {}.{} returned {} ({:.3f}s)",
                        indent,
                        arrow_out,
                        module_name,
                        func_name,
                        _format_arg_value(result[0]),
                        execution_time,
                    )
                else:
                    logger.debug(
                        "{}{} [TRACE] {}.{} completed ({:.3f}s)",
                        indent,
                        arrow_out,
                        module_name,
                        func_name,
                        execution_time,
                    )

            except Exception as e:
                execution_time = time.time() - start_time
                logger.debug(
                    "{}{} [TRACE] {}.{} raised {}: {} ({:.3f}s)",
                    indent,
                    arrow_out,
                    module_name,
                    func_name,
                    type(e).__name__,
                    e,
                    execution_time,
                )
                raise

            finally:
                if nest:
                    _set_call_depth(depth)

        if inspect.isgeneratorfunction(func):

            @functools.wraps(func)
            def generator_wrapper(*args: Any, **kwargs: Any) -> Any:
                if not _is_debug():
                    return (yield from func(*args, **kwargs))
                # nest=False: the caller runs between yields, at its own depth.
                with traced(args, kwargs, nest=False) as result:
                    result.append((yield from func(*args, **kwargs)))
                return result[0]

            return generator_wrapper

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not _is_debug():
                return func(*args, **kwargs)
            with traced(args, kwargs, nest=True) as result:
                result.append(func(*args, **kwargs))
            return result[0]

        return wrapper

    return decorator


def _format_arg_value(value: Any, max_length: int = 60) -> str:
    """Format argument value for logging (with truncation)."""
    try:
        if isinstance(value, str):
            if len(value) > max_length:
                return f"'{value[:max_length]}...'"
            return f"'{value}'"

        elif isinstance(value, (int, float, bool, type(None))):
            return str(value)

        elif hasattr(value, "__class__"):
            class_name = value.__class__.__name__

            if class_name == "DataFrame":
                shape = getattr(value, "shape", None)
                if shape:
                    return f"DataFrame({shape[0]} rows × {shape[1]} cols)"
                return "DataFrame(...)"

            elif class_name in ("Path", "PosixPath", "WindowsPath"):
                path_str = str(value)
                if len(path_str) > max_length:
                    return f"Path('...{path_str[-max_length:]}')"
                return f"Path('{path_str}')"

            elif "Config" in class_name:
                return f"{class_name}(...)"

            elif class_name in ("Tensor", "ndarray"):
                shape = getattr(value, "shape", None)
                if shape:
                    return f"{class_name}(shape={shape})"
                return f"{class_name}(...)"

            else:
                return f"{class_name}(...)"

        else:
            value_str = str(value)
            if len(value_str) > max_length:
                return f"{value_str[:max_length]}..."
            return value_str

    except Exception:
        return "<value>"
