"""loguru ignores exc_info=True, so the traceback is silently dropped (#1084, #1129)."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_no_logger_call_passes_exc_info():
    offenders = []
    for base in ("src", "scripts"):
        for path in (ROOT / base).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "logger"
                    and any(k.arg == "exc_info" for k in node.keywords)
                ):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == [], "use logger.opt(exception=True) instead: " + ", ".join(
        offenders
    )
